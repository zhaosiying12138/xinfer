#!/usr/bin/env python3
"""Calibrate single-device per-stage timings and pairwise interference matrix into a YAML profile."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from types import MappingProxyType

import numpy as np
import torch
import yaml

from xinfer import Policy
from xinfer.engine import batching
from xinfer.engine.device_images import DeviceImageDecoder
from xinfer.engine.executor import _to_device, allocate_outputs
from xinfer.engine.scheduler.config import (
    HardwareProfile,
    IngressDecodeConfig,
    InterferenceEntry,
    PolicyConfig,
    SchedulerBundleConfig,
    StageTimingStats,
    VertexHardwareSpec,
    normalize_quant_label,
)
from xinfer.frontend.protocol import read_requests
from xinfer.models.interface import StageBatch
from xinfer.platforms.devices import device_module_for, device_properties_for, graph_api_for, warm_clocks


def _stats(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    mean, std = float(np.mean(arr)), float(np.std(arr))
    return {
        "mean_ms": mean, "std_ms": std, "cv": float(std / mean) if mean > 0 else 0.0,
        "min_ms": float(np.min(arr)), "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)), "p99_ms": float(np.percentile(arr, 99)),
        "max_ms": float(np.max(arr)),
    }


def _capture_graph(fn, stream, device: str, dev_mod, g_api, *, warmup: int = 8):
    with dev_mod.stream(stream), torch.inference_mode():
        for _ in range(warmup):
            fn()
    dev_mod.synchronize(device)
    g = g_api.CUDAGraph()
    with torch.inference_mode(), dev_mod.stream(stream), g_api.graph(g, stream=stream):
        fn()
    dev_mod.synchronize(device)
    return g


def _bench_graph(graph, stream, device: str, dev_mod, *, iters: int = 40, warmup: int = 10) -> dict[str, float]:
    with dev_mod.stream(stream), torch.inference_mode():
        for _ in range(warmup):
            graph.replay()
    dev_mod.synchronize(device)
    times = []
    for _ in range(iters):
        s, e = dev_mod.Event(enable_timing=True), dev_mod.Event(enable_timing=True)
        with dev_mod.stream(stream):
            s.record(stream)
            graph.replay()
            e.record(stream)
        dev_mod.synchronize(device)
        times.append(float(s.elapsed_time(e)))
    return _stats(times)


def _stage_axes(model, stage: str) -> dict[str, int]:
    axes = dict(model.batch_axes)
    for h in model.handoffs:
        if h.producer == stage or h.consumer == stage:
            for k, spec in h.tensors.items():
                axes[k] = spec.batch_axis
    return axes


def _materialize_inputs(model, stage: str, views: list[dict]) -> MappingProxyType:
    if len(views) == 1:
        return MappingProxyType(dict(views[0]))
    axes = {k: _stage_axes(model, stage).get(k, 0) for k, v in views[0].items() if torch.is_tensor(v)}
    merged = batching.merge(views, axes, batching.ragged_inputs(model, stage))
    return MappingProxyType({k: merged[k] for k in merged})


def _build_stage_closures(model, preps: list[dict], device: str, dev_mod):
    stage_names = [s.name for s in model.stage_graph]
    in_maps: list[dict] = []

    def _run_once(stage: str, view: dict) -> dict:
        sb = StageBatch(stage, 1, MappingProxyType(view))
        sb.out = allocate_outputs(model, stage, sb, device)
        with torch.inference_mode():
            model.stage_fn(model.stage_graph[stage])(sb)
        dev_mod.synchronize(device)
        return sb.out

    for slot in range(4):
        m = dict(preps[slot % len(preps)])
        for st in stage_names[:-1]:
            m.update(_run_once(st, m))
        in_maps.append(m)

    caps = model.capabilities().batch_sizes
    stages: dict[tuple[str, int, int], object] = {}
    for st in stage_names:
        fn = model.stage_fn(model.stage_graph[st])
        for b in sorted(set(caps.get(st, (1,))) | {1}):
            for slot in ((0, 1, 2) if b == 1 else (0,)):
                views = [in_maps[slot]] if b == 1 else [in_maps[(slot + j) % len(in_maps)] for j in range(b)]
                x_proxy = _materialize_inputs(model, st, views)
                outs = allocate_outputs(model, st, StageBatch(st, b, x_proxy), device)
                sb = StageBatch(st, b, x_proxy, outs)
                stages[(st, b, slot)] = lambda sb=sb, fn=fn: fn(sb)
    return stages


def _bench_pair(fg_g, fg_s, bg_g, bg_s, fg_iso: float, bg_iso: float, device: str, dev_mod, *, iters: int = 30):
    bg_rep = max(2, int(math.ceil(1.6 * fg_iso / max(bg_iso, 0.2))) + 1)
    fg_rep = max(1, int(math.ceil(1.1 * bg_iso / max(fg_iso, 0.2))) if bg_iso > fg_iso else 1)
    for _ in range(3):
        with dev_mod.stream(bg_s):
            bg_g.replay()
        with dev_mod.stream(fg_s):
            fg_g.replay()
    dev_mod.synchronize(device)
    fg_t, bg_t = [], []
    for _ in range(iters):
        sb, eb = dev_mod.Event(enable_timing=True), dev_mod.Event(enable_timing=True)
        sf, ef = dev_mod.Event(enable_timing=True), dev_mod.Event(enable_timing=True)
        bar = dev_mod.Event()
        with dev_mod.stream(bg_s):
            bar.record(bg_s)
            sb.record(bg_s)
            for _ in range(bg_rep):
                bg_g.replay()
            eb.record(bg_s)
        fg_s.wait_event(bar)
        with dev_mod.stream(fg_s):
            sf.record(fg_s)
            for _ in range(fg_rep):
                fg_g.replay()
            ef.record(fg_s)
        dev_mod.synchronize(device)
        fg_t.append(float(sf.elapsed_time(ef)) / fg_rep)
        bg_t.append(float(sb.elapsed_time(eb)) / bg_rep)
    return _stats(fg_t), _stats(bg_t)


def _parse_op_backends(text: str | None) -> dict[str, str] | None:
    if not text:
        return None
    out: dict[str, str] = {}
    for item in text.split(","):
        if "=" in item:
            op, _, backend = item.partition("=")
            if op.strip() and backend.strip():
                out[op.strip()] = backend.strip()
    return out or None


def main() -> None:
    p = argparse.ArgumentParser(description="Calibrate per-vertex timings & interference matrix to YAML.")
    p.add_argument("--model", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--quantization", default="bf16")
    p.add_argument("--model-options", default="{}")
    p.add_argument("--op-backends", default=None)
    p.add_argument("--requests", required=True, type=Path)
    p.add_argument("--iters", type=int, default=40)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--json-dump", type=Path, default=None)
    args = p.parse_args()

    raw_reqs = read_requests(args.requests)
    if not raw_reqs:
        raise RuntimeError(f"no requests found in {args.requests}")

    extra_opts = json.loads(args.model_options) if args.model_options else {}
    if "quantization" not in extra_opts and args.quantization:
        extra_opts["quantization"] = args.quantization
    op_backends = _parse_op_backends(args.op_backends)
    policy = Policy(
        args.model, args.checkpoint, device=args.device, cudagraphs=False, op_backends=op_backends, **extra_opts
    )
    try:
        platform = policy.platform
        dev_str = platform.device
        dev_obj = torch.device(dev_str)
        dev_mod = device_module_for(dev_str)
        g_api = graph_api_for(dev_str)
        if dev_mod is None or g_api is None:
            raise RuntimeError(f"rt_calibrate requires a graph-capable accelerator, got {dev_str!r}")
        props = device_properties_for(dev_str)
        quant_label = normalize_quant_label(extra_opts.get("quantization", args.quantization))
        print(
            f"[CALIBRATE] model={args.model} quant={quant_label} device={props.name} "
            f"({props.arch}, {props.compute_units} units, dev={dev_str})"
        )
        with dev_mod.device(dev_obj):
            model = policy.model
            dec_kwargs = {}
            for attr in ("image_resize", "image_quantize"):
                if (val := getattr(policy.op_table, attr, None)) is not None:
                    dec_kwargs[attr] = val
            dec = DeviceImageDecoder(dev_obj, **dec_kwargs)
            if platform.capabilities.cudagraphs and hasattr(dec, "capture_image_graphs"):
                dec.capture_image_graphs()
            preps = [dec({k: _to_device(v, dev_obj) for k, v in policy.prepare(r).tensors.items()})
                     for r in raw_reqs[:8]]
            dec.close()
            dev_mod.synchronize(dev_str)

            warm_clocks(dev_str)
            stages = _build_stage_closures(model, preps, dev_str, dev_mod)
            stage_names = [s.name for s in model.stage_graph]
            terminal = {s.name for s in model.stage_graph if not model.stage_graph.consumers(s.name)}
            hi_prio = platform.capabilities.lower_stage_priority("high")
            if platform.capabilities.stream_priorities and hi_prio != 0:
                s_lo = dev_mod.Stream(device=dev_str, priority=0)
                s_hi = dev_mod.Stream(device=dev_str, priority=hi_prio)
            else:
                s_lo, s_hi = dev_mod.Stream(device=dev_str), dev_mod.Stream(device=dev_str)

            isolated: dict[str, dict] = {}
            graphs_b1: dict[tuple[str, int], object] = {}
            vertex_specs: dict[str, VertexHardwareSpec] = {}
            for st in stage_names:
                tier = "high" if st in terminal else "normal"
                prio = platform.capabilities.lower_stage_priority(tier)
                st_s = s_hi if tier == "high" else s_lo
                timings_b: dict[int, StageTimingStats] = {}
                for b in (1, 2, 3, 4):
                    if (st, b, 0) not in stages:
                        continue
                    g = _capture_graph(stages[(st, b, 0)], st_s, dev_str, dev_mod, g_api)
                    st_m = _bench_graph(g, st_s, dev_str, dev_mod, iters=args.iters)
                    isolated[f"{st}:B{b}"] = st_m
                    timings_b[b] = StageTimingStats(
                        st_m["p50_ms"], st_m["p95_ms"], st_m["p99_ms"], st_m["mean_ms"], st_m["cv"]
                    )
                    print(
                        f"  ISO {st}:B{b} p50={st_m['p50_ms']:.3f}ms p99={st_m['p99_ms']:.3f}ms cv={st_m['cv']:.4f}",
                        flush=True,
                    )
                    if b == 1:
                        graphs_b1[(st, 0)] = g
                        if (st, 1, 1) in stages:
                            graphs_b1[(st, 1)] = _capture_graph(stages[(st, 1, 1)], st_s, dev_str, dev_mod, g_api)
                vertex_specs[st] = VertexHardwareSpec(prio, timings_b, priority_tier=tier)

            interf: dict[tuple[str, str], InterferenceEntry] = {}
            raw_interf: dict[str, dict] = {}
            for fg in stage_names:
                fg_s = s_hi if fg in terminal else s_lo
                for bg in stage_names:
                    bg_slot = 1 if (fg == bg and (bg, 1) in graphs_b1) else 0
                    if (fg, 0) not in graphs_b1 or (bg, bg_slot) not in graphs_b1:
                        continue
                    bg_s = s_hi if bg in terminal else s_lo
                    if fg_s is bg_s:
                        bg_s = dev_mod.Stream(device=dev_str)
                    fg_iso, bg_iso = isolated[f"{fg}:B1"]["p50_ms"], isolated[f"{bg}:B1"]["p50_ms"]
                    fg_st, _ = _bench_pair(
                        graphs_b1[(fg, 0)], fg_s, graphs_b1[(bg, bg_slot)], bg_s, fg_iso, bg_iso,
                        dev_str, dev_mod, iters=max(15, args.iters // 2),
                    )
                    alpha = fg_st["p50_ms"] / max(fg_iso, 1e-3)
                    interf[(fg, bg)] = InterferenceEntry(fg_st["p50_ms"], fg_st["p95_ms"], fg_st["p99_ms"], alpha)
                    raw_interf[f"{fg}||{bg}"] = {**fg_st, "alpha": alpha}
                    print(f"  INTERF {fg}||{bg}: p50={fg_st['p50_ms']:.3f}ms alpha={alpha:.3f}", flush=True)

            bundle = SchedulerBundleConfig(
                hardware=HardwareProfile(
                    model=args.model, arch=props.arch, quantization=quant_label, device_name=props.name,
                    compute_units=props.compute_units, sm_count=props.compute_units,
                    ingress_decode=IngressDecodeConfig(), stages=vertex_specs, interference_matrix=interf,
                ),
                policy=PolicyConfig(),
            )
            doc = bundle.to_yaml_dict()
            doc["metadata"]["measured"]["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
            print(f"[CALIBRATE] wrote {args.out}")
            if args.json_dump is not None:
                args.json_dump.parent.mkdir(parents=True, exist_ok=True)
                args.json_dump.write_text(
                    json.dumps({"isolated": isolated, "interference": raw_interf}, indent=2), encoding="utf-8"
                )
    finally:
        policy.close()


if __name__ == "__main__":
    main()
