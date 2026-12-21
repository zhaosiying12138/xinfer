#!/usr/bin/env python3
"""Compare theoretical DAGSlackScheduler timeline against measured GPU ScheduleTrace."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import html
import json
from pathlib import Path
from typing import Any

import numpy as np

from xinfer.engine.scheduler import (
    ActiveDispatch,
    ActiveLedger,
    DAGSlackScheduler,
    PolicyConfig,
    RequestMeta,
    SchedulerBundleConfig,
    TaskDAG,
)
from xinfer.models.interface import Stage, StageGraph


@dataclass
class Interval:
    request_id: int
    stage: str
    start_ms: float
    end_ms: float
    partition_id: str = "full"
    batch_size: int = 1
    robot: str | None = None
    deadline_ms: float | None = None

    @property
    def duration_ms(self) -> float:
        return max(0.0, self.end_ms - self.start_ms)


def _make_vla_graph() -> StageGraph:
    return StageGraph(
        Stage("vision", "encode_images"), Stage("prefill", "prefill", depends_on="vision"),
        Stage("action", "denoise", depends_on="prefill"),
    )


def parse_schedule_trace(trace_path: Path) -> tuple[list[Interval], list[dict[str, Any]], float]:
    records = [json.loads(ln) for ln in trace_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not records:
        return [], [], 0.0
    t0_s = min(float(r["ts_s"]) for r in records)
    arr_map: dict[int, dict[str, Any]] = {}
    disp_map: dict[tuple[int, str], dict[str, Any]] = {}
    intervals: list[Interval] = []
    for rec in records:
        kind, rid, ts = rec.get("kind"), int(rec.get("request_id", -1)), float(rec["ts_s"])
        if kind == "arrive":
            extra = rec.get("extra") or {}
            b_ms = float(extra.get("budget_ms", 150.0))
            dl_s = float(rec["deadline_s"]) if rec.get("deadline_s") is not None else ts + b_ms / 1000.0
            arr_map[rid] = {"request_id": rid, "robot": rec.get("robot"), "ts_s": ts, "ready_s": ts,
                            "budget_ms": b_ms, "deadline_s": dl_s}
        elif kind == "ready" and rid in arr_map:
            arr_map[rid]["ready_s"] = ts
        elif kind == "dispatch":
            disp_map[(rid, str(rec.get("stage", "")))] = rec
        elif kind == "gpu_end":
            st = str(rec.get("stage", ""))
            extra = rec.get("extra") or {}
            dur = rec.get("gpu_duration_ms")
            disp = disp_map.get((rid, st))
            s_key = "device_start_s" if extra.get("device_start_s") is not None else "gpu_start_s"
            e_key = "device_end_s" if extra.get("device_end_s") is not None else "gpu_end_s"
            if extra.get(s_key) is not None and extra.get(e_key) is not None:
                s_ms, e_ms = (float(extra[s_key]) - t0_s) * 1000.0, (float(extra[e_key]) - t0_s) * 1000.0
            elif dur is not None:
                e_ms = (ts - t0_s) * 1000.0
                s_ms = max(0.0, e_ms - float(dur))
            elif disp is not None:
                s_ms, e_ms = (float(disp["ts_s"]) - t0_s) * 1000.0, (ts - t0_s) * 1000.0
            else:
                continue
            dl_ms = ((float(rec["deadline_s"]) - t0_s) * 1000.0) if rec.get("deadline_s") is not None else None
            intervals.append(Interval(rid, st, s_ms, e_ms, str(rec.get("partition_id", "full")),
                                      int(rec.get("batch_size", 1)), rec.get("robot"), dl_ms))
    return intervals, [arr_map[k] for k in sorted(arr_map)], t0_s


def simulate_theoretical(
    arrivals: list[dict[str, Any]], dag: TaskDAG, config: PolicyConfig | None = None, *,
    t0_s: float, max_batch_by_stage: dict[str, int] | None = None,
    allowed_batch_sizes: dict[str, tuple[int, ...]] | None = None, lanes_per_stage: dict[str, int] | None = None,
) -> list[Interval]:
    dag.bind_stage_graph(_make_vla_graph())
    hw_prio = any(s.stream_priority < 0 for s in dag.hardware.stages.values())
    sched = DAGSlackScheduler(dag, config or PolicyConfig(), hw_stream_priorities=hw_prio)
    max_b = max_batch_by_stage or {"vision": 1, "prefill": 1, "action": 4}
    lanes_cfg = lanes_per_stage or {"vision": 2, "prefill": 2, "action": 2}
    order = ("vision", "prefill", "action")
    pending = sorted(arrivals, key=lambda x: (x["ts_s"], x["request_id"]))
    if not pending:
        return []
    ready: dict[str, list[Any]] = {s: [] for s in order}
    waiting_dep: dict[str, list[Any]] = {s: [] for s in order}
    metas: dict[int, RequestMeta] = {}
    ledger, out = ActiveLedger(), []

    class _Done:
        def query(self) -> bool:
            return True

    class _Req:
        def __init__(self, d: dict[str, Any]) -> None:
            self.id, self.robot, self.deadline_s = int(d["request_id"]), d.get("robot"), float(d["deadline_s"])
            self.events: dict[str, Any] = {}

    reqs: dict[int, _Req] = {}
    now_s = float(pending[0].get("ready_s", pending[0]["ts_s"]))

    def _free_lanes() -> dict[str, int | None]:
        busy = {(e.dispatch.stage, e.dispatch.lane_index) for e in ledger.entries.values()}
        return {
            st: next((i for i in range(max(1, int(lanes_cfg.get(st, 2)))) if (st, i) not in busy), None)
            for st in order
        }

    while pending or any(ready.values()) or ledger:
        ledger.advance_clock(now_s, dag)
        done_keys = [k for k, e in ledger.entries.items() if e.dispatch.expected_end_s <= now_s + 1e-7]
        for k in done_keys:
            ent = ledger.entries.pop(k)
            st = ent.dispatch.stage
            nxt_st = order[order.index(st) + 1] if order.index(st) + 1 < len(order) else None
            for rid in ent.dispatch.request_ids:
                if (m := metas.get(rid)) is not None:
                    m.completed_stages = m.completed_stages + (st,)
                if (rq := reqs.get(rid)) is not None:
                    rq.events[st] = _Done()
                if nxt_st is not None and rq is not None:
                    waiting_dep[nxt_st] = [x for x in waiting_dep[nxt_st] if x.id != rid]
                    ready[nxt_st].append(rq)
                elif nxt_st is None and (m := metas.pop(rid, None)) is not None:
                    sched.record_completion(m, now_s)
        if done_keys:
            ledger._dirty = True
            ledger.advance_clock(now_s, dag)

        while pending and float(pending[0].get("ready_s", pending[0]["ts_s"])) <= now_s + 1e-7:
            d = pending.pop(0)
            rq = _Req(d)
            m = RequestMeta(rq.id, rq.robot, float(d["ts_s"]), float(d["budget_ms"]), rq.deadline_s,
                            priority_class=sched.classify_budget(float(d["budget_ms"])))
            sched.record_arrival(m, float(d["ts_s"]))
            rq.deadline_s = m.deadline_s
            reqs[rq.id], metas[rq.id] = rq, m
            ready["vision"].append(rq)

        while any(ready.values()):
            cmd = sched.decide_dispatch(
                now_s=now_s, ready_by_stage=ready, waiting_dep_by_stage=waiting_dep,
                active_dispatches=ledger.active_dispatches(), free_lanes=_free_lanes(),
                compatible_batch_fn=lambda *_: True, max_batch_by_stage=max_b, requests_by_id=metas,
                allowed_batch_sizes=allowed_batch_sizes, lane_capacity_by_stage=lanes_cfg, ledger=ledger,
            )
            if cmd is None:
                break
            ids = {r.id for r in cmd.requests}
            ready[cmd.stage] = [r for r in ready[cmd.stage] if r.id not in ids]
            dur = (
                cmd.expected_duration_ms if cmd.expected_duration_ms > 0
                else dag.duration_ms(cmd.stage, len(cmd.requests), quantile="p50")
            )
            end_s = now_s + dur / 1000.0
            ledger.register_dispatch(
                now_s=now_s, dag=dag,
                dispatch=ActiveDispatch(cmd.stream_id, cmd.stage, cmd.lane_index, now_s, end_s, len(cmd.requests),
                                        tuple(r.id for r in cmd.requests), min(r.deadline_s for r in cmd.requests)),
            )
            nxt_st = order[order.index(cmd.stage) + 1] if order.index(cmd.stage) + 1 < len(order) else None
            if nxt_st is not None:
                waiting_dep[nxt_st].extend(cmd.requests)
            for r in cmd.requests:
                out.append(Interval(r.id, cmd.stage, (now_s - t0_s) * 1000.0, (end_s - t0_s) * 1000.0,
                                    cmd.stream_id, len(cmd.requests), r.robot, (r.deadline_s - t0_s) * 1000.0))

        cands = [e.dispatch.expected_end_s for e in ledger.entries.values()]
        if pending:
            cands.append(float(pending[0].get("ready_s", pending[0]["ts_s"])))
        if (hint := sched.next_wakeup_hint_s(now_s)) is not None and hint > now_s + 1e-7 and any(ready.values()):
            cands.append(float(hint))
        if not cands:
            break
        now_s = max(now_s, min(cands))
    return out


def compute_fidelity(actual: list[Interval], theory: list[Interval]) -> dict[str, Any]:
    act_m, th_m = {(iv.request_id, iv.stage): iv for iv in actual}, {(iv.request_id, iv.stage): iv for iv in theory}
    common = sorted(set(act_m) & set(th_m))
    by_stage: dict[str, dict[str, float]] = {}
    for st in ("vision", "prefill", "action"):
        pairs = [(act_m[k], th_m[k]) for k in common if k[1] == st]
        if not pairs:
            continue
        by_stage[st] = {
            "count": float(len(pairs)),
            "actual_p50_ms": float(np.percentile([a.duration_ms for a, _ in pairs], 50)),
            "theory_p50_ms": float(np.percentile([t.duration_ms for _, t in pairs], 50)),
            "dur_mae_ms": float(np.mean([abs(a.duration_ms - t.duration_ms) for a, t in pairs])),
            "dur_mape_pct": float(
                np.mean([abs(a.duration_ms - t.duration_ms) / max(a.duration_ms, 0.1) for a, t in pairs]) * 100.0
            ),
            "start_mae_ms": float(np.mean([abs(a.start_ms - t.start_ms) for a, t in pairs])),
        }
    def _cnt(ivs: list[Interval]) -> dict[str, int]:
        c = Counter(f"{iv.stage}:{iv.partition_id}:B{iv.batch_size}" for iv in ivs)
        return {k: int(v) for k, v in sorted(c.items())}
    cnt = _cnt
    return {
        "matched_stages": len(common), "by_stage": by_stage,
        "actual_dispatch_counts": cnt(actual), "theory_dispatch_counts": cnt(theory),
        "actual_count": len(actual), "theory_count": len(theory),
    }


def render_gantt_svg(
    actual: list[Interval], theory: list[Interval], *, window_ms: float = 220.0,
    title: str = "Theory vs Measured Timeline",
) -> str:
    if not actual:
        return ""
    w_start = max(0.0, actual[len(actual) // 2].start_ms - 20.0)
    w_end = w_start + window_ms
    colors = {"vision": "#2563eb", "prefill": "#d97706", "action": "#059669"}
    w_px, h_px, pad_l, pad_r = 960, 270, 92, 24
    x_of = lambda t: pad_l + (t - w_start) / max(window_ms, 1.0) * (w_px - pad_l - pad_r)  # noqa: E731
    parts = [
        f'<svg viewBox="0 0 {w_px} {h_px}" width="100%" xmlns="http://www.w3.org/2000/svg" '
        'style="background:#ffffff;border:1px solid #cbd5e1;border-radius:8px;font-family:system-ui,sans-serif">',
        f'<text x="{pad_l}" y="24" fill="#0f172a" font-size="14" font-weight="700">{html.escape(title)}</text>',
    ]
    for i, (st, col) in enumerate(colors.items()):
        lx = w_px - 240 + i * 76
        parts.append(f'<rect x="{lx}" y="13" width="10" height="10" rx="2" fill="{col}"/>')
        parts.append(f'<text x="{lx + 14}" y="22" fill="#334155" font-size="11">{st}</text>')
    for track_idx, (label, ivs, y0) in enumerate([("Theoretical", theory, 52), ("Measured Device", actual, 152)]):
        parts.append(f'<text x="12" y="{y0 + 36}" fill="#0f172a" font-size="12" font-weight="600">{label}</text>')
        for row_i, st in enumerate(("vision", "prefill", "action")):
            ry = y0 + row_i * 26
            parts.append(
                f'<line x1="{pad_l}" y1="{ry + 10}" x2="{w_px - pad_r}" y2="{ry + 10}" '
                'stroke="#e2e8f0" stroke-width="1"/>'
            )
            for iv in ivs:
                if iv.stage != st or iv.end_ms < w_start or iv.start_ms > w_end:
                    continue
                x1, x2 = max(pad_l, x_of(iv.start_ms)), min(w_px - pad_r, x_of(iv.end_ms))
                if x2 > x1 + 0.5:
                    parts.append(
                        f'<rect x="{x1:.1f}" y="{ry}" width="{max(1.5, x2 - x1):.1f}" height="20" rx="3" '
                        f'fill="{colors[st]}" opacity="0.88"/>'
                    )
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    p = argparse.ArgumentParser(description="Compare theoretical DAGSlackScheduler schedule vs GPU trace.")
    p.add_argument("--config", "--profile", dest="config", type=Path, required=True)
    p.add_argument("--schedule-trace", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--out-svg", type=Path, default=None)
    p.add_argument("--vision-max-batch", type=int, default=1)
    p.add_argument("--prefill-max-batch", type=int, default=1)
    p.add_argument("--action-max-batch", type=int, default=4)
    p.add_argument("--allowed-batch-json", default="")
    p.add_argument("--lanes-json", default="")
    p.add_argument("--scheduler-overrides", default="{}")
    p.add_argument("--title", default="Theory vs Measured Device Timeline")
    args = p.parse_args()

    bundle = SchedulerBundleConfig.from_yaml(args.config)
    dag = TaskDAG(_make_vla_graph(), bundle.hardware)
    pol = PolicyConfig.from_mapping(bundle.policy, json.loads(args.scheduler_overrides or "{}"))
    actual, arrivals, t0_s = parse_schedule_trace(args.schedule_trace)
    allowed = (
        {k: tuple(int(x) for x in v) for k, v in json.loads(args.allowed_batch_json).items()}
        if args.allowed_batch_json else None
    )
    lanes = {k: int(v) for k, v in json.loads(args.lanes_json).items()} if args.lanes_json else None
    theory = simulate_theoretical(
        arrivals, dag, pol, t0_s=t0_s,
        max_batch_by_stage={
            "vision": args.vision_max_batch, "prefill": args.prefill_max_batch, "action": args.action_max_batch
        },
        allowed_batch_sizes=allowed, lanes_per_stage=lanes,
    )
    fid = compute_fidelity(actual, theory)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(fid, indent=2), encoding="utf-8")
    print("[FIDELITY]", json.dumps(fid, indent=2))
    if args.out_svg is not None:
        args.out_svg.parent.mkdir(parents=True, exist_ok=True)
        args.out_svg.write_text(render_gantt_svg(actual, theory, title=args.title), encoding="utf-8")


if __name__ == "__main__":
    main()
