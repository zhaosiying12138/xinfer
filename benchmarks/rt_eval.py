#!/usr/bin/env python3
"""Real-time evaluation suite: mixed-criticality (heterog), step-burst overload, point ablation, and CPU microbench."""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time
from typing import Any

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
for p in (str(_REPO), str(_REPO / "benchmarks")):
    if p not in sys.path:
        sys.path.insert(0, p)

from xinfer.engine.scheduler import (  # noqa: E402
    ActiveDispatch,
    ActiveLedger,
    DAGSlackScheduler,
    HardwareProfile,
    PolicyConfig,
    RequestMeta,
    SchedulerBundleConfig,
    StageTimingStats,
    TaskDAG,
    VertexHardwareSpec,
    default_config_path,
)
from xinfer.models.interface import Stage, StageGraph  # noqa: E402


def _start_server(
    args: argparse.Namespace, serve_args: list[str], out_dir: Path
) -> tuple[subprocess.Popen, dict[str, str]]:
    dev_str = str(args.device or f"cuda:{args.gpu}")
    dev_kind, _, dev_idx_s = dev_str.partition(":")
    dev_idx = dev_idx_s or str(args.gpu)
    orig_pp = os.environ.get("PYTHONPATH", "")
    env = {
        **os.environ, "XINFER_OPS_STRICT": "1",
        "PYTHONPATH": f"{_REPO}{os.pathsep}{orig_pp}" if orig_pp else str(_REPO),
    }
    if dev_kind == "cuda":
        busy = subprocess.check_output(
            ["nvidia-smi", "-i", dev_idx, "--query-compute-apps=pid", "--format=csv,noheader"], text=True
        ).strip()
        if busy:
            raise RuntimeError(f"GPU {dev_idx} is not idle (active PIDs: {busy})")
        env["CUDA_VISIBLE_DEVICES"] = dev_idx
        serve_dev = "cuda:0"
    elif dev_kind == "npu":
        env["ASCEND_RT_VISIBLE_DEVICES"] = dev_idx
        serve_dev = "npu:0"
    else:
        serve_dev = dev_str
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        args.python, "-m", "xinfer.entrypoints.serve", "--model", args.model, "--checkpoint", args.checkpoint,
        "--device", serve_dev, "--model-options", args.model_options, "--port", str(args.port),
        "--resolved-config", str(out_dir / "resolved.json"), "--warmup", *args.warmup, *serve_args,
    ]
    log_path = out_dir / "server.log"
    log_f = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, cwd=str(_REPO), env=env)
    t0 = time.time()
    while "XINFER READY" not in log_path.read_text(errors="replace"):
        if proc.poll() is not None or time.time() - t0 > 240:
            proc.kill()
            proc.wait()
            log_f.close()
            raise RuntimeError(f"Server failed/timed out; see {log_path}")
        time.sleep(1.0)
    return proc, env


def _stop_server(proc: subprocess.Popen) -> None:
    proc.send_signal(signal.SIGINT)
    try:
        proc.wait(timeout=120)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def _summarize_group(rows: list[dict[str, Any]], *, budget_default_ms: float = 150.0) -> dict[str, Any]:
    good = [r for r in rows if r.get("ok") and r.get("server_infer_ms") is not None]
    if not good:
        return {"count": 0, "errors": len(rows)}
    sv = [float(r["server_infer_ms"]) for r in good]
    cl = [float(r["client_ms"]) for r in good]
    bms = [float(r.get("budget_ms", budget_default_ms)) for r in good]
    win = max(0.001, max(float(r["end_s"]) for r in good) - min(float(r["start_s"]) for r in good))
    p50, p95, p99 = (float(np.percentile(sv, q)) for q in (50, 95, 99))
    return {
        "count": len(good), "errors": sum(1 for r in rows if not r.get("ok")),
        "p50": p50, "p95": p95, "p99": p99, "max": float(max(sv)), "std": float(np.std(sv)),
        "gap_p99_p50": p99 - p50, "ratio_p99_p50": p99 / max(p50, 1e-6),
        "client_p50": float(np.percentile(cl, 50)), "client_p99": float(np.percentile(cl, 99)),
        "dmr": sum(1 for s, b in zip(sv, bms) if s > b) / len(sv),
        "max_tardiness_ms": float(max(max(0.0, s - b) for s, b in zip(sv, bms))),
        "underflow_ms": float(sum(float(r.get("underflow_ms") or 0.0) for r in good)),
        "qps": len(good) / win,
    }


def _robot_worker(task: dict[str, Any]) -> dict[str, Any]:
    from robot_load import exchange, flow_steps, load_requests, result_fields, unpackb
    from virtual_robot import Observations, VirtualRobot, actions
    from websockets.sync.client import connect

    req_pool = load_requests(task["requests_file"]) if task.get("requests_file") else None
    obs = None if req_pool else Observations(f"robot-{task['robot']}")
    robot = VirtualRobot(task["max_inference_delay"])
    budget_ms, p_ov = float(task["budget_ms"]), task.get("period_override_s")
    rows: list[dict[str, Any]] = []
    try:
        with connect(task["url"], max_size=None, compression=None, open_timeout=task["timeout_s"]) as ws:
            steps = flow_steps(unpackb(ws.recv(timeout=task["timeout_s"])))
            time.sleep(max(0.0, task["start_at"] - time.time()))
            start, seq = time.perf_counter(), 0
            while True:
                if task.get("end_at_s") is not None and time.time() - task["t0_epoch"] >= task["end_at_s"]:
                    break
                if task.get("end_at_s") is None and seq >= task["requests"]:
                    break
                target = (
                    0.0 if seq == 0 else max(robot.last_response_s or 0.0, seq * float(p_ov))
                    if p_ov is not None else max(robot.last_response_s or 0.0, robot.next_trigger_s or 0.0)
                )
                time.sleep(max(0.0, start + target - time.perf_counter()))
                if task.get("end_at_s") is not None and time.time() - task["t0_epoch"] >= task["end_at_s"]:
                    break
                fields = robot.rtc_fields(time.perf_counter() - start)
                req = dict(req_pool[seq % len(req_pool)]) if req_pool is not None else obs.make(fields, steps)
                req["robot_id"], req["response_budget_ms"] = f"robot-{task['robot']}", budget_ms
                row: dict[str, Any] = {
                    "round": task["round"], "robot": task["robot"], "priority_class": task["priority_class"],
                    "budget_ms": budget_ms, "sequence": seq, "warmup": seq < task["warmup_requests"],
                    "t_rel_s": time.time() - task["t0_epoch"],
                }
                try:
                    resp, sent, recv = exchange(ws, req, task["timeout_s"])
                except Exception as exc:  # noqa: BLE001
                    rows.append({**row, "ok": False, "error": repr(exc)})
                    break
                row.update(result_fields(resp, sent, recv))
                poses = actions(resp) if row["ok"] else None
                if row["ok"] and poses is None:
                    row.update(ok=False, error="missing poses")
                if row["ok"]:
                    row.update(robot.on_response(recv - sent, recv - start, poses))
                else:
                    robot.last_response_s = recv - start
                rows.append(row)
                seq += 1
        return {"rows": rows, "error": None}
    except Exception as exc:  # noqa: BLE001
        return {"rows": rows, "error": repr(exc)}


def run_heterog(args: argparse.Namespace) -> None:
    from virtual_robot import REQUEST_PERIOD_S

    out_dir = Path(args.out)
    proc, _ = _start_server(args, json.loads(args.serve_args_json), out_dir)
    all_rows, round_summaries = [], []
    ctx = multiprocessing.get_context("spawn")
    try:
        for rnd in range(1, args.rounds + 1):
            delays = np.random.default_rng([args.start_seed, rnd]).uniform(0.0, REQUEST_PERIOD_S, args.robots).tolist()
            start_at = time.time() + 2.0
            tasks = [
                {
                    "url": f"ws://127.0.0.1:{args.port}", "robot": r,
                    "priority_class": "urgent" if r % 2 == 0 else "slack",
                    "budget_ms": args.urgent_budget_ms if r % 2 == 0 else args.slack_budget_ms,
                    "period_override_s": None if r % 2 == 0 else args.slack_period_s,
                    "requests": args.requests, "warmup_requests": args.warmup_requests,
                    "requests_file": list(args.requests_file), "round": rnd, "max_inference_delay": 6,
                    "timeout_s": 30.0, "start_at": start_at + delays[r], "t0_epoch": start_at,
                }
                for r in range(args.robots)
            ]
            with ctx.Pool(args.robots) as pool:
                res = pool.map(_robot_worker, tasks)
            rows = [row for item in res for row in item["rows"] if not row.get("warmup")]
            all_rows.extend(rows)
            urg = _summarize_group(
                [r for r in rows if r["priority_class"] == "urgent"], budget_default_ms=args.urgent_budget_ms
            )
            slk = _summarize_group(
                [r for r in rows if r["priority_class"] == "slack"], budget_default_ms=args.slack_budget_ms
            )
            ovr = _summarize_group(rows)
            round_summaries.append({"round": rnd, "urgent": urg, "slack": slk, "overall": ovr})
            print(
                f"[HETEROG R{rnd}] urgent P50/P99={urg.get('p50', 0):.1f}/{urg.get('p99', 0):.1f} "
                f"DMR={urg.get('dmr', 0) * 100:.2f}% | slack P50/P99={slk.get('p50', 0):.1f}/{slk.get('p99', 0):.1f} "
                f"QPS={ovr.get('qps', 0):.1f}", flush=True,
            )
    finally:
        _stop_server(proc)
    summary = {
        "robots": args.robots, "urgent_budget_ms": args.urgent_budget_ms, "slack_budget_ms": args.slack_budget_ms,
        "pooled_urgent": _summarize_group(
            [r for r in all_rows if r["priority_class"] == "urgent"], budget_default_ms=args.urgent_budget_ms
        ),
        "pooled_slack": _summarize_group(
            [r for r in all_rows if r["priority_class"] == "slack"], budget_default_ms=args.slack_budget_ms
        ),
        "pooled_overall": _summarize_group(all_rows),
        "round_median_urgent_p50": float(statistics.median(r["urgent"]["p50"] for r in round_summaries)),
        "round_median_urgent_p99": float(statistics.median(r["urgent"]["p99"] for r in round_summaries)),
        "round_median_urgent_dmr": float(statistics.median(r["urgent"]["dmr"] for r in round_summaries)),
        "round_median_slack_p50": float(statistics.median(r["slack"]["p50"] for r in round_summaries)),
        "round_median_slack_p99": float(statistics.median(r["slack"]["p99"] for r in round_summaries)),
        "rounds": round_summaries,
    }
    (out_dir / "heterog_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def run_bursty(args: argparse.Namespace) -> None:
    from virtual_robot import REQUEST_PERIOD_S

    out_dir = Path(args.out)
    proc, _ = _start_server(args, json.loads(args.serve_args_json), out_dir)
    total_robots = args.base_robots + args.burst_robots
    ctx = multiprocessing.get_context("spawn")
    try:
        rng = np.random.default_rng([args.start_seed, 101])
        base_d = rng.uniform(0.0, REQUEST_PERIOD_S, args.base_robots).tolist()
        burst_d = rng.uniform(0.0, REQUEST_PERIOD_S, args.burst_robots).tolist()
        start_wall, total_s = time.time() + 2.0, args.pre_s + args.burst_s + args.post_s
        common = dict(url=f"ws://127.0.0.1:{args.port}", priority_class="normal", budget_ms=150.0,
                      period_override_s=None, requests=10000, warmup_requests=0,
                      requests_file=list(args.requests_file), round=1, max_inference_delay=6,
                      timeout_s=30.0, t0_epoch=start_wall)
        tasks = [
            {**common, "robot": r, "start_at": start_wall + base_d[r], "end_at_s": total_s}
            for r in range(args.base_robots)
        ] + [
            {**common, "robot": args.base_robots + j, "start_at": start_wall + args.pre_s + burst_d[j],
             "end_at_s": args.pre_s + args.burst_s}
            for j in range(args.burst_robots)
        ]
        with ctx.Pool(total_robots) as pool:
            res = pool.map(_robot_worker, tasks)
    finally:
        _stop_server(proc)

    rows = [row for item in res for row in item["rows"]]
    t_end = args.pre_s + args.burst_s
    pre = [r for r in rows if 1.0 <= r["t_rel_s"] < args.pre_s]
    burst = [r for r in rows if args.pre_s <= r["t_rel_s"] < t_end]
    post = [r for r in rows if r["t_rel_s"] >= t_end]
    recovery_s, t_cur = None, t_end
    while t_cur <= total_s - 0.5:
        win = [float(r["server_infer_ms"]) for r in post
               if r.get("ok") and t_cur <= r["t_rel_s"] < t_cur + 1.0 and r.get("server_infer_ms") is not None]
        if len(win) >= 5 and float(np.percentile(win, 99)) <= args.recovery_ms:
            recovery_s = t_cur - t_end
            break
        t_cur += 0.25
    out = {
        "base_robots": args.base_robots, "burst_robots": args.burst_robots,
        "pre_burst": _summarize_group(pre), "burst": _summarize_group(burst),
        "post_burst": _summarize_group(post), "recovery_time_s": recovery_s,
    }
    print(f"[BURSTY] {json.dumps(out, indent=2)}", flush=True)
    (out_dir / "bursty_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def run_ablation_point(args: argparse.Namespace) -> None:
    out_dir, load_dir = Path(args.out), Path(args.out) / "load"
    proc, env = _start_server(args, json.loads(args.serve_args_json), out_dir)
    try:
        cmd = [
            args.python, str(_REPO / "benchmarks" / "robot_load.py"), "--url", f"ws://127.0.0.1:{args.port}",
            "--robots", str(args.robots), "--requests", str(args.requests),
            "--warmup-requests", str(args.warmup_requests), "--rounds", str(args.rounds),
            "--start-seed", str(args.start_seed), "--out", str(load_dir),
        ]
        if args.requests_file:
            cmd.extend(["--requests-file", *args.requests_file])
        subprocess.run(cmd, cwd=str(_REPO), env=env, check=True)
    finally:
        _stop_server(proc)
    rd_list, pooled_srv = [], []
    for p in sorted(load_dir.glob("round_*.csv")):
        with p.open("r", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r.get("warmup", "").lower() == "false"]
        good = [r for r in rows if r.get("ok", "").lower() == "true" and r.get("server_infer_ms")]
        if not good:
            continue
        sv = [float(r["server_infer_ms"]) for r in good]
        cl = [float(r["client_ms"]) for r in good if r.get("client_ms")]
        pooled_srv.extend(sv)
        win = max(0.001, max(float(r["end_s"]) for r in good) - min(float(r["start_s"]) for r in good))
        p50, p95, p99 = (float(np.percentile(sv, q)) for q in (50, 95, 99))
        rd_list.append({
            "p50": p50, "p95": p95, "p99": p99, "max": float(max(sv)),
            "gap_p99_p50": p99 - p50, "ratio_p99_p50": p99 / max(p50, 1e-6),
            "dmr_150": sum(1 for x in sv if x > 150.0) / len(sv),
            "underflow_ms": sum(float(r["underflow_ms"]) for r in rows if r.get("underflow_ms")),
            "qps": len(sv) / win,
            "client_p50": float(np.percentile(cl, 50)) if cl else 0.0,
            "client_p99": float(np.percentile(cl, 99)) if cl else 0.0,
            "errors": sum(1 for r in rows if r.get("ok", "").lower() != "true"),
        })
    med = {k: float(statistics.median(rd[k] for rd in rd_list)) for k in rd_list[0]} if rd_list else {}
    pooled = {}
    if pooled_srv:
        pp50, pp95, pp99 = (float(np.percentile(pooled_srv, q)) for q in (50, 95, 99))
        pooled = {"p50": pp50, "p95": pp95, "p99": pp99, "gap_p99_p50": pp99 - pp50,
                  "dmr_150": sum(1 for x in pooled_srv if x > 150.0) / len(pooled_srv)}
    m = {"robots": args.robots, "round_median": med, "pooled": pooled, "rounds": rd_list}
    (out_dir / "metrics.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    print(f"[POINT N={args.robots}] {json.dumps(med, indent=2)}", flush=True)


def run_cpu_microbench(args: argparse.Namespace) -> None:
    class _Req:
        def __init__(self, rid: int, dl: float) -> None:
            self.id, self.deadline_s, self.robot = rid, dl, f"r{rid % 8}"

    sg = StageGraph(
        Stage("vision", "encode_images"), Stage("prefill", "prefill", depends_on=("vision",)),
        Stage("action", "denoise", depends_on=("prefill",)),
    )
    arch = args.arch or None
    if arch is None and not args.config:
        try:
            from xinfer.platforms import resolve_platform

            arch = resolve_platform(args.device or f"cuda:{args.gpu}").capabilities.arch
        except Exception:  # noqa: BLE001
            arch = None
    cfg_path = Path(args.config) if args.config else default_config_path(args.model, args.quantization, arch=arch)
    if cfg_path is not None and cfg_path.is_file():
        bundle = SchedulerBundleConfig.from_yaml(cfg_path)
        dag, pol_cfg = TaskDAG(sg, bundle.hardware), bundle.policy
    else:
        hw = HardwareProfile(
            model=args.model, quantization="mxfp8",
            stages={
                "vision": VertexHardwareSpec(0, {1: StageTimingStats(1.85, 1.9, 1.95, 1.85, 0.01)}),
                "prefill": VertexHardwareSpec(0, {1: StageTimingStats(3.29, 3.33, 3.35, 3.29, 0.01)}),
                "action": VertexHardwareSpec(-1, {
                    1: StageTimingStats(3.62, 3.63, 3.64, 3.62, 0.01),
                    2: StageTimingStats(4.18, 4.20, 4.21, 4.18, 0.01),
                    4: StageTimingStats(5.35, 5.36, 5.37, 5.35, 0.01),
                }),
            },
        )
        dag, pol_cfg = TaskDAG(sg, hw), PolicyConfig()

    sched, now = DAGSlackScheduler(dag, pol_cfg), 100.0
    ledger_act = ActiveLedger()
    ledger_act.register_dispatch(
        now_s=now, dag=dag, dispatch=ActiveDispatch("action_0", "action", 0, now, now + 0.004, 2, (99, 100), now + 0.06)
    )
    regimes = {
        "n1_idle": ({"vision": [_Req(1, now + 0.15)], "prefill": [], "action": []},
                    {1: RequestMeta(1, "r0", now, 150.0, now + 0.15)}, ActiveLedger()),
        "n8_active": (
            {"vision": [_Req(i, now + 0.10 + i * 0.005) for i in range(4)],
             "prefill": [_Req(10 + i, now + 0.09 + i * 0.005) for i in range(2)], "action": [_Req(20, now + 0.08)]},
            {i: RequestMeta(i, f"r{i % 8}", now, 150.0, now + 0.10 + i * 0.005) for i in (0, 1, 2, 3, 10, 11, 20)},
            ActiveLedger(),
        ),
        "n16_cosched": (
            {"vision": [_Req(i, now + 0.10 + i * 0.004) for i in range(6)],
             "prefill": [_Req(20 + i, now + 0.09 + i * 0.004) for i in range(4)],
             "action": [_Req(40 + i, now + 0.07 + i * 0.004) for i in range(2)]},
            {i: RequestMeta(i, f"r{i % 16}", now, 150.0, now + 0.10)
             for i in (0, 1, 2, 3, 4, 5, 20, 21, 22, 23, 40, 41)},
            ledger_act,
        ),
    }
    lanes = {"vision": 0, "prefill": 0, "action": 0}
    max_b = {"vision": 2, "prefill": 4, "action": 4}
    empty_w: dict[str, list[Any]] = {"vision": [], "prefill": [], "action": []}
    out: dict[str, dict[str, float]] = {}
    for name, (rdy, metas, ledger) in regimes.items():
        kw = dict(now_s=now, ready_by_stage=rdy, waiting_dep_by_stage=empty_w,
                  active_dispatches=ledger.active_dispatches(), free_lanes=lanes,
                  compatible_batch_fn=lambda *_: True, max_batch_by_stage=max_b, requests_by_id=metas, ledger=ledger)
        for _ in range(500):
            sched.decide_dispatch(**kw)
        samples = []
        for _ in range(args.iters):
            t0 = time.perf_counter_ns()
            sched.decide_dispatch(**kw)
            samples.append((time.perf_counter_ns() - t0) / 1000.0)
        out[name] = {
            "p50_us": float(np.percentile(samples, 50)), "p95_us": float(np.percentile(samples, 95)),
            "p99_us": float(np.percentile(samples, 99)), "max_us": float(max(samples)),
            "mean_us": float(np.mean(samples)),
        }
    print(f"[CPU MICROBENCH {args.iters} iters]\n{json.dumps(out, indent=2)}", flush=True)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="Real-time VLA scheduling evaluation suite.")
    p.add_argument("--mode", choices=("heterog", "bursty", "point", "cpu_bench"), required=True)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--device", default="")
    p.add_argument("--arch", default="")
    p.add_argument("--quantization", default="mxfp8")
    p.add_argument("--model", default="wall-oss-1.0-nano")
    p.add_argument("--checkpoint", default="")
    p.add_argument("--model-options", default='{"quantization":"mxfp8","image_preprocess_device":"gpu"}')
    p.add_argument("--port", type=int, default=35600)
    p.add_argument("--warmup", nargs="*", default=[])
    p.add_argument("--requests-file", nargs="*", default=[])
    p.add_argument("--serve-args-json", default="[]")
    p.add_argument("--robots", type=int, default=12)
    p.add_argument("--requests", type=int, default=60)
    p.add_argument("--warmup-requests", type=int, default=15)
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--start-seed", type=int, default=0)
    p.add_argument("--urgent-budget-ms", type=float, default=90.0)
    p.add_argument("--slack-budget-ms", type=float, default=400.0)
    p.add_argument("--slack-period-s", type=float, default=None)
    p.add_argument("--base-robots", type=int, default=12)
    p.add_argument("--burst-robots", type=int, default=6)
    p.add_argument("--pre-s", type=float, default=5.0)
    p.add_argument("--burst-s", type=float, default=5.0)
    p.add_argument("--post-s", type=float, default=6.0)
    p.add_argument("--recovery-ms", type=float, default=80.0)
    p.add_argument("--config", "--profile", dest="config", default="")
    p.add_argument("--iters", type=int, default=10000)
    p.add_argument("--out", default="")
    args = p.parse_args()
    dispatch = {
        "heterog": run_heterog, "bursty": run_bursty,
        "point": run_ablation_point, "cpu_bench": run_cpu_microbench,
    }
    dispatch[args.mode](args)


if __name__ == "__main__":
    main()
