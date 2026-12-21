"""Unit tests for the graph-theoretic RTOS scheduler, TaskDAG, DispatchKernel, and platform YAML config."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from echo_model import EchoModel
from xinfer.engine import device_images
from xinfer.engine.core import Engine, EngineConfig
from xinfer.engine.scheduler import (
    ActiveDispatch,
    ActiveLedger,
    DAGSlackScheduler,
    DispatchKernel,
    HardwareProfile,
    IngressHeap,
    InterferenceEntry,
    PhaseArrivalForecaster,
    PolicyConfig,
    RequestMeta,
    SchedulerBundleConfig,
    StageTimingStats,
    TaskDAG,
    VertexHardwareSpec,
    build_scheduler,
    default_config_path,
)
from xinfer.models.interface import PreparedRequest, Stage, StageGraph
from xinfer.platforms import resolve_platform
from xinfer.platforms.interface import PlatformCapabilities


@dataclass
class _Req:
    id: int
    robot: str | None
    deadline_s: float
    events: dict[str, object] = field(default_factory=dict)
    dispatched: set[str] = field(default_factory=set)
    inputs_ready: object = None


@dataclass
class _Ev:
    done: bool

    def query(self) -> bool:
        return self.done


def _diamond_dag(*, sink_stream_priority: int = -1, sink_priority_tier: str | None = None) -> TaskDAG:
    sg = StageGraph(
        Stage("ingest", "s0"),
        Stage("branch_a", "s1", depends_on="ingest"),
        Stage("branch_b", "s2", depends_on="ingest"),
        Stage("fuse", "s3", depends_on=("branch_a", "branch_b")),
        Stage("decode_out", "s4", depends_on="fuse"),
    )
    t = lambda p50, p99: StageTimingStats(p50, (p50 + p99) / 2.0, p99, p50)  # noqa: E731
    hw = HardwareProfile(
        model="diamond",
        stages={
            "ingest": VertexHardwareSpec(0, {1: t(2.0, 2.2), 2: t(3.0, 3.2)}),
            "branch_a": VertexHardwareSpec(0, {1: t(4.0, 4.2)}),
            "branch_b": VertexHardwareSpec(0, {1: t(8.0, 8.5)}),
            "fuse": VertexHardwareSpec(0, {1: t(3.0, 3.2), 2: t(4.4, 4.6)}),
            "decode_out": VertexHardwareSpec(
                sink_stream_priority, {1: t(5.0, 5.2), 2: t(6.0, 6.2)}, priority_tier=sink_priority_tier
            ),
        },
        interference_matrix={
            ("ingest", "ingest"): InterferenceEntry(3.1, 3.2, 3.3, 1.55),
            ("fuse", "fuse"): InterferenceEntry(5.5, 5.6, 5.7, 1.83),
            ("decode_out", "fuse"): InterferenceEntry(9.0, 9.2, 9.4, 1.80),
            ("fuse", "decode_out"): InterferenceEntry(3.6, 3.7, 3.8, 1.20),
            ("decode_out", "decode_out"): InterferenceEntry(5.6, 5.7, 5.8, 1.12),
        },
    )
    return TaskDAG(sg, hw)


@pytest.mark.parametrize(
    ("model", "quant", "multi_up", "superadd", "kappa_p"),
    [
        ("wall-oss-1.0-nano", "mxfp8", True, True, 2),
        ("wall-oss-1.0-nano", "bf16", True, True, 2),
        ("wall-oss-0.5", "bf16", False, False, 2),
    ],
)
def test_yaml_profiles_and_schema_validation(tmp_path: Path, model, quant, multi_up, superadd, kappa_p):
    sg = StageGraph(
        Stage("vision", "e"), Stage("prefill", "p", depends_on="vision"), Stage("action", "a", depends_on="prefill")
    )
    path = default_config_path(model, quant, arch="sm120")
    assert path is not None
    bundle = SchedulerBundleConfig.from_yaml(path)
    dag = TaskDAG(sg, bundle.hardware)
    got = (dag.allow_multi_upstream(), dag.has_sink_superadditive_conflict(), dag.self_concurrency_cap("prefill"))
    assert got == (multi_up, superadd, kappa_p)
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({"schema_version": 2}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        SchedulerBundleConfig.from_yaml(bad)
    with pytest.raises(ValueError, match="unknown scheduler policy"):
        PolicyConfig.from_mapping(None, {"unknown_knob": 1})


@pytest.mark.parametrize("arch", ["sm120", "ascend950dt9582"])
@pytest.mark.parametrize("model", ["wall-oss-1.0-nano", "wall-oss-0.5"])
@pytest.mark.parametrize("quant", ["bf16", "mxfp8"])
def test_packaged_realtime_yamls_parse_and_resolve(arch, model, quant):
    if arch == "sm120" and model == "wall-oss-0.5" and quant == "mxfp8":
        path = default_config_path(model, quant, arch=arch)
        assert path is not None and path.name == f"{arch}-bf16.yaml"
        return
    path = default_config_path(model, quant, arch=arch)
    assert path is not None and path.name == f"{arch}-{quant}.yaml"
    bundle = SchedulerBundleConfig.from_yaml(path)
    assert bundle.hardware.arch == arch
    assert bundle.hardware.compute_units > 0
    assert bundle.hardware.sm_count == bundle.hardware.compute_units
    assert set(bundle.hardware.stages) == {"vision", "prefill", "action"}
    expected_tier = "high" if arch == "sm120" else bundle.hardware.stages["action"].priority_tier
    assert bundle.hardware.stages["action"].priority_tier in ("high", "normal")
    assert expected_tier == bundle.hardware.stages["action"].priority_tier
    if arch == "ascend950dt9582":
        assert all(spec.stream_priority == 0 for spec in bundle.hardware.stages.values())
        assert bundle.hardware.stages["action"].priority_tier == "high"


def test_hardware_profile_compute_units_and_default_config_lookup():
    assert default_config_path("wall-oss-0.5", "bf16") is None
    assert default_config_path("wall-oss-0.5", "bf16", arch="unknown") is None
    mxfp8_cfg = default_config_path(
        "wall-oss-1.0-nano", {"groups": {"vision": "mxfp8", "action": "bf16"}}, arch="sm120"
    )
    assert mxfp8_cfg is not None and mxfp8_cfg.name == "sm120-mxfp8.yaml"

    raw_sm_only = {
        "schema_version": 1,
        "metadata": {"model": "m", "arch": "sm120", "quantization": "bf16", "sm_count": 170},
        "hardware_profile": {"stages": {"action": {"timings_ms": {1: {"p50": 5.0, "p99": 6.0}}}}},
        "policy": {},
    }
    b1 = SchedulerBundleConfig.from_dict(raw_sm_only)
    assert b1.hardware.compute_units == 170 and b1.hardware.sm_count == 170
    assert b1.hardware.stages["action"].priority_tier == "normal"

    raw_cu_only = {
        "schema_version": 1,
        "metadata": {"model": "m", "arch": "ascend950dt9582", "quantization": "bf16", "compute_units": 32},
        "hardware_profile": {
            "stages": {
                "action": {
                    "priority_tier": "high",
                    "stream_priority": 0,
                    "timings_ms": {1: {"p50": 5.0, "p99": 6.0}},
                }
            }
        },
        "policy": {},
    }
    b2 = SchedulerBundleConfig.from_dict(raw_cu_only)
    assert b2.hardware.compute_units == 32 and b2.hardware.sm_count == 32
    assert b2.hardware.stages["action"].priority_tier == "high"
    dumped = b2.to_yaml_dict()
    assert dumped["metadata"]["compute_units"] == 32 and dumped["metadata"]["sm_count"] == 32
    assert dumped["hardware_profile"]["stages"]["action"]["priority_tier"] == "high"


def test_platform_priority_tier_lowering_and_zero_priority_shared_slack():
    cuda_caps = PlatformCapabilities("cuda", "sm120", True, True, False, None, 170, 32, stream_priority_range=(-5, 0))
    npu_caps = PlatformCapabilities(
        "ascend", "ascend950dt9582", False, False, False, None, 32, 64, stream_priority_range=None
    )
    assert cuda_caps.lower_stage_priority("high") == -1
    assert cuda_caps.lower_stage_priority("normal") == 0
    assert npu_caps.lower_stage_priority("high") == 0
    assert npu_caps.lower_stage_priority("normal") == 0

    dag = _diamond_dag(sink_stream_priority=0, sink_priority_tier="high")
    assert dag.is_high_priority("decode_out") is True
    assert dag.is_high_priority("fuse") is False
    ledger, t0 = ActiveLedger(), 100.0
    d_tight = ActiveDispatch("decode_out_0", "decode_out", 0, t0, t0 + 0.005, 1, (1,), t0 + 0.006, "urgent")
    ledger.register_dispatch(now_s=t0, dag=dag, dispatch=d_tight)
    t1 = t0 + 0.0025
    ledger.advance_clock(t1, dag)
    assert ledger.check_shared_slack_admission(
        "fuse", t1, dag, cand_deadline_s=t0 + 0.150, cand_priority_class="slack"
    ) is False


def test_diamond_dag_critical_path_and_runqueue():
    dag = _diamond_dag()
    assert dag.tail_critical_path_ms("ingest", quantile="p99") == pytest.approx(8.5 + 3.2 + 5.2)
    assert dag.self_concurrency_cap("fuse") == 1 and dag.self_concurrency_cap("ingest") == 2
    assert dag.is_superadditive_pair("decode_out", "fuse")
    kernel, sched = DispatchKernel(dag), DAGSlackScheduler(dag, PolicyConfig(enable_blocking_guard=False))
    now, r1, r2 = 50.0, _Req(1, "r0", 50.12), _Req(2, "r1", 50.08)
    kernel.active_metas = {
        1: RequestMeta(1, "r0", now, 120.0, r1.deadline_s),
        2: RequestMeta(2, "r1", now, 80.0, r2.deadline_s),
    }
    for r in (r1, r2):
        kernel.runq.enqueue_sources(r, dag)
    kernel.runq.promote_ready(now, dag, kernel.active_metas, chain_on_dispatch=True, allow_chain_init=True)
    cmd = sched.decide_dispatch(
        now_s=now, ready_by_stage=kernel.runq.ready,
        waiting_dep_by_stage={k: list(v) for k, v in kernel.runq.dep_waiting.items()},
        active_dispatches={}, free_lanes={v: 0 for v in dag.vertices}, compatible_batch_fn=lambda *_: True,
        max_batch_by_stage={v: 2 for v in dag.vertices}, requests_by_id=kernel.active_metas, ledger=kernel.ledger,
    )
    assert cmd is not None and cmd.stage == "ingest" and [r.id for r in cmd.requests] == [2, 1]
    r2.dispatched.add("branch_a")
    kernel.runq.enqueue_dependents([r2], "branch_a", dag)
    assert not kernel.runq.dep_waiting["fuse"]
    r2.dispatched.add("branch_b")
    kernel.runq.enqueue_dependents([r2], "branch_b", dag)
    assert len(kernel.runq.dep_waiting["fuse"]) == 1


def test_runqueue_tuple_inputs_ready_and_hw_stream_priorities_sink_batching():
    sg = StageGraph(
        Stage("vision", "e"), Stage("prefill", "p", depends_on="vision"), Stage("action", "a", depends_on="prefill")
    )
    cfg_nano = default_config_path("wall-oss-1.0-nano", "bf16", arch="ascend950dt9582")
    dag = TaskDAG(sg, SchedulerBundleConfig.from_yaml(cfg_nano).hardware)
    kernel = DispatchKernel(dag)
    now = 30.0
    ev_upload, ev_decode = _Ev(True), _Ev(False)
    r_wait = _Req(1, "r0", now + 0.150, inputs_ready=(ev_upload, ev_decode))
    r_go = _Req(2, "r1", now + 0.160, inputs_ready=(_Ev(True), _Ev(True)))
    kernel.active_metas = {
        1: RequestMeta(1, "r0", now, 150.0, r_wait.deadline_s),
        2: RequestMeta(2, "r1", now, 160.0, r_go.deadline_s),
    }
    kernel.runq.enqueue_sources(r_wait, dag)
    kernel.runq.enqueue_sources(r_go, dag)
    kernel.runq.promote_ready(now, dag, kernel.active_metas, chain_on_dispatch=False, allow_chain_init=False)
    assert [r.id for r in kernel.runq.ready["vision"]] == [2]
    ev_decode.done = True
    kernel.runq.promote_ready(now + 0.001, dag, kernel.active_metas, chain_on_dispatch=False, allow_chain_init=False)
    assert [r.id for r in kernel.runq.ready["vision"]] == [2, 1]

    # When hw_stream_priorities=False (e.g. Ascend NPU), non-preempted sink paths batch multiple ready requests.
    dag_nonsup = TaskDAG(
        sg, SchedulerBundleConfig.from_yaml(default_config_path("wall-oss-0.5", "bf16", arch="sm120")).hardware
    )
    r_a = _Req(10, "r0", now + 0.120, events={"prefill": _Ev(False)})
    r_b = _Req(11, "r1", now + 0.130, events={"prefill": _Ev(False)})
    metas = {
        10: RequestMeta(10, "r0", now - 0.01, 120.0, r_a.deadline_s, completed_stages=("vision",)),
        11: RequestMeta(11, "r1", now - 0.01, 130.0, r_b.deadline_s, completed_stages=("vision",)),
    }
    kw = dict(
        now_s=now,
        ready_by_stage={"vision": [], "prefill": [], "action": [r_a, r_b]},
        waiting_dep_by_stage={"vision": [], "prefill": [], "action": []},
        active_dispatches={},
        free_lanes={"vision": 0, "prefill": 0, "action": 0},
        compatible_batch_fn=lambda *_: True,
        max_batch_by_stage={"vision": 1, "prefill": 1, "action": 4},
        requests_by_id=metas,
    )
    pol_cfg = PolicyConfig(enable_wave_coalescing=False, enable_blocking_guard=False)
    sched_npu = DAGSlackScheduler(dag_nonsup, pol_cfg, hw_stream_priorities=False)
    cmd_npu = sched_npu.decide_dispatch(**kw)
    assert cmd_npu is not None and [r.id for r in cmd_npu.requests] == [10, 11]

    sched_cuda = DAGSlackScheduler(dag_nonsup, pol_cfg, hw_stream_priorities=True)
    cmd_cuda = sched_cuda.decide_dispatch(**kw)
    assert cmd_cuda is not None and [r.id for r in cmd_cuda.requests] == [10]

    # use_done path: r_a done, r_b pending -> hw_stream_priorities=False pools all ready requests, True only done_reqs.
    r_a.events["prefill"] = _Ev(True)
    assert [r.id for r in sched_npu.decide_dispatch(**kw).requests] == [10, 11]
    assert [r.id for r in sched_cuda.decide_dispatch(**kw).requests] == [10]

    # build_scheduler propagates hw_stream_priorities to DAGSlackScheduler.
    built, _ = build_scheduler(
        "realtime", stage_graph=sg, model_name="wall-oss-0.5", quantization="bf16",
        arch="sm120", hw_stream_priorities=False,
    )
    assert built.hw_stream_priorities is False


def test_active_ledger_progress_and_shared_slack_rta():
    dag, ledger, t0 = _diamond_dag(), ActiveLedger(), 100.0
    d_tight = ActiveDispatch("decode_out_0", "decode_out", 0, t0, t0 + 0.005, 1, (1,), t0 + 0.006, "urgent")
    ledger.register_dispatch(now_s=t0, dag=dag, dispatch=d_tight)
    t1 = t0 + 0.0025
    ledger.advance_clock(t1, dag)
    assert ledger.entries["decode_out_0"].progress == pytest.approx(0.5, abs=1e-4)
    assert ledger.check_shared_slack_admission(
        "fuse", t1, dag, cand_deadline_s=t0 + 0.150, cand_priority_class="slack"
    ) is False
    ledger2 = ActiveLedger()
    d_loose = ActiveDispatch("decode_out_0", "decode_out", 0, t0, t0 + 0.005, 1, (1,), t0 + 0.100)
    ledger2.register_dispatch(now_s=t0, dag=dag, dispatch=d_loose)
    assert ledger2.check_shared_slack_admission("fuse", t1, dag, cand_deadline_s=t0 + 0.150) is True
    d_fuse = ActiveDispatch("fuse_0", "fuse", 0, t1, t1 + 0.0036, 1, (2,), t0 + 0.150)
    ledger2.register_dispatch(now_s=t1, dag=dag, dispatch=d_fuse)
    assert (ledger2.entries["decode_out_0"].dispatch.expected_end_s - t1) * 1000.0 == pytest.approx(4.5, abs=1e-3)


def test_edge_coalescing_hold_and_timer_rescue():
    sg = StageGraph(
        Stage("vision", "e"), Stage("prefill", "p", depends_on="vision"), Stage("action", "a", depends_on="prefill")
    )
    cfg_05 = default_config_path("wall-oss-0.5", "bf16", arch="sm120")
    dag = TaskDAG(sg, SchedulerBundleConfig.from_yaml(cfg_05).hardware)
    sched, now = DAGSlackScheduler(dag, PolicyConfig(enable_wave_coalescing=False)), 200.0
    r1 = _Req(1, "r0", now + 0.150, events={"prefill": _Ev(True)})
    r2 = _Req(2, "r1", now + 0.155, events={"prefill": _Ev(False)})
    metas = {
        1: RequestMeta(1, "r0", now - 0.025, 150.0, r1.deadline_s, completed_stages=("vision", "prefill")),
        2: RequestMeta(2, "r1", now - 0.020, 150.0, r2.deadline_s, completed_stages=("vision",)),
    }
    act = {"prefill_0": ActiveDispatch("prefill_0", "prefill", 0, now - 0.020, now + 0.001, 1, (2,), r2.deadline_s)}
    kw = dict(
        ready_by_stage={"vision": [], "prefill": [], "action": [r1, r2]},
        waiting_dep_by_stage={"vision": [], "prefill": [], "action": []},
        active_dispatches=act, free_lanes={"vision": 0, "prefill": 1, "action": 0},
        compatible_batch_fn=lambda *_: True, max_batch_by_stage={"vision": 1, "prefill": 1, "action": 4},
        requests_by_id=metas, waiting_count=1,
    )
    assert sched.decide_dispatch(now_s=now, **kw) is None and sched.next_wakeup_hint_s(now) is not None
    cmd = sched.decide_dispatch(now_s=now + 0.015, **kw)
    assert cmd is not None and cmd.stage == "action" and [r.id for r in cmd.requests] == [1]


def test_forecaster_period_tightening_blocking_guard_and_ingress_heap():
    sg = StageGraph(
        Stage("vision", "e"), Stage("prefill", "p", depends_on="vision"), Stage("action", "a", depends_on="prefill")
    )
    cfg_05 = default_config_path("wall-oss-0.5", "bf16", arch="sm120")
    dag = TaskDAG(sg, SchedulerBundleConfig.from_yaml(cfg_05).hardware)
    fc = PhaseArrivalForecaster(default_period_s=0.100, min_samples=3)
    pol = PolicyConfig(enable_blocking_guard=True, enable_wave_coalescing=False)
    sched = DAGSlackScheduler(dag, pol, forecaster=fc)
    for k in range(5):
        m = RequestMeta(k, "u0", 10.0 + k * 0.065, 150.0, 10.0 + k * 0.065 + 0.150)
        sched.record_arrival(m, m.arrival_s)
        if k >= 3:
            assert m.budget_ms == pytest.approx(62.5, abs=0.2)
    now = 10.320
    r_slack = _Req(9, "s0", now + 0.400, events={"vision": _Ev(True)})
    m_slack = RequestMeta(
        9, "s0", now - 0.015, 400.0, r_slack.deadline_s, priority_class="slack", completed_stages=("vision",)
    )
    assert sched.decide_dispatch(
        now_s=now, ready_by_stage={"vision": [], "prefill": [r_slack], "action": []},
        waiting_dep_by_stage={"vision": [], "prefill": [], "action": []}, active_dispatches={},
        free_lanes={"vision": 0, "prefill": 0, "action": 0}, compatible_batch_fn=lambda *_: True,
        max_batch_by_stage={"vision": 1, "prefill": 1, "action": 4}, requests_by_id={9: m_slack},
    ) is None
    sched.record_disconnect("u0")
    assert fc.locked_period_ms("u0") is None
    heap = IngressHeap()
    for rid, dl in ((1, 10.2), (2, 10.05), (3, 10.1)):
        heap.push(dl, rid, rid)
    assert heap.pop_batch(2) == [2, 3]


def test_device_image_decoder_forwards_optional_kwargs(monkeypatch):
    seen_calls = []

    def fake_factory(device, *, image_quantize=None, max_num_cpu_threads: int = 2):
        seen_calls.append((device, image_quantize, max_num_cpu_threads))
        return SimpleNamespace(device=torch.device("cpu"))

    monkeypatch.setattr(device_images, "jpeg_decoder_for", fake_factory)
    monkeypatch.setattr(device_images, "image_pipeline_for", lambda *_: None)

    dec_default = device_images.DeviceImageDecoder("cpu")
    dec_opts = device_images.DeviceImageDecoder("cpu", image_quantize="custom_quant", max_num_cpu_threads=6)
    assert dec_default.device == torch.device("cpu") and dec_opts.device == torch.device("cpu")
    assert seen_calls == [("cpu", None, 2), ("cpu", "custom_quant", 6)]

    legacy_calls = []

    def legacy_factory(device):
        legacy_calls.append(device)
        return SimpleNamespace(device=torch.device("cpu"))

    monkeypatch.setattr(device_images, "jpeg_decoder_for", legacy_factory)
    device_images.DeviceImageDecoder("cpu", image_quantize="custom_quant", max_num_cpu_threads=6)
    assert legacy_calls == ["cpu"]


def test_copy_to_host_batch_mutates_hosts_in_place(monkeypatch):
    engine = Engine(EchoModel.from_checkpoint("unused", device="cpu", scale=2.0), resolve_platform("cpu"), start=False)

    class _Stream:
        def wait_event(self, ev):
            pass

    class _Event:
        def record(self, stream=None):
            pass

    engine._device_module = SimpleNamespace(Event=_Event)
    engine._stream_context = lambda stream: contextlib.nullcontext()
    engine._in_engine_loop = False
    lane = SimpleNamespace(copy_stream=_Stream(), stream=None, record=lambda: _Event())

    orig_empty = torch.empty

    def cpu_empty(*size, **kwargs):
        kwargs.pop("pin_memory", None)
        return orig_empty(*size, **kwargs)

    class _DevTensor(torch.Tensor):
        def record_stream(self, stream):
            pass

    monkeypatch.setattr(torch, "empty", cpu_empty)
    hosts: list[dict] = []
    out = {"y": torch.tensor([[1.0, 2.0], [3.0, 4.0]]).as_subclass(_DevTensor)}
    returned_hosts, ev = engine._copy_to_host("act", lane, out, 2, hosts=hosts)
    assert ev is not None
    assert returned_hosts is hosts
    assert len(hosts) == 2
    assert torch.equal(hosts[0]["y"], torch.tensor([[1.0, 2.0]]))
    assert torch.equal(hosts[1]["y"], torch.tensor([[3.0, 4.0]]))


def test_engine_realtime_serving_and_trace(tmp_path: Path):
    trace_file = tmp_path / "trace.jsonl"
    cfg = EngineConfig(scheduler="realtime", schedule_trace_out=str(trace_file))
    engine = Engine(EchoModel.from_checkpoint("unused", device="cpu", scale=2.0), resolve_platform("cpu"), cfg)
    try:
        futs = [
            engine.submit(
                PreparedRequest({"x": torch.full((4,), float(i))}),
                robot=f"r{i}", budget_ms=90.0 if i == 2 else 200.0,
            )
            for i in range(4)
        ]
        for i, fut in enumerate(futs):
            assert torch.allclose(fut.result(timeout=10)["y"], torch.full((4,), float(i) * 2.0 + 1.0))
    finally:
        engine.shutdown()
    assert len(trace_file.read_text(encoding="utf-8").strip().splitlines()) >= 12


def test_wall_nano_cuda_vs_npu_batch_size_resolution(monkeypatch):
    """WallOSS10Nano defaults to B1..4 on CUDA under both fifo/realtime and unlocks B1..4 under realtime on NPU."""
    from xinfer.config import ExplicitSettings, resolve
    from xinfer.models.interface import Capabilities, Stage, StageGraph, VLAModel
    from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano
    from xinfer.platforms.interface import Platform

    class _FakeNano(VLAModel):
        stage_graph = StageGraph(
            Stage("vision", "e"), Stage("prefill", "p", depends_on="vision"), Stage("action", "a", depends_on="prefill")
        )
        numerics = "optimized"

        def __init__(self, dev_type: str):
            self.inv_freq = SimpleNamespace(device=SimpleNamespace(type=dev_type))
            self.config = SimpleNamespace(num_steps=10)
            self.stage_ops = {"vision": (), "prefill": (), "action": ()}

        def capabilities(self):
            return Capabilities(
                batch_sizes={"vision": (1,), "prefill": (1,), "action": (1, 2, 3, 4)},
                num_steps=10,
            )

    # Verify WallOSS10Nano.capabilities stays device-agnostic while resolve() enforces platform defaults.
    st = SimpleNamespace(stage_ops=())
    fake_self = SimpleNamespace(
        numerics="optimized",
        vision=st, prefill_stack=st, action=st,
        stage_ops={"vision": (), "prefill": (), "action": ()},
        config=SimpleNamespace(num_steps=10),
    )
    assert WallOSS10Nano.capabilities(fake_self).default_batch_sizes == {}
    assert WallOSS10Nano.capabilities(fake_self).batch_sizes["action"] == (1, 2, 3, 4)

    cuda_plat = Platform(
        "cuda-sm120", "cuda:0",
        PlatformCapabilities("cuda", "sm120", True, True, False, None, 170, 32, stream_priority_range=(-5, 0)),
    )
    npu_plat = Platform(
        "ascend-ascend950dt9582", "npu:0",
        PlatformCapabilities(
            "ascend", "ascend950dt9582", False, False, False, None, 32, 64, stream_priority_range=None
        ),
    )

    nano_cuda = _FakeNano("cuda")
    for sched_mode in ("fifo", "realtime"):
        res = resolve(
            nano_cuda, cuda_plat, model_name="wall-oss-1.0-nano", quantization="mxfp8",
            tuned=False, scheduler=sched_mode,
        )
        assert res.value("batch_sizes.action") == [1, 2, 3, 4]

    nano_npu = _FakeNano("npu")
    res_npu_fifo = resolve(
        nano_npu, npu_plat, model_name="wall-oss-1.0-nano", quantization="mxfp8", tuned=False, scheduler="fifo"
    )
    assert res_npu_fifo.value("batch_sizes.action") == [1]
    res_npu_rt = resolve(
        nano_npu, npu_plat, model_name="wall-oss-1.0-nano", quantization="mxfp8", tuned=False, scheduler="realtime"
    )
    assert res_npu_rt.value("batch_sizes.action") == [1, 2, 3, 4]
    res_explicit = resolve(
        nano_npu, npu_plat, model_name="wall-oss-1.0-nano", quantization="mxfp8",
        tuned=False, explicit=ExplicitSettings(max_batch={"action": 2}), scheduler="realtime",
    )
    assert res_explicit.value("batch_sizes.action") == [1, 2]


def test_completion_fence_tuple_and_realtime_step_poll_error_and_cancel():
    """_CompletionFence supports tuples; _step_realtime polls upload batcher, drains errors, and cancels with fence."""
    from concurrent.futures import Future
    from xinfer.engine.core import _CompletionFence

    engine = Engine(
        EchoModel.from_checkpoint("unused", device="cpu", scale=2.0),
        resolve_platform("cpu"), EngineConfig(scheduler="realtime"), start=False,
    )
    ev_a, ev_b = _Ev(True), _Ev(False)
    fence = _CompletionFence(engine, (ev_a, ev_b))
    assert not fence.query()
    ev_b.done = True
    assert fence.query()
    assert not _CompletionFence(engine, (None,)).query()

    class _Boom:
        def query(self):
            raise RuntimeError("broken event")

    bad_errors = []
    bad_fence = _CompletionFence(SimpleNamespace(_fail_device=bad_errors.append), (_Ev(True), _Boom()))
    assert not bad_fence.query() and bad_fence.event is None and len(bad_errors) == 1

    # Cancellation forwards composite fence to _finish_request instead of after=None.
    recorded_after = []
    orig_finish = engine._finish_request
    engine._finish_request = lambda req, locked=False, after=None: (
        recorded_after.append(after), orig_finish(req, locked=locked, after=after)
    )
    ev_up, ev_dec, ev_stg = _Ev(False), _Ev(True), _Ev(False)
    fut_cancel = Future()
    fut_cancel.cancel()
    req_cancel = SimpleNamespace(
        id=99, future=fut_cancel, inputs_ready=(ev_up, ev_dec), events={"act": ev_stg},
        outputs={}, handle=None, upload_slab=None, inputs=None, meta=None, submitted_at=0.0, robot=None,
    )
    engine._cancel_request(req_cancel)
    assert len(recorded_after) == 1 and isinstance(recorded_after[0], _CompletionFence)
    assert recorded_after[0].event == (ev_up, ev_dec, ev_stg)
    assert not recorded_after[0].query()
    ev_up.done = True
    ev_stg.done = True
    assert recorded_after[0].query()

    # _step_realtime polls _upload_batcher.poll() during normal operation and drains on _device_error.
    polled = []
    engine._upload_batcher = SimpleNamespace(poll=lambda: polled.append(True))
    engine._step_realtime()
    assert polled == [True]

    fut_fail = Future()
    req_fail = SimpleNamespace(
        id=101, future=fut_fail, inputs_ready=None, events={}, outputs={},
        handle=None, upload_slab=None, inputs=None, meta=None, submitted_at=0.0, robot=None,
    )
    engine._rt_kernel.runq.dep_waiting["act"].append(req_fail)
    engine._device_error = RuntimeError("device fault")
    assert engine._step_realtime() is True
    assert not engine._rt_kernel.runq.dep_waiting["act"]
    with pytest.raises(RuntimeError, match="device fault"):
        fut_fail.result()


def test_yaml_compute_units_fallback_and_timeline_priority():
    """SchedulerBundleConfig compute_units fallback to sm_count and timeline priority derivation."""
    import importlib.util
    import sys

    # 1. SchedulerBundleConfig.from_dict compute_units: None / 0 -> sm_count fallback.
    for cu_val in (None, 0):
        bundle = SchedulerBundleConfig.from_dict({
            "schema_version": 1,
            "metadata": {
                "model": "m", "arch": "sm120", "quantization": "bf16", "compute_units": cu_val, "sm_count": 170
            },
            "hardware_profile": {"stages": {"action": {"timings_ms": {1: {"p50": 5.0, "p99": 6.0}}}}},
            "policy": {},
        })
        assert bundle.hardware.compute_units == 170 and bundle.hardware.sm_count == 170

    # 2. tools/rt_timeline_compare.py simulate_theoretical derives hw_stream_priorities from hardware profile.
    mod_path = Path(__file__).resolve().parents[2] / "tools" / "rt_timeline_compare.py"
    spec = importlib.util.spec_from_file_location("rt_timeline_compare", mod_path)
    assert spec is not None and spec.loader is not None
    rtc = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = rtc
    spec.loader.exec_module(rtc)

    seen_hw_prio = []
    orig_sched_cls = rtc.DAGSlackScheduler

    def _spy_sched(dag, config=None, *, hw_stream_priorities=True, **kw):
        seen_hw_prio.append(hw_stream_priorities)
        return orig_sched_cls(dag, config, hw_stream_priorities=hw_stream_priorities, **kw)

    rtc.DAGSlackScheduler = _spy_sched
    for arch, expect_prio in (("sm120", True), ("ascend950dt9582", False)):
        dag = TaskDAG(
            None,
            SchedulerBundleConfig.from_yaml(default_config_path("wall-oss-1.0-nano", "mxfp8", arch=arch)).hardware,
        )
        arr = [{"request_id": 0, "ts_s": 0.0, "ready_s": 0.0, "budget_ms": 150.0, "deadline_s": 0.15, "robot": "r0"}]
        ivs = rtc.simulate_theoretical(arr, dag, t0_s=0.0)
        assert len(ivs) == 3
        assert seen_hw_prio[-1] is expect_prio
