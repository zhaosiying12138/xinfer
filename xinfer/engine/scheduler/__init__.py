"""Graph-theoretic RTOS scheduler: YAML config, TaskDAG, DispatchKernel, and DAGSlackScheduler."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .base import ActiveDispatch, DispatchCommand, RequestMeta, ScheduleTrace, TraceRecord
from .config import (
    MODEL_ALIASES,
    HardwareProfile,
    IngressDecodeConfig,
    InterferenceEntry,
    PolicyConfig,
    SchedulerBundleConfig,
    StageTimingStats,
    VertexHardwareSpec,
    canonical_model_names,
    default_config_path,
    normalize_quant_label,
)
from .dag import TaskDAG
from .fifo import FifoScheduler
from .forecaster import ForecastedArrival, PhaseArrivalForecaster
from .kernel import ActiveLedger, ActiveLedgerEntry, DispatchKernel, IngressHeap, VertexRunQueue, WakeupMultiplexer
from .policy import DAGSlackScheduler


def build_scheduler(
    kind: str, *, stage_graph: Any = None, model_name: str = "unknown",
    quantization: str | Mapping[str, Any] = "bf16", arch: str | None = None,
    config_path: str | Path | None = None, default_budget_ms: float | None = None,
    overrides: Mapping[str, Any] | None = None, hw_stream_priorities: bool = True,
) -> tuple[DAGSlackScheduler | FifoScheduler, TaskDAG | None]:
    """Instantiate a scheduling policy and (for realtime mode) its calibrated ``TaskDAG``."""
    if str(kind).lower() == "fifo":
        return FifoScheduler(default_budget_ms=150.0 if default_budget_ms is None else float(default_budget_ms)), None
    quant_label = normalize_quant_label(quantization)
    cfg_file = (
        Path(config_path) if config_path is not None
        else default_config_path(model_name, quant_label, arch=arch)
    )
    bundle = (
        SchedulerBundleConfig.from_yaml(cfg_file)
        if cfg_file is not None and cfg_file.is_file()
        else SchedulerBundleConfig(
            hardware=HardwareProfile(model=str(model_name), arch=str(arch or "unknown"), quantization=quant_label)
        )
    )
    ov: dict[str, Any] = dict(overrides) if overrides else {}
    if default_budget_ms is not None and "default_budget_ms" not in ov:
        ov["default_budget_ms"] = float(default_budget_ms)
    pol = PolicyConfig.from_mapping(bundle.policy, ov)
    dag = TaskDAG(stage_graph, bundle.hardware, ewma_alpha=pol.ewma_alpha)
    return DAGSlackScheduler(dag, pol, hw_stream_priorities=hw_stream_priorities), dag


__all__ = [
    "ActiveDispatch", "ActiveLedger", "ActiveLedgerEntry", "DAGSlackScheduler", "DispatchCommand",
    "DispatchKernel", "FifoScheduler", "ForecastedArrival", "HardwareProfile", "IngressDecodeConfig",
    "IngressHeap", "InterferenceEntry", "MODEL_ALIASES", "PhaseArrivalForecaster", "PolicyConfig",
    "RequestMeta", "ScheduleTrace", "SchedulerBundleConfig", "StageTimingStats", "TaskDAG",
    "TraceRecord", "VertexHardwareSpec", "VertexRunQueue", "WakeupMultiplexer", "build_scheduler",
    "canonical_model_names", "default_config_path", "normalize_quant_label",
]
