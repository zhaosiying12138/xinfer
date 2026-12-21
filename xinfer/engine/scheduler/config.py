"""Dual-section YAML configuration loader for hardware profiles and RTOS policy."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
import math
from pathlib import Path
from typing import Any

import yaml

SCHEMA_VERSION = 1

MODEL_ALIASES: dict[str, tuple[str, ...]] = {
    "wall-oss-1.0-nano": ("wall-oss-1.0-nano", "wall_oss_1_0_nano"),
    "wall_oss_1_0_nano": ("wall-oss-1.0-nano", "wall_oss_1_0_nano"),
    "wall-oss-0.5": ("wall-oss-0.5", "wall_oss_0_5"),
    "wall_oss_0_5": ("wall-oss-0.5", "wall_oss_0_5"),
}


def canonical_model_names(model_name: str) -> tuple[str, ...]:
    return MODEL_ALIASES.get(str(model_name), (str(model_name),))


def _pos_finite(name: str, value: float, *, allow_zero: bool = False) -> float:
    val = float(value)
    if not math.isfinite(val) or (val < 0.0 if allow_zero else val <= 0.0):
        raise ValueError(f"{name} must be finite and {'>= 0' if allow_zero else '> 0'}, got {value!r}")
    return val


@dataclass(frozen=True)
class StageTimingStats:
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    cv: float = 0.0

    def __post_init__(self) -> None:
        p50 = _pos_finite("p50_ms", self.p50_ms)
        p95 = _pos_finite("p95_ms", self.p95_ms)
        p99 = _pos_finite("p99_ms", self.p99_ms)
        _pos_finite("mean_ms", self.mean_ms)
        _pos_finite("cv", self.cv, allow_zero=True)
        if p99 + 1e-3 < p50 or p95 + 1e-3 < p50:
            raise ValueError(f"invalid quantile ordering: p50={p50}, p95={p95}, p99={p99}")


@dataclass(frozen=True)
class IngressDecodeConfig:
    enabled: bool = True
    worker_threads: int = 4
    max_batch_size: int = 4

    def __post_init__(self) -> None:
        if self.worker_threads < 1 or self.max_batch_size < 1:
            raise ValueError(f"ingress_decode counts must be >= 1, got {self.worker_threads}/{self.max_batch_size}")


@dataclass(frozen=True)
class VertexHardwareSpec:
    stream_priority: int = 0
    timings: dict[int, StageTimingStats] = field(default_factory=dict)
    priority_tier: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.stream_priority, bool) or not isinstance(self.stream_priority, int):
            raise ValueError(f"stream_priority must be an integer, got {self.stream_priority!r}")
        tier = self.priority_tier
        if tier is None:
            tier = "high" if self.stream_priority < 0 else "normal"
            object.__setattr__(self, "priority_tier", tier)
        elif tier not in ("high", "normal"):
            raise ValueError(f"priority_tier must be 'high' or 'normal', got {tier!r}")
        for b in self.timings:
            if isinstance(b, bool) or not isinstance(b, int) or b < 1:
                raise ValueError(f"batch size key must be an integer >= 1, got {b!r}")


@dataclass(frozen=True)
class InterferenceEntry:
    p50_ms: float
    p95_ms: float
    p99_ms: float
    alpha: float

    def __post_init__(self) -> None:
        for k in ("p50_ms", "p95_ms", "p99_ms", "alpha"):
            _pos_finite(f"interference.{k}", getattr(self, k))


@dataclass
class HardwareProfile:
    model: str = "unknown"
    arch: str = "unknown"
    quantization: str = "bf16"
    device_name: str = ""
    compute_units: int = 0
    sm_count: int | None = None
    ingress_decode: IngressDecodeConfig = field(default_factory=IngressDecodeConfig)
    stages: dict[str, VertexHardwareSpec] = field(default_factory=dict)
    interference_matrix: dict[tuple[str, str], InterferenceEntry] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.sm_count is None:
            self.sm_count = int(self.compute_units)
        elif self.compute_units == 0 and self.sm_count:
            self.compute_units = int(self.sm_count)
        else:
            self.compute_units = int(self.compute_units)
            self.sm_count = int(self.sm_count)


@dataclass
class PolicyConfig:
    """Dimensionless RTOS scheduling parameters and ablation switches."""

    default_budget_ms: float = 150.0
    wire_headroom_ms: float = 2.5
    safety_margin_ms: float = 10.0
    drain_band_ms: float = 20.0
    urgent_budget_ms: float = 120.0
    slack_budget_ms: float = 220.0
    max_defer_ms: float = 22.0
    forecast_horizon_ms: float = 30.0
    lookahead_backlog_limit: int = 8
    critical_flush_slack_ms: float = 22.0
    min_batch_saving_ms: float = 0.35
    min_coalesce_margin_ms: float = 0.25
    coalesce_min_inflight: int = 2
    coalesce_window_scale: float = 0.85
    coalesce_window_min_ms: float = 1.5
    coalesce_window_max_ms: float = 3.5
    busy_coalesce_boost_ms: float = 1.5
    vertex_coalesce_ms: dict[str, float] = field(default_factory=dict)
    self_contention_alpha_cap: float = 1.90
    funnel_dominance_margin: float = 0.05
    multi_sink_alpha_cap: float = 1.35
    superadditive_margin: float = 0.02
    saturation_expand_inflight: int = 4
    sink_funnel_inflight: int | None = None
    max_active_upstream: int | None = None
    vertex_concurrency_caps: dict[str, int] = field(default_factory=dict)
    ewma_alpha: float = 0.25
    enable_gc_freeze: bool = True
    enable_auto_period_deadline: bool = True
    enable_blocking_guard: bool = True
    enable_wave_coalescing: bool = True
    enable_pareto_pairing: bool = True
    enable_shared_slack_rta: bool = True
    enable_serialization: bool = True
    enable_edf: bool = True
    enable_progress_drain: bool = True
    enable_batching: bool = True
    enable_n1_fastpath: bool = True

    def __post_init__(self) -> None:
        _pos_finite("default_budget_ms", self.default_budget_ms)
        for k in ("wire_headroom_ms", "safety_margin_ms", "drain_band_ms"):
            _pos_finite(k, getattr(self, k), allow_zero=True)
        if not 0.0 <= float(self.ewma_alpha) <= 1.0:
            raise ValueError(f"ewma_alpha must be in [0, 1], got {self.ewma_alpha!r}")

    @classmethod
    def from_mapping(cls, base: PolicyConfig | None = None, overrides: Mapping[str, Any] | None = None) -> PolicyConfig:
        merged = asdict(base) if base is not None else asdict(cls())
        valid = {f.name for f in fields(cls)}
        for key, val in (overrides or {}).items():
            if key not in valid:
                raise ValueError(f"unknown scheduler policy parameter: {key!r}")
            if isinstance(val, Mapping) and isinstance(merged.get(key), dict):
                merged[key] = {**merged[key], **dict(val)}
            else:
                merged[key] = val
        return cls(**merged)


@dataclass
class SchedulerBundleConfig:
    """Top-level dual-section YAML configuration binding hardware profile and policy."""

    schema_version: int = SCHEMA_VERSION
    hardware: HardwareProfile = field(default_factory=HardwareProfile)
    policy: PolicyConfig = field(default_factory=PolicyConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> SchedulerBundleConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise ValueError(f"scheduler YAML {path} must define a top-level mapping")
        return cls.from_dict(raw, source=str(path))

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], *, source: str = "<dict>") -> SchedulerBundleConfig:
        if raw.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"{source}: expected schema_version={SCHEMA_VERSION}, got {raw.get('schema_version')!r}")
        meta, hw_raw, pol_raw = raw.get("metadata") or {}, raw.get("hardware_profile") or {}, raw.get("policy") or {}
        if not all(isinstance(x, Mapping) for x in (meta, hw_raw, pol_raw)):
            raise ValueError(f"{source}: metadata, hardware_profile, and policy must be mappings")
        dec_raw = hw_raw.get("ingress_decode") or {}
        if not isinstance(dec_raw, Mapping):
            raise ValueError(f"{source}: hardware_profile.ingress_decode must be a mapping")
        ingress = IngressDecodeConfig(
            enabled=bool(dec_raw.get("enabled", True)),
            worker_threads=int(dec_raw.get("worker_threads", 4)),
            max_batch_size=int(dec_raw.get("max_batch_size", 4)),
        )
        stages: dict[str, VertexHardwareSpec] = {}
        for v_name, spec_raw in (hw_raw.get("stages") or {}).items():
            if not isinstance(spec_raw, Mapping):
                raise ValueError(f"{source}: stage {v_name!r} spec must be a mapping")
            timings = {
                int(b): StageTimingStats(
                    float(t["p50"]), float(t.get("p95", t["p99"])), float(t["p99"]),
                    float(t.get("mean", t["p50"])), float(t.get("cv", 0.0)),
                )
                for b, t in (spec_raw.get("timings_ms") or {}).items()
            }
            stages[str(v_name)] = VertexHardwareSpec(
                int(spec_raw.get("stream_priority", 0)),
                timings,
                priority_tier=spec_raw.get("priority_tier"),
            )
        interference: dict[tuple[str, str], InterferenceEntry] = {}
        for pair_key, v in (hw_raw.get("interference_matrix") or {}).items():
            parts = str(pair_key).split("||")
            if len(parts) != 2 or not parts[0] or not parts[1]:
                raise ValueError(f"{source}: interference key must be 'u||v', got {pair_key!r}")
            interference[(parts[0], parts[1])] = InterferenceEntry(
                float(v["p50"]), float(v.get("p95", v["p99"])), float(v["p99"]), float(v["alpha"])
            )
        raw_cu = meta.get("compute_units")
        if raw_cu in (None, 0, "0"):
            raw_cu = meta.get("sm_count", 0)
        cu = int(0 if raw_cu is None else raw_cu)
        hw = HardwareProfile(
            model=str(meta.get("model", "unknown")), arch=str(meta.get("arch", "unknown")),
            quantization=str(meta.get("quantization", "bf16")), device_name=str(meta.get("device_name", "")),
            compute_units=cu, sm_count=cu, ingress_decode=ingress, stages=stages,
            interference_matrix=interference,
        )
        return cls(SCHEMA_VERSION, hw, PolicyConfig.from_mapping(None, pol_raw))

    def to_yaml_dict(self) -> dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "metadata": {
                "model": self.hardware.model, "arch": self.hardware.arch, "quantization": self.hardware.quantization,
                "device_name": self.hardware.device_name, "compute_units": int(self.hardware.compute_units),
                "sm_count": int(
                    self.hardware.sm_count if self.hardware.sm_count is not None else self.hardware.compute_units
                ),
                "measured": {"method": "benchmarks/rt_calibrate.py"},
            },
            "hardware_profile": {
                "ingress_decode": asdict(self.hardware.ingress_decode),
                "stages": {
                    v: {
                        "priority_tier": str(s.priority_tier or ("high" if s.stream_priority < 0 else "normal")),
                        "stream_priority": int(s.stream_priority),
                        "timings_ms": {
                            int(b): {
                                "p50": round(t.p50_ms, 4), "p95": round(t.p95_ms, 4),
                                "p99": round(t.p99_ms, 4), "mean": round(t.mean_ms, 4), "cv": round(t.cv, 5),
                            }
                            for b, t in sorted(s.timings.items())
                        },
                    }
                    for v, s in self.hardware.stages.items()
                },
                "interference_matrix": {
                    f"{u}||{v}": {
                        "p50": round(e.p50_ms, 4), "p95": round(e.p95_ms, 4),
                        "p99": round(e.p99_ms, 4), "alpha": round(e.alpha, 4),
                    }
                    for (u, v), e in self.hardware.interference_matrix.items()
                },
            },
            "policy": {
                "default_budget_ms": self.policy.default_budget_ms, "wire_headroom_ms": self.policy.wire_headroom_ms,
                "ewma_alpha": self.policy.ewma_alpha,
                "enable_auto_period_deadline": self.policy.enable_auto_period_deadline,
                "enable_blocking_guard": self.policy.enable_blocking_guard,
                "enable_wave_coalescing": self.policy.enable_wave_coalescing,
            },
        }


def normalize_quant_label(quantization: str | Mapping[str, Any] | None) -> str:
    """Normalize a quantization option string or group mapping into a canonical family label."""
    if quantization is None:
        return "bf16"
    if isinstance(quantization, Mapping):
        if "groups" in quantization and isinstance(quantization["groups"], Mapping):
            quantization = quantization["groups"]
        vals = {str(v).lower() for v in quantization.values() if v is not None and str(v).lower() != "bf16"}
        if len(vals) == 1:
            return next(iter(vals))
        return "bf16" if not vals else sorted(vals)[0]
    return str(quantization).lower() or "bf16"


def default_config_path(
    model_name: str, quantization: str | Mapping[str, Any] = "bf16", *, arch: str | None = None
) -> Path | None:
    """Locate a packaged YAML profile under ``xinfer/config/realtime/`` for ``arch`` and ``quantization``."""
    if not arch or str(arch) == "unknown":
        return None
    root = Path(__file__).resolve().parents[2] / "config" / "realtime"
    arch_s = str(arch)
    quant = normalize_quant_label(quantization)
    candidates = [f"{arch_s}-{quant}.yaml"]
    if quant.startswith("mxfp8") and f"{arch_s}-mxfp8.yaml" not in candidates:
        candidates.append(f"{arch_s}-mxfp8.yaml")
    if f"{arch_s}-bf16.yaml" not in candidates:
        candidates.append(f"{arch_s}-bf16.yaml")
    for fname in candidates:
        for alias in canonical_model_names(str(model_name)):
            if (cand := root / alias / fname).is_file():
                return cand
    return None
