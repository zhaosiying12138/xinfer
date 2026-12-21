"""Core real-time scheduler data records and JSONL trace collector."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass
class RequestMeta:
    """Real-time metadata tracked by the RTOS dispatch kernel for one admitted request."""

    request_id: int
    robot: str | None
    arrival_s: float
    budget_ms: float
    deadline_s: float
    explicit_budget: bool = False
    admitted_s: float | None = None
    ready_s: float | None = None
    priority_class: str = "normal"  # "urgent" | "normal" | "slack"
    completed_stages: tuple[str, ...] = ()
    last_stage_done_s: float | None = None
    first_seen_waiting_at: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ActiveDispatch:
    """One active non-preemptive GPU dispatch tracked in ``ActiveLedger``."""

    stream_id: str
    stage: str
    lane_index: int
    start_s: float
    expected_end_s: float
    batch_size: int
    request_ids: tuple[int, ...] = ()
    min_deadline_s: float = float("inf")
    priority_class: str = "normal"


@dataclass(frozen=True)
class DispatchCommand:
    """Scheduler decision: dispatch ``stage`` for ``requests`` on ``lane_index``."""

    stage: str
    requests: tuple[Any, ...]
    lane_index: int = 0
    stream_id: str = ""
    expected_duration_ms: float = 0.0
    reason: str = ""

    def __post_init__(self) -> None:
        if not self.stream_id:
            object.__setattr__(self, "stream_id", f"{self.stage}_{self.lane_index}")


@dataclass(frozen=True)
class TraceRecord:
    """One scheduler/GPU execution event for theory-vs-actual timeline verification."""

    kind: str  # "arrive" | "admit" | "ready" | "dispatch" | "gpu_end" | "complete"
    ts_s: float
    request_id: int
    robot: str | None = None
    stage: str | None = None
    batch_size: int = 1
    partition_id: str = "full"
    lane_index: int = 0
    deadline_s: float | None = None
    slack_ms: float | None = None
    expected_ms: float | None = None
    gpu_duration_ms: float | None = None
    reason: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        d = asdict(self)
        if not d["extra"]:
            del d["extra"]
        return json.dumps(d)


class ScheduleTrace:
    """Buffered JSONL collector flushed at engine shutdown."""

    def __init__(self, path: str | Path | None = None, *, enabled: bool = True) -> None:
        self.path = Path(path) if path is not None else None
        self.enabled = bool(enabled and self.path is not None)
        self.records: list[TraceRecord] = []

    def record(self, ev: TraceRecord) -> None:
        if self.enabled:
            self.records.append(ev)

    def flush(self) -> None:
        if self.path is None or not self.enabled:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as f:
            for rec in self.records:
                f.write(rec.to_json() + "\n")
