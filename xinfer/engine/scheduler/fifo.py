"""Legacy FIFO scheduling policy matching baseline Engine semantics for ``--scheduler fifo``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .base import ActiveDispatch, DispatchCommand, RequestMeta


class FifoScheduler:
    """Zero-wait, reversed-topological FIFO scheduler."""

    def __init__(self, *, default_budget_ms: float = 150.0) -> None:
        self.default_budget_ms = float(default_budget_ms)

    def classify_budget(self, budget_ms: float) -> str:
        return "urgent" if budget_ms <= 120.0 else ("slack" if budget_ms >= 220.0 else "normal")

    def record_arrival(self, meta: RequestMeta, now_s: float) -> None:
        return None

    def record_disconnect(self, robot: str | None) -> None:
        return None

    def record_completion(self, meta: RequestMeta, now_s: float) -> None:
        return None

    def record_stage_observation(self, stage: str, batch_size: int, duration_ms: float) -> None:
        return None

    def select_admission_index(self, waiting: list[Any], *, now_s: float) -> int:
        return 0

    def allow_same_stream_chaining(
        self, *, active_count: int, waiting_count: int, active_dispatches: Mapping[str, ActiveDispatch]
    ) -> bool:
        return True

    def decide_dispatch(
        self, *, now_s: float, ready_by_stage: dict[str, list[Any]], waiting_dep_by_stage: dict[str, list[Any]],
        active_dispatches: Mapping[str, ActiveDispatch], free_lanes: Mapping[str, int | None],
        compatible_batch_fn: Any, max_batch_by_stage: Mapping[str, int], requests_by_id: Mapping[int, RequestMeta],
        waiting_count: int = 0, allowed_batch_sizes: Mapping[str, Sequence[int]] | None = None,
        device_inflight: int = 0, lane_capacity_by_stage: Mapping[str, int] | None = None,
        ledger: Any = None, stage_graph: Any = None,
    ) -> DispatchCommand | None:
        order = (
            tuple(s.name if hasattr(s, "name") else str(s) for s in stage_graph.order)
            if stage_graph is not None else tuple(ready_by_stage)
        )
        for stage in reversed(order):
            q, lane = ready_by_stage.get(stage), free_lanes.get(stage)
            if not q or lane is None:
                continue
            head, limit = q[0], int(max_batch_by_stage.get(stage, 1))
            allowed = allowed_batch_sizes.get(stage, (1,)) if allowed_batch_sizes else range(1, limit + 1)
            valid = sorted({1} | {int(b) for b in allowed if 1 <= int(b) <= limit})
            batch = [head]
            for cand in q[1:]:
                if len(batch) >= valid[-1]:
                    break
                if compatible_batch_fn(stage, head, cand):
                    batch.append(cand)
            keep_b = max(b for b in valid if b <= len(batch))
            return DispatchCommand(stage=stage, requests=tuple(batch[:keep_b]), lane_index=int(lane), reason="fifo")
        return None

    def next_wakeup_hint_s(self, now_s: float) -> float | None:
        return None
