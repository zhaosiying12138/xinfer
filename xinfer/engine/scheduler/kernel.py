"""Policy-agnostic RTOS Dispatch Kernel: IngressHeap, VertexRunQueue, ActiveLedger, WakeupMultiplexer."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
import heapq
import threading
from typing import Any

from .base import ActiveDispatch, RequestMeta
from .dag import TaskDAG


def _events_ready(ev: Any) -> bool:
    if ev is None:
        return True
    if isinstance(ev, (tuple, list)):
        return all(e is None or bool(e.query()) for e in ev)
    return bool(ev.query())


class IngressHeap:
    """Thread-safe EDF min-heap for Stage-0 GPU image decoding with opportunistic batch pop."""

    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._heap: list[tuple[float, int, Any]] = []
        self._stopped = False

    def push(self, priority_key: float, req_id: int, request: Any) -> None:
        with self._cv:
            heapq.heappush(self._heap, (float(priority_key), int(req_id), request))
            self._cv.notify()

    def pop_batch(self, max_batch: int) -> list[Any] | None:
        limit = max(1, int(max_batch))
        with self._cv:
            while not self._heap and not self._stopped:
                self._cv.wait()
            if not self._heap and self._stopped:
                return None
            batch = []
            while self._heap and len(batch) < limit:
                batch.append(heapq.heappop(self._heap)[2])
            return batch

    def close(self) -> None:
        with self._cv:
            self._stopped = True
            self._cv.notify_all()


class VertexRunQueue:
    """Per-vertex dependency-wait and ready queues driven by non-blocking GPU completion events."""

    def __init__(self, vertices: Iterable[str]) -> None:
        verts = tuple(vertices)
        self.dep_waiting: dict[str, deque[Any]] = {v: deque() for v in verts}
        self.ready: dict[str, list[Any]] = {v: [] for v in verts}

    @staticmethod
    def are_predecessors_complete(req: Any, deps: tuple[str, ...]) -> bool:
        if not deps:
            return True
        evs = getattr(req, "events", None)
        return True if not evs else all((evs.get(d) is None or bool(evs[d].query())) for d in deps)

    @staticmethod
    def are_predecessors_dispatched(req: Any, deps: tuple[str, ...]) -> bool:
        return True if not deps else all(d in getattr(req, "dispatched", ()) for d in deps)

    def enqueue_sources(self, req: Any, dag: TaskDAG) -> None:
        for v in dag.sources:
            self.dep_waiting[v].append(req)

    def enqueue_dependents(self, batch: Iterable[Any], vertex: str, dag: TaskDAG) -> None:
        children = dag.out_edges(vertex)
        if not children:
            return
        for req in batch:
            dispatched = getattr(req, "dispatched", ())
            for w in children:
                if all(d in dispatched for d in dag.in_edges(w)):
                    self.dep_waiting[w].append(req)

    def promote_ready(
        self, now_s: float, dag: TaskDAG, active_metas: Mapping[int, RequestMeta],
        *, chain_on_dispatch: bool, allow_chain_init: bool, on_cancel_fn: Callable[[Any], None] | None = None,
    ) -> bool:
        progressed = False
        for v in dag.vertices:
            wqueue = self.dep_waiting[v]
            if not wqueue:
                continue
            deps, kept = dag.in_edges(v), deque()
            while wqueue:
                req = wqueue.popleft()
                fut = getattr(req, "future", None)
                if fut is not None and fut.cancelled():
                    if on_cancel_fn is not None:
                        on_cancel_fn(req)
                    progressed = True
                    continue
                if chain_on_dispatch:
                    ok = self.are_predecessors_dispatched(req, deps) if deps else True
                elif not deps:
                    ev = getattr(req, "inputs_ready", None)
                    ok = True if allow_chain_init else _events_ready(ev)
                else:
                    ok = self.are_predecessors_complete(req, deps)
                if ok:
                    self.ready[v].append(req)
                    if (meta := active_metas.get(req.id)) is not None and v not in meta.first_seen_waiting_at:
                        meta.first_seen_waiting_at[v] = now_s
                    progressed = True
                else:
                    kept.append(req)
            self.dep_waiting[v] = kept
        return progressed

    def remove_ready(self, vertex: str, requests: Iterable[Any]) -> None:
        q = self.ready[vertex]
        for req in requests:
            try:
                q.remove(req)
            except ValueError:
                pass

    def prepend_ready(self, vertex: str, requests: list[Any]) -> None:
        if requests:
            self.ready[vertex] = requests + self.ready[vertex]

    def has_pending(self) -> bool:
        return any(self.ready.values()) or any(self.dep_waiting.values())


@dataclass
class ActiveLedgerEntry:
    dispatch: ActiveDispatch
    lane: Any = None
    batch: list[Any] | None = None
    began_ev: Any = None
    ended_ev: Any = None
    captures_before: int = 0
    was_concurrent: bool = False
    progress: float = 0.0
    last_updated_s: float = 0.0


class ActiveLedger:
    """Tracks in-flight GPU dispatches and remaining time under continuous-progress interference."""

    def __init__(self) -> None:
        self.entries: dict[str, ActiveLedgerEntry] = {}
        self._dirty = False

    def __bool__(self) -> bool:
        return bool(self.entries)

    def active_dispatches(self) -> dict[str, ActiveDispatch]:
        return {k: e.dispatch for k, e in self.entries.items()}

    def _partners_for(self, key: str) -> tuple[str, ...]:
        return tuple(e.dispatch.stage for k, e in self.entries.items() if k != key)

    def advance_clock(self, now_s: float, dag: TaskDAG) -> None:
        if not self.entries:
            return
        for key, e in self.entries.items():
            eff_ms = max(0.05, dag.concurrent_duration_ms(
                e.dispatch.stage, e.dispatch.batch_size, self._partners_for(key), quantile="p50"
            ))
            dt_ms = max(0.0, (now_s - e.last_updated_s) * 1000.0)
            if dt_ms > 0.0:
                e.progress = min(1.0, e.progress + dt_ms / eff_ms)
                e.last_updated_s = now_s
            if dt_ms > 0.0 or self._dirty:
                rem_s = max(0.0, (1.0 - e.progress) * eff_ms) / 1000.0
                e.dispatch = replace(e.dispatch, expected_end_s=max(now_s, e.dispatch.start_s) + rem_s)
        self._dirty = False

    def register_dispatch(
        self, *, now_s: float, dag: TaskDAG, dispatch: ActiveDispatch, lane: Any = None,
        batch: list[Any] | None = None, began_ev: Any = None, ended_ev: Any = None, captures_before: int = 0,
    ) -> ActiveLedgerEntry:
        self.advance_clock(now_s, dag)
        was_conc = bool(self.entries)
        if was_conc:
            for e in self.entries.values():
                e.was_concurrent = True
        entry = ActiveLedgerEntry(
            dispatch, lane, batch, began_ev, ended_ev, captures_before, was_conc, 0.0, max(now_s, dispatch.start_s)
        )
        self.entries[dispatch.stream_id] = entry
        self._dirty = True
        self.advance_clock(now_s, dag)
        return entry

    def pop_completed(self, now_s: float, dag: TaskDAG) -> list[ActiveLedgerEntry]:
        done = [k for k, e in self.entries.items() if e.lane is None or e.lane.event is None or e.lane.event.query()]
        self.advance_clock(now_s, dag)
        if not done:
            return []
        finished = [self.entries.pop(k) for k in done]
        self._dirty = True
        self.advance_clock(now_s, dag)
        return finished

    def check_shared_slack_admission(
        self, cand_stage: str, now_s: float, dag: TaskDAG, *, cand_deadline_s: float = float("inf"),
        cand_priority_class: str = "normal", saturated: bool = False,
        drain_band_ms: float = 20.0, safety_eps_ms: float = 0.5,
    ) -> bool:
        """Shared-Slack RTA gate protecting high-priority streams without starving saturation pipelines."""
        if not self.entries:
            return True
        self.advance_clock(now_s, dag)
        drain_s = drain_band_ms / 1000.0
        for key, e in self.entries.items():
            h_stage = e.dispatch.stage
            if not dag.is_high_priority(h_stage) or h_stage == cand_stage:
                continue
            if cand_deadline_s + drain_s < e.dispatch.min_deadline_s:
                continue
            if saturated and cand_priority_class == e.dispatch.priority_class:
                continue
            mixed_protect = e.dispatch.priority_class == "urgent" and cand_priority_class != "urgent"
            if not mixed_protect and (saturated or e.dispatch.min_deadline_s + drain_s >= cand_deadline_s):
                continue
            partners = self._partners_for(key)
            eff_b = dag.concurrent_duration_ms(h_stage, e.dispatch.batch_size, partners, quantile="p50")
            eff_a = dag.concurrent_duration_ms(h_stage, e.dispatch.batch_size, partners + (cand_stage,), quantile="p50")
            rem_b = max(0.0, (1.0 - e.progress) * eff_b)
            induced_ms = max(0.0, (1.0 - e.progress) * eff_a - rem_b)
            if induced_ms <= 0.15:
                continue
            slack_ms = (dag.sub_deadline_s(e.dispatch.min_deadline_s, h_stage) - now_s) * 1000.0 - rem_b
            if slack_ms > safety_eps_ms and induced_ms > (slack_ms - safety_eps_ms):
                return False
        return True


class WakeupMultiplexer:
    """Computes microsecond engine sleep intervals from active GPU work and policy hold timers."""

    def compute_timeout_s(
        self, now_s: float, default_poll_s: float, ledger: ActiveLedger, policy_wake_s: float | None,
        *, has_admitted: bool = False, has_pending: bool = False,
    ) -> float:
        timeout = float(default_poll_s)
        if policy_wake_s is not None:
            timeout = min(timeout, max(0.00005, policy_wake_s - now_s))
        if ledger.entries and (has_pending or policy_wake_s is None):
            timeout = min(timeout, 0.00005)
        elif ledger.entries:
            end_s = min(e.dispatch.expected_end_s for e in ledger.entries.values())
            timeout = min(timeout, max(0.00005, end_s - now_s))
        elif policy_wake_s is None and has_admitted:
            timeout = min(timeout, 0.00005)
        return timeout


class DispatchKernel:
    """Policy-agnostic RTOS runtime owning queues, ledger, ingress heap, and wakeups."""

    def __init__(self, dag: TaskDAG) -> None:
        self.dag = dag
        self.ingress = IngressHeap()
        self.runq = VertexRunQueue(dag.vertices)
        self.ledger = ActiveLedger()
        self.wakeup = WakeupMultiplexer()
        self.active_metas: dict[int, RequestMeta] = {}
        self.pending_completions: deque[tuple[int, float, float]] = deque()
        self.last_stream_events: dict[str, Any] = {}

    def is_drained(self) -> bool:
        return not self.runq.has_pending() and not self.ledger
