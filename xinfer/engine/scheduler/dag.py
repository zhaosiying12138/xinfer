"""Weighted Task-Interference DAG G = (V, E, C, I, R) for stage-agnostic RTOS scheduling."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from .config import HardwareProfile, InterferenceEntry


class TaskDAG:
    """Stage-agnostic weighted DAG combining model topology with calibrated GPU costs."""

    def __init__(
        self, stage_graph: Any = None, hardware: HardwareProfile | None = None, *, ewma_alpha: float = 0.25
    ) -> None:
        self.hardware = hardware or HardwareProfile()
        self.ewma_alpha = float(ewma_alpha)
        self._online_ewma_ms: dict[tuple[str, int], float] = {}
        self._cache: dict[Any, Any] = {}
        self._vertices: tuple[str, ...] = ()
        self._rank: dict[str, int] = {}
        self._in_edges: dict[str, tuple[str, ...]] = {}
        self._out_edges: dict[str, tuple[str, ...]] = {}
        self._ancestors: dict[str, frozenset[str]] = {}
        self._sources: tuple[str, ...] = ()
        self._sinks: tuple[str, ...] = ()
        self._upstream: tuple[str, ...] = ()
        if stage_graph is not None:
            self.bind_stage_graph(stage_graph)
        elif self.hardware.stages:
            order = tuple(self.hardware.stages)
            self._set_topology(
                order,
                {v: ((order[i - 1],) if i > 0 else ()) for i, v in enumerate(order)},
                {v: ((order[i + 1],) if i + 1 < len(order) else ()) for i, v in enumerate(order)},
            )

    def _memo(self, key: Any, fn: Callable[[], Any]) -> Any:
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    @property
    def vertices(self) -> tuple[str, ...]:
        return self._vertices

    @property
    def sources(self) -> tuple[str, ...]:
        return self._sources

    @property
    def sinks(self) -> tuple[str, ...]:
        return self._sinks

    @property
    def upstream_vertices(self) -> tuple[str, ...]:
        return self._upstream

    def bind_stage_graph(self, stage_graph: Any) -> None:
        stages = tuple(stage_graph.order if hasattr(stage_graph, "order") else stage_graph)
        if not stages:
            return
        verts = tuple(s.name if hasattr(s, "name") else str(s) for s in stages)
        in_map: dict[str, tuple[str, ...]] = {}
        out_lists: dict[str, list[str]] = {v: [] for v in verts}
        for s in stages:
            name = s.name if hasattr(s, "name") else str(s)
            deps = tuple(getattr(s, "depends_on", ()))
            in_map[name] = deps
            for d in deps:
                if d in out_lists:
                    out_lists[d].append(name)
        self._set_topology(verts, in_map, {v: tuple(out_lists[v]) for v in verts})

    def _set_topology(
        self, verts: tuple[str, ...], in_map: dict[str, tuple[str, ...]], out_map: dict[str, tuple[str, ...]]
    ) -> None:
        self._vertices, self._in_edges, self._out_edges = verts, in_map, out_map
        self._rank = {v: i for i, v in enumerate(verts)}
        anc: dict[str, frozenset[str]] = {}
        for v in verts:
            acc = set(in_map.get(v, ()))
            for p in in_map.get(v, ()):
                acc.update(anc.get(p, ()))
            anc[v] = frozenset(acc)
        self._ancestors = anc
        self._sources = tuple(v for v in verts if not in_map.get(v))
        self._sinks = tuple(v for v in verts if not out_map.get(v))
        sink_set = set(self._sinks)
        self._upstream = tuple(v for v in verts if v not in sink_set)
        self._cache.clear()

    def rank(self, v: str) -> int:
        return self._rank.get(v, 0)

    def in_edges(self, v: str) -> tuple[str, ...]:
        return self._in_edges.get(v, ())

    def out_edges(self, v: str) -> tuple[str, ...]:
        return self._out_edges.get(v, ())

    def is_source(self, v: str) -> bool:
        return v in self._sources

    def is_sink(self, v: str) -> bool:
        return v in self._sinks

    def ancestors(self, v: str) -> frozenset[str]:
        return self._ancestors.get(v, frozenset())

    def priority_tier(self, v: str) -> str:
        """Logical priority tier (``"high"`` | ``"normal"``), independent of hardware stream priority support."""
        spec = self.hardware.stages.get(v)
        if spec is not None:
            return "high" if (spec.priority_tier == "high" or spec.stream_priority < 0) else "normal"
        return "high" if self.is_sink(v) else "normal"

    def is_high_priority(self, v: str) -> bool:
        """Whether stage ``v`` is logically high-priority (e.g. sink stage protected by Shared-Slack RTA)."""
        return self.priority_tier(v) == "high"

    def stream_priority(self, v: str) -> int:
        spec = self.hardware.stages.get(v)
        return int(spec.stream_priority) if spec is not None else (-1 if self.is_sink(v) else 0)

    def calibrated_batch_sizes(self, v: str) -> tuple[int, ...]:
        return self._memo(
            ("bsizes", v),
            lambda: tuple(sorted(spec.timings)) if ((spec := self.hardware.stages.get(v)) and spec.timings) else (1,),
        )

    def observe(self, v: str, batch_size: int, duration_ms: float) -> None:
        if not (0.0 < duration_ms <= 5000.0):
            return
        b = max(1, int(batch_size))
        spec = self.hardware.stages.get(v)
        cal = spec.timings.get(b) if spec is not None else None
        if cal is not None and duration_ms > max(cal.p99_ms * 1.5, cal.p99_ms + 8.0):
            return
        prev = self._online_ewma_ms.get((v, b))
        a = self.ewma_alpha
        self._online_ewma_ms[(v, b)] = float(duration_ms) if prev is None else (1.0 - a) * prev + a * float(duration_ms)
        self._cache.clear()

    def duration_ms(self, v: str, batch_size: int = 1, *, quantile: str = "p99") -> float:
        b = max(1, int(batch_size))
        timings = spec.timings if (spec := self.hardware.stages.get(v)) is not None else {}
        if (stats := timings.get(b)) is not None:
            val = stats.p99_ms if quantile == "p99" else stats.p50_ms
            obs = self._online_ewma_ms.get((v, b))
            return 0.7 * val + 0.3 * obs if (obs is not None and quantile == "p50") else val
        if b > 1 and timings:
            below, above = [k for k in timings if k < b], [k for k in timings if k > b]
            if below and above:
                lo, hi = max(below), min(above)
                v_lo = timings[lo].p99_ms if quantile == "p99" else timings[lo].p50_ms
                v_hi = timings[hi].p99_ms if quantile == "p99" else timings[hi].p50_ms
                return v_lo + ((b - lo) / (hi - lo)) * (v_hi - v_lo)
            if 1 in timings:
                base = timings[1].p99_ms if quantile == "p99" else timings[1].p50_ms
                return base * (0.4 + 0.6 * b)
        obs = self._online_ewma_ms.get((v, b)) or self._online_ewma_ms.get((v, 1))
        if obs is not None:
            return obs * (1.15 if quantile == "p99" else 1.0) * (1.0 if b == 1 else 0.75 * b)
        return 10.0 * (1.0 if b == 1 else 0.75 * b)

    def interference_entry(self, fg: str, bg: str) -> InterferenceEntry | None:
        return self.hardware.interference_matrix.get((fg, bg))

    def concurrent_duration_ms(
        self, v: str, batch_size: int = 1, partners: Sequence[str] = (), *, quantile: str = "p50"
    ) -> float:
        base_ms = self.duration_ms(v, batch_size, quantile=quantile)
        active = [p for p in partners if p]
        if not active:
            return base_ms
        if max(1, int(batch_size)) == 1:
            exact = [
                (e.p99_ms if quantile == "p99" else e.p50_ms)
                for p in active if (e := self.interference_entry(v, p)) is not None
            ]
            if exact:
                return max(exact)
        alpha = max(
            (e.alpha if (e := self.interference_entry(v, p)) is not None else 1.25 for p in active), default=1.0
        )
        return base_ms * max(1.0, alpha)

    def tail_critical_path_ms(self, v: str, *, quantile: str = "p99") -> float:
        def _calc() -> float:
            memo: dict[str, float] = {}
            def _dp(node: str) -> float:
                if node not in memo:
                    ch = self._out_edges.get(node, ())
                    memo[node] = max((self.duration_ms(w, 1, quantile=quantile) + _dp(w) for w in ch), default=0.0)
                return memo[node]
            return _dp(v)
        return self._memo(("tail", v, quantile), _calc)

    def sub_deadline_s(self, req_deadline_s: float, v: str) -> float:
        return float(req_deadline_s) - self.tail_critical_path_ms(v, quantile="p99") / 1000.0

    def remaining_work_ms(self, completed_vertices: Iterable[str], *, quantile: str = "p99") -> float:
        done = frozenset(completed_vertices)
        return self._memo(
            ("rem_work", done, quantile),
            lambda: sum(self.duration_ms(w, 1, quantile=quantile) for w in self._vertices if w not in done),
        )

    def total_nominal_ms(self, *, quantile: str = "p50") -> float:
        return self._memo(
            ("nom", quantile), lambda: sum(self.duration_ms(w, 1, quantile=quantile) for w in self._vertices)
        )

    def batch_net_saving_ms(self, v: str, batch_size: int) -> float:
        b = int(batch_size)
        return 0.0 if b <= 1 else b * self.duration_ms(v, 1, quantile="p50") - self.duration_ms(v, b, quantile="p50")

    def can_batch(self, v: str, *, max_allowed: int | None = None, min_saving_ms: float = 0.35) -> bool:
        return self._memo(
            ("can_batch", v, max_allowed, min_saving_ms),
            lambda: any(
                b > 1 and (max_allowed is None or b <= max_allowed) and self.batch_net_saving_ms(v, b) > min_saving_ms
                for b in self.calibrated_batch_sizes(v)
            ),
        )

    def self_concurrency_cap(
        self, v: str, lane_cap: int = 2, *, alpha_cap: float = 1.90, dominance_margin: float = 0.05,
        min_saving_ms: float = 0.35, overrides: Mapping[str, int] | None = None,
    ) -> int:
        if overrides and v in overrides:
            return max(1, int(overrides[v]))
        def _calc() -> int:
            if self.can_batch(v, min_saving_ms=min_saving_ms):
                sizes = [b for b in self.calibrated_batch_sizes(v) if b > 1]
                ent = self.interference_entry(v, v) if sizes else None
                if ent is not None and (
                    ent.alpha >= alpha_cap
                    or self.duration_ms(v, sizes[0], quantile="p50") < (1.0 - dominance_margin) * ent.p50_ms
                ):
                    return 1
            return max(1, int(lane_cap))
        return self._memo(("self_cap", v, int(lane_cap), alpha_cap, dominance_margin, min_saving_ms), _calc)

    def is_superadditive_pair(self, v: str, u: str, *, margin: float = 0.02) -> bool:
        vu, uv = self.interference_entry(v, u), self.interference_entry(u, v)
        if vu is None or uv is None:
            return False
        serial = self.duration_ms(v, 1, quantile="p50") + self.duration_ms(u, 1, quantile="p50")
        return max(vu.p50_ms, uv.p50_ms) > (1.0 + margin) * serial

    def has_sink_superadditive_conflict(self, *, margin: float = 0.02) -> bool:
        return self._memo(
            ("superadd_sink", margin),
            lambda: any(self.is_superadditive_pair(vs, u, margin=margin) for vs in self._sinks for u in self._upstream),
        )

    def allow_multi_upstream(self, *, alpha_cap: float = 1.90) -> bool:
        def _calc() -> bool:
            if any((e := self.interference_entry(u, u)) is not None and e.alpha >= alpha_cap for u in self._upstream):
                return False
            return not any(
                self.is_superadditive_pair(u1, u2, margin=0.03)
                for i, u1 in enumerate(self._upstream) for u2 in self._upstream[i + 1 :]
            )
        return self._memo(("multi_up", alpha_cap), _calc)

    def can_expand_upstream_at_saturation(self) -> bool:
        return bool(self._upstream) and all(
            (e := self.interference_entry(u, u)) is not None and e.alpha < 2.00 for u in self._upstream
        )

    def allow_multi_sink(self, v_s: str, lane_cap: int = 2, *, alpha_cap: float = 1.35) -> bool:
        ent = self.interference_entry(v_s, v_s)
        return int(lane_cap) >= 2 and ent is not None and ent.alpha < alpha_cap

    def edge_pairing_window_ms(self, u: str, v: str) -> float:
        ent = self.interference_entry(v, u)
        if ent is None:
            return 0.0
        sizes = [b for b in self.calibrated_batch_sizes(v) if b > 1]
        c_v_b2 = self.duration_ms(v, sizes[0] if sizes else 2, quantile="p50")
        return min(0.45 * self.duration_ms(u, 1, quantile="p50"), max(0.0, ent.p50_ms - c_v_b2 - 1.0))

    def base_coalesce_window_ms(
        self, v: str, *, scale: float = 0.85, low_ms: float = 1.5, high_ms: float = 3.5,
        overrides: Mapping[str, float] | None = None,
    ) -> float:
        if overrides and v in overrides:
            return max(0.0, float(overrides[v]))
        return min(high_ms, max(low_ms, scale * self.duration_ms(v, 1, quantile="p50")))

    def unbatched_pair_capacity_rps(self) -> float:
        def _calc() -> float:
            c_eff = sum(
                0.5 * e.p50_ms if (e := self.interference_entry(u, u)) is not None
                else self.duration_ms(u, 1, quantile="p50")
                for u in self._upstream
            )
            for vs in self._sinks:
                s1 = self.duration_ms(vs, 1, quantile="p50")
                spec = self.hardware.stages.get(vs)
                s2 = 0.5 * self.duration_ms(vs, 2, quantile="p50") if (spec is not None and 2 in spec.timings) else s1
                ss = self.interference_entry(vs, vs)
                rho = min(1.0, max(0.25, ss.p50_ms / (2.0 * s1))) if (ss is not None and s1 > 0.0) else 0.60
                c_eff += rho * s2
            return 1000.0 / max(1.0, c_eff)
        return self._memo("unbatched_rps", _calc)
