"""Unified hardware- and stage-agnostic graph-theoretic RTOS scheduling policy over TaskDAG.

Cross-platform (CUDA & Ascend): schedules stage vertices over ``G = (V, E, C, I, R)`` using
calibrated quantiles, pairwise interference multipliers, and logical priority tiers. On platforms
with hardware stream priorities (CUDA), ``hw_stream_priorities=True`` restricts preemptive sink
batches to predecessor-complete requests; on platforms without hardware stream priorities
(Ascend NPU), ``hw_stream_priorities=False`` coalesces ready sink requests while relying on
Shared-Slack RTA software admission gating.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .base import ActiveDispatch, DispatchCommand, RequestMeta
from .config import PolicyConfig
from .dag import TaskDAG
from .forecaster import PhaseArrivalForecaster
from .kernel import ActiveLedger, VertexRunQueue


class DAGSlackScheduler:
    """Unified RTOS scheduler over ``G = (V, E, C, I, R)`` with zero hardcoded stage names."""

    def __init__(
        self, dag: TaskDAG, config: PolicyConfig | None = None, *, forecaster: PhaseArrivalForecaster | None = None,
        hw_stream_priorities: bool = True,
    ) -> None:
        self.dag = dag
        self.config = config or PolicyConfig()
        self.forecaster = forecaster or PhaseArrivalForecaster()
        self.hw_stream_priorities = bool(hw_stream_priorities)
        self._defer_started_at: dict[int, float] = {}
        self._vertex_hold_started: dict[tuple[str, int], float] = {}
        self._last_wakeup_hint_s: float | None = None

    def classify_budget(self, budget_ms: float) -> str:
        if budget_ms <= self.config.urgent_budget_ms:
            return "urgent"
        return "slack" if budget_ms >= self.config.slack_budget_ms else "normal"

    def record_arrival(self, meta: RequestMeta, now_s: float) -> None:
        self.forecaster.observe(meta.robot, meta.arrival_s, meta.budget_ms)
        if self.config.enable_auto_period_deadline and not meta.explicit_budget:
            if (locked_ms := self.forecaster.locked_period_ms(meta.robot)) is not None:
                eff_ms = min(self.config.default_budget_ms, max(15.0, locked_ms - self.config.wire_headroom_ms))
                if eff_ms < meta.budget_ms - 1e-6:
                    meta.budget_ms = eff_ms
                    meta.deadline_s = meta.arrival_s + eff_ms / 1000.0
                    meta.priority_class = self.classify_budget(eff_ms)
                    self.forecaster.update_budget(meta.robot, eff_ms)

    def record_disconnect(self, robot: str | None) -> None:
        self.forecaster.remove_robot(robot)

    def record_completion(self, meta: RequestMeta, now_s: float) -> None:
        self._defer_started_at.pop(meta.request_id, None)
        for v in self.dag.vertices:
            self._vertex_hold_started.pop((v, meta.request_id), None)

    def record_stage_observation(self, stage: str, batch_size: int, duration_ms: float) -> None:
        self.dag.observe(stage, batch_size, duration_ms)

    def allow_same_stream_chaining(
        self, *, active_count: int, waiting_count: int, active_dispatches: Mapping[str, ActiveDispatch]
    ) -> bool:
        return active_count <= 1 and waiting_count == 0 and not active_dispatches

    def select_admission_index(self, waiting: list[Any], *, now_s: float) -> int:
        if not self.config.enable_edf or len(waiting) <= 1:
            return 0
        return min(
            range(len(waiting)),
            key=lambda i: (float(waiting[i].deadline_s), float(waiting[i].submitted_at), waiting[i].id),
        )

    def _set_wakeup_hint(self, wake_s: float | None) -> None:
        if wake_s is not None and (self._last_wakeup_hint_s is None or wake_s < self._last_wakeup_hint_s):
            self._last_wakeup_hint_s = wake_s

    def next_wakeup_hint_s(self, now_s: float) -> float | None:
        hint = self._last_wakeup_hint_s
        return hint if (hint is not None and hint > now_s) else None

    @staticmethod
    def _valid_sizes_for(
        vertex: str, max_batch: int, allowed_batch_sizes: Mapping[str, Sequence[int]] | None
    ) -> tuple[int, ...]:
        limit = max(1, int(max_batch))
        if allowed_batch_sizes and vertex in allowed_batch_sizes:
            return tuple(sorted({1} | {int(b) for b in allowed_batch_sizes[vertex] if 1 <= int(b) <= limit}))
        return tuple(range(1, limit + 1))

    def _select_feasible_batch(
        self, vertex: str, head_req: Any, head_meta: RequestMeta, ready_pool: list[Any],
        requests_by_id: Mapping[int, RequestMeta], compatible_batch_fn: Any, valid_sizes: tuple[int, ...], now_s: float,
    ) -> list[Any]:
        cfg, dag = self.config, self.dag
        if (
            not cfg.enable_batching
            or valid_sizes[-1] <= 1
            or dag.batch_net_saving_ms(vertex, valid_sizes[1]) <= cfg.min_batch_saving_ms
        ):
            return [head_req]
        c1_ms = dag.duration_ms(vertex, 1, quantile="p50")
        partners = sorted(
            (
                (rm.deadline_s, r.id, r) for r in ready_pool
                if r.id != head_req.id and (rm := requests_by_id.get(r.id)) is not None
                and compatible_batch_fn(vertex, head_req, r)
            ),
            key=lambda x: (x[0], x[1]),
        )
        best_b, best_saving = 1, 0.0
        for cand_b in valid_sizes[1:]:
            if cand_b > 1 + len(partners):
                break
            saving = dag.batch_net_saving_ms(vertex, cand_b)
            if saving <= max(cfg.min_batch_saving_ms, best_saving):
                continue
            if dag.duration_ms(vertex, cand_b, quantile="p50") - c1_ms > cfg.drain_band_ms:
                break
            best_b, best_saving = cand_b, saving
        batch = [head_req] + [r for _, _, r in partners[: best_b - 1]]
        if head_meta.priority_class != "urgent" or len(batch) <= 1:
            return batch
        b1_p99 = dag.duration_ms(vertex, 1, quantile="p99")
        rem_after = dag.remaining_work_ms(set(head_meta.completed_stages) | {vertex}, quantile="p99")
        head_rem = (head_meta.deadline_s - now_s) * 1000.0
        if head_rem < b1_p99 + rem_after + 1.0:
            return batch
        pm = requests_by_id.get(batch[1].id)
        if pm is not None and pm.priority_class == "urgent":
            cur_p99 = dag.duration_ms(vertex, len(batch), quantile="p99")
            if (pm.deadline_s - now_s) * 1000.0 < b1_p99 + cur_p99 + rem_after:
                return batch
        while len(batch) > 1 and head_rem < dag.duration_ms(vertex, len(batch), quantile="p99") + rem_after + 1.0:
            del batch[max(b for b in valid_sizes if b < len(batch)) :]
        return batch

    def _blocking_guard_defer(
        self, now_s: float, cand_vertex: str, cand_meta: RequestMeta, cand_dur_ms: float,
        waiting_dep_by_stage: Mapping[str, Sequence[Any]], requests_by_id: Mapping[int, RequestMeta],
        active_dispatches: Mapping[str, ActiveDispatch],
    ) -> tuple[bool, float | None]:
        cfg, dag = self.config, self.dag
        if not cfg.enable_blocking_guard:
            return False, None
        is_slack = cand_meta.priority_class == "slack" or self.classify_budget(cand_meta.budget_ms) == "slack"
        cand_cls = "slack" if is_slack else cand_meta.priority_class
        if cand_cls == "urgent":
            return False, None
        first_def = self._defer_started_at.get(cand_meta.request_id)
        if first_def is not None and (now_s - first_def) * 1000.0 > cfg.max_defer_ms:
            return False, None
        rem_after = dag.remaining_work_ms(set(cand_meta.completed_stages) | {cand_vertex}, quantile="p99")
        cand_slack = (cand_meta.deadline_s - now_s) * 1000.0 - (cand_dur_ms + rem_after)
        drain_s = cfg.drain_band_ms / 1000.0
        finish_s = max([now_s, *(d.expected_end_s for d in active_dispatches.values())]) + cand_dur_ms / 1000.0

        def _yields(dl_s: float, earliest_s: float, rem_ms: float, budget_ms: float) -> bool:
            if dl_s >= cand_meta.deadline_s - drain_s:
                return False
            if cand_cls != "slack" and self.classify_budget(budget_ms) != "urgent":
                return False
            if (dl_s - finish_s) * 1000.0 - rem_ms >= cfg.safety_margin_ms:
                return False
            wait_ms = max(0.0, (earliest_s - now_s) * 1000.0)
            return wait_ms <= cfg.max_defer_ms and (cand_slack - wait_ms) >= cfg.safety_margin_ms

        for v, wlist in waiting_dep_by_stage.items():
            v_rank = dag.rank(v)
            for wreq in wlist:
                wm = requests_by_id.get(wreq.id)
                if wm is None or wm.deadline_s >= cand_meta.deadline_s - drain_s:
                    continue
                earliest_s = max(
                    (d.expected_end_s for d in active_dispatches.values() if wreq.id in d.request_ids), default=now_s
                )
                if earliest_s <= now_s:
                    earliest_s = max(
                        (d.expected_end_s for d in active_dispatches.values() if dag.rank(d.stage) < v_rank),
                        default=now_s,
                    )
                rem_w = dag.remaining_work_ms(wm.completed_stages, quantile="p99")
                if earliest_s > now_s and _yields(wm.deadline_s, earliest_s, rem_w, wm.budget_ms):
                    self._defer_started_at.setdefault(cand_meta.request_id, now_s)
                    return True, earliest_s

        if len(requests_by_id) > cfg.lookahead_backlog_limit:
            return False, None
        active_robots = {m.robot for m in requests_by_id.values() if m.robot}
        full_work = dag.remaining_work_ms((), quantile="p99")
        forecasts = self.forecaster.forecast(
            now_s, horizon_s=cfg.forecast_horizon_ms / 1000.0, active_robots=active_robots
        )
        for fc in forecasts:
            if _yields(fc.predicted_deadline_s, fc.predicted_arrival_s, full_work, fc.predicted_budget_ms):
                self._defer_started_at.setdefault(cand_meta.request_id, now_s)
                return True, fc.predicted_arrival_s
        return False, None

    def _should_hold_partial_wave(
        self, vertex: str, batch: list[Any], head_req: Any, head_meta: RequestMeta, valid_sizes: tuple[int, ...],
        now_s: float, total_inflight: int, device_inflight: int, has_supply: bool,
        next_producer_end_s: float | None, active_dispatches: Mapping[str, ActiveDispatch],
    ) -> tuple[bool, float | None]:
        cfg, dag = self.config, self.dag
        if not (cfg.enable_batching and cfg.enable_wave_coalescing) or not has_supply:
            return False, None
        min_inf = max(2, int(cfg.coalesce_min_inflight))
        if valid_sizes[-1] < 2 or len(batch) >= valid_sizes[-1] or (total_inflight + device_inflight) < min_inf:
            return False, None
        next_valid = [b for b in valid_sizes if b > len(batch)]
        if not next_valid:
            return False, None
        target_b = next_valid[0]
        save_cur, save_nxt = dag.batch_net_saving_ms(vertex, len(batch)), dag.batch_net_saving_ms(vertex, target_b)
        marg = (save_nxt / target_b) - (save_cur / len(batch))
        if save_nxt <= max(cfg.min_batch_saving_ms, save_cur) or marg < cfg.min_coalesce_margin_ms:
            return False, None
        rem_after = dag.remaining_work_ms(set(head_meta.completed_stages) | {vertex}, quantile="p99")
        dur_next = dag.duration_ms(vertex, target_b, quantile="p99")
        slack_ms = (head_meta.deadline_s - now_s) * 1000.0 - (dur_next + rem_after)
        if slack_ms <= max(cfg.critical_flush_slack_ms, cfg.safety_margin_ms):
            return False, None
        base_cap = dag.base_coalesce_window_ms(
            vertex, scale=cfg.coalesce_window_scale, low_ms=cfg.coalesce_window_min_ms,
            high_ms=cfg.coalesce_window_max_ms, overrides=cfg.vertex_coalesce_ms,
        )
        if base_cap <= 0.1:
            return False, None
        if not active_dispatches and next_producer_end_s is None and not (
            dag.is_source(vertex) and device_inflight > 0
        ):
            return False, None
        boost = cfg.busy_coalesce_boost_ms if active_dispatches else 0.0
        hold_cap = min(base_cap + boost, max(0.0, slack_ms - cfg.safety_margin_ms))
        if hold_cap <= 0.25:
            return False, None
        key = (vertex, head_req.id)
        started = self._vertex_hold_started.get(key)
        rem_hold = hold_cap - (0.0 if started is None else (now_s - started) * 1000.0)
        if rem_hold <= 0.20:
            return False, None
        wake_s = now_s + min(rem_hold, 1.5) / 1000.0
        if next_producer_end_s is not None and next_producer_end_s > now_s + 0.00015:
            wake_s = min(next_producer_end_s, now_s + rem_hold / 1000.0)
        self._vertex_hold_started.setdefault(key, now_s)
        return True, wake_s

    def _clear_holds(self, vertex: str, batch: Sequence[Any]) -> None:
        for r in batch:
            self._defer_started_at.pop(r.id, None)
            self._vertex_hold_started.pop((vertex, r.id), None)

    def _decide_unserialized_edf(
        self, now_s: float, ready_by_stage: dict[str, list[Any]], free_lanes: Mapping[str, int | None],
        compatible_batch_fn: Any, max_batch_by_stage: Mapping[str, int], requests_by_id: Mapping[int, RequestMeta],
        allowed_batch_sizes: Mapping[str, Sequence[int]] | None,
    ) -> DispatchCommand | None:
        cands = [
            (v, r, requests_by_id[r.id]) for v in self.dag.vertices
            for r in ready_by_stage.get(v, ()) if r.id in requests_by_id and free_lanes.get(v) is not None
        ]
        if not cands:
            return None
        cands.sort(
            key=(lambda x: (x[2].deadline_s, -self.dag.rank(x[0]), x[1].id))
            if self.config.enable_edf else (lambda x: (-self.dag.rank(x[0]), x[2].arrival_s, x[1].id))
        )
        v, head_req, head_meta = cands[0]
        ln = free_lanes[v]
        assert ln is not None
        valid = self._valid_sizes_for(v, int(max_batch_by_stage.get(v, 1)), allowed_batch_sizes)
        batch = self._select_feasible_batch(
            v, head_req, head_meta, ready_by_stage[v], requests_by_id, compatible_batch_fn, valid, now_s
        )
        return DispatchCommand(
            stage=v, requests=tuple(batch), lane_index=int(ln),
            expected_duration_ms=self.dag.duration_ms(v, len(batch), quantile="p50"), reason=f"edf_noser:b{len(batch)}",
        )

    def decide_dispatch(
        self, *, now_s: float, ready_by_stage: dict[str, list[Any]], waiting_dep_by_stage: dict[str, list[Any]],
        active_dispatches: Mapping[str, ActiveDispatch], free_lanes: Mapping[str, int | None],
        compatible_batch_fn: Any, max_batch_by_stage: Mapping[str, int], requests_by_id: Mapping[int, RequestMeta],
        waiting_count: int = 0, allowed_batch_sizes: Mapping[str, Sequence[int]] | None = None,
        device_inflight: int = 0, lane_capacity_by_stage: Mapping[str, int] | None = None,
        ledger: ActiveLedger | None = None, stage_graph: Any = None,
    ) -> DispatchCommand | None:
        self._last_wakeup_hint_s = None
        cfg, dag = self.config, self.dag
        if not dag.vertices and stage_graph is not None:
            dag.bind_stage_graph(stage_graph)
        if ledger is not None:
            ledger.advance_clock(now_s, dag)
            active_dispatches = ledger.active_dispatches()
        if not cfg.enable_serialization:
            return self._decide_unserialized_edf(
                now_s, ready_by_stage, free_lanes, compatible_batch_fn,
                max_batch_by_stage, requests_by_id, allowed_batch_sizes,
            )

        all_ready = [
            (v, r, requests_by_id[r.id])
            for v in dag.vertices for r in ready_by_stage.get(v, ()) if r.id in requests_by_id
        ]
        if not all_ready:
            return None

        # Step 1: Zero-overhead N=1 fastpath
        if (
            cfg.enable_n1_fastpath and not active_dispatches
            and len(requests_by_id) == 1 and waiting_count == 0 and device_inflight == 0
        ):
            v, req, meta = all_ready[0]
            if (ln := free_lanes.get(v)) is not None:
                dur = dag.duration_ms(v, 1, quantile="p50")
                defer, wake_s = self._blocking_guard_defer(
                    now_s, v, meta, dur, waiting_dep_by_stage, requests_by_id, active_dispatches
                )
                if defer:
                    self._set_wakeup_hint(wake_s)
                    return None
                self._clear_holds(v, (req,))
                return DispatchCommand(v, (req,), int(ln), f"{v}_{int(ln)}", dur, f"n1:{v}_{int(ln)}")

        # Step 2: Graph-derived concurrency regimes
        total_inflight = len(requests_by_id) + waiting_count
        saturated = total_inflight > cfg.lookahead_backlog_limit
        multi_up = dag.allow_multi_upstream(alpha_cap=cfg.self_contention_alpha_cap)
        superadd_sink = dag.has_sink_superadditive_conflict(margin=cfg.superadditive_margin)
        any_up_can_batch = any(
            dag.can_batch(u, max_allowed=int(max_batch_by_stage.get(u, 1)), min_saving_ms=cfg.min_batch_saving_ms)
            for u in dag.upstream_vertices
        )
        nom_ms = max(dag.total_nominal_ms(quantile="p50"), 5.0)
        funnel_inflight = cfg.sink_funnel_inflight or (3 if superadd_sink else max(4, int(round(135.0 / nom_ms))))
        active_partners = tuple(d.stage for d in active_dispatches.values())
        sink_set, drain_s = set(dag.sinks), cfg.drain_band_ms / 1000.0

        def _lane_cap(v: str) -> int:
            return int(lane_capacity_by_stage.get(v, 2)) if lane_capacity_by_stage is not None else 2

        any_multi_sink = any(
            dag.allow_multi_sink(vs, lane_cap=_lane_cap(vs), alpha_cap=cfg.multi_sink_alpha_cap)
            for vs in dag.sinks
        )
        single_sink_superadd = superadd_sink and not any_up_can_batch and not any_multi_sink
        if superadd_sink and not any_up_can_batch and any_multi_sink:
            lam_rps = self.forecaster.estimated_demand_rate_rps(now_s)
            u_b2 = lam_rps / max(dag.unbatched_pair_capacity_rps(), 1.0)
            saturation_coalesce = (
                (u_b2 >= 1.02 and total_inflight >= 6)
                or (lam_rps <= 0.0 and total_inflight >= 10)
                or total_inflight >= 16
            )
            desync_dual_b1 = not saturation_coalesce
        else:
            saturation_coalesce = desync_dual_b1 = False

        sink_ready = [(v, r, m) for v, r, m in all_ready if v in sink_set]
        up_ready = [(v, r, m) for v, r, m in all_ready if v not in sink_set]
        if sink_ready:
            sink_ready.sort(key=lambda x: (x[2].deadline_s if cfg.enable_edf else x[2].arrival_s, x[1].id))
            min_sink_dl = sink_ready[0][2].deadline_s
        else:
            min_sink_dl = float("inf")
        if up_ready:
            min_up_dl = min(m.deadline_s for _, _, m in up_ready)
            def _up_key(it: tuple[str, Any, RequestMeta]) -> tuple[Any, ...]:
                v, req, meta = it
                rank = dag.rank(v)
                if not cfg.enable_edf:
                    return (-rank if cfg.enable_progress_drain else 0, meta.arrival_s, req.id)
                if cfg.enable_progress_drain:
                    in_band = (meta.deadline_s - min_up_dl) <= drain_s
                    return (0, -rank, meta.deadline_s, req.id) if in_band else (1, meta.deadline_s, -rank, req.id)
                return (meta.deadline_s, req.id)
            up_ready.sort(key=_up_key)
        else:
            min_up_dl = float("inf")

        def _shared_slack_ok(v: str, meta: RequestMeta) -> bool:
            if not cfg.enable_shared_slack_rta or ledger is None or not ledger.entries:
                return True
            return ledger.check_shared_slack_admission(
                v, now_s, dag, cand_deadline_s=meta.deadline_s, cand_priority_class=meta.priority_class,
                saturated=saturated, drain_band_ms=cfg.drain_band_ms,
            )

        def _emit(v: str, ln: int, batch: list[Any], head_meta: RequestMeta) -> DispatchCommand | None:
            dur = dag.concurrent_duration_ms(v, len(batch), active_partners, quantile="p50")
            if not active_dispatches:
                defer, wake_s = self._blocking_guard_defer(
                    now_s, v, head_meta, dur, waiting_dep_by_stage, requests_by_id, active_dispatches
                )
                if defer:
                    self._set_wakeup_hint(wake_s)
                    return None
            self._clear_holds(v, batch)
            sid = f"{v}_{ln}"
            return DispatchCommand(v, tuple(batch), ln, sid, dur, f"rt:{sid}:b{len(batch)}")

        def _try_hold_wave(v: str, batch: list[Any], head_req: Any, head_meta: RequestMeta, valid: tuple[int, ...],
                           extra_supply: bool) -> bool:
            if dag.is_source(v):
                has_sup, next_end = (device_inflight > 0 or waiting_count > 0), None
            else:
                preds, ancs = set(dag.in_edges(v)), dag.ancestors(v)
                p_ends = [
                    d.expected_end_s for d in active_dispatches.values()
                    if d.stage in preds and d.expected_end_s > now_s + 0.00015
                ]
                next_end = min(p_ends, default=None)
                has_sup = (
                    extra_supply or bool(p_ends) or any(ready_by_stage.get(a) for a in ancs)
                    or bool(waiting_dep_by_stage.get(v)) or (bool(active_dispatches) and device_inflight > 0)
                )
            hold, wake = self._should_hold_partial_wave(
                v, batch, head_req, head_meta, valid, now_s, total_inflight,
                device_inflight, has_sup, next_end, active_dispatches,
            )
            if hold:
                self._set_wakeup_hint(wake)
            return hold

        def _try_sink() -> DispatchCommand | None:
            for vs in dict.fromkeys(v for v, _, _ in sink_ready):
                ln = free_lanes.get(vs)
                if ln is None or f"{vs}_{int(ln)}" in active_dispatches:
                    continue
                valid = self._valid_sizes_for(vs, int(max_batch_by_stage.get(vs, 1)), allowed_batch_sizes)
                max_b = 1 if desync_dual_b1 else valid[-1]
                multi_sink = dag.allow_multi_sink(vs, lane_cap=_lane_cap(vs), alpha_cap=cfg.multi_sink_alpha_cap)
                funnel_cap = (
                    not desync_dual_b1 and cfg.enable_batching and max_b >= 2 and total_inflight >= funnel_inflight
                )
                kappa = (
                    max(1, int(cfg.vertex_concurrency_caps[vs])) if vs in cfg.vertex_concurrency_caps
                    else 1 if (not multi_sink or funnel_cap) else 2
                )
                n_sink_act = sum(1 for d in active_dispatches.values() if d.stage == vs)
                if n_sink_act >= kappa:
                    continue
                v_reqs = [r for v, r, _ in sink_ready if v == vs]
                deps = dag.in_edges(vs)
                pred_set = set(deps)
                done_reqs = [r for r in v_reqs if VertexRunQueue.are_predecessors_complete(r, deps)]
                inf_reqs = [r for r in v_reqs if not VertexRunQueue.are_predecessors_complete(r, deps)]
                use_done = bool(done_reqs) and (
                    not inf_reqs
                    or (requests_by_id[done_reqs[0].id].deadline_s
                        - requests_by_id[inf_reqs[0].id].deadline_s) <= drain_s
                )
                n_act_preds = sum(1 for d in active_dispatches.values() if d.stage in pred_set)

                if single_sink_superadd or use_done:
                    pool = v_reqs if (single_sink_superadd or not self.hw_stream_priorities) else done_reqs
                    head_req, head_meta = pool[0], requests_by_id[pool[0].id]
                    batch = self._select_feasible_batch(
                        vs, head_req, head_meta, pool, requests_by_id,
                        compatible_batch_fn, valid if max_b > 1 else (1,), now_s,
                    )
                    if use_done and not single_sink_superadd:
                        # Case A: Cost-dominance edge pairing under serial upstream
                        if (
                            cfg.enable_batching and cfg.enable_pareto_pairing and not multi_up
                            and len(batch) == 1 and max_b >= 2 and head_meta.priority_class != "urgent"
                            and total_inflight >= 3
                        ):
                            fd = self._defer_started_at.get(head_req.id)
                            elapsed = 0.0 if fd is None else (now_s - fd) * 1000.0
                            inf_map = {r.id: r for r in inf_reqs}
                            b2_p99 = dag.duration_ms(vs, valid[1], quantile="p99")
                            head_dl_ms = (head_meta.deadline_s - now_s) * 1000.0
                            best_wake = None
                            for ad in active_dispatches.values():
                                w_pair = dag.edge_pairing_window_ms(ad.stage, vs) if ad.stage in pred_set else 0.0
                                rem_u = (ad.expected_end_s - now_s) * 1000.0
                                if w_pair > 0.25 and elapsed < w_pair and 0.0 < rem_u <= w_pair:
                                    compat = any(
                                        (cr := inf_map.get(rid)) is not None and compatible_batch_fn(vs, head_req, cr)
                                        for rid in ad.request_ids
                                    )
                                    if compat and head_dl_ms >= rem_u + b2_p99 + cfg.safety_margin_ms:
                                        best_wake = (ad.expected_end_s if best_wake is None
                                                     else min(best_wake, ad.expected_end_s))
                            if best_wake is not None:
                                self._defer_started_at.setdefault(head_req.id, now_s)
                                self._set_wakeup_hint(best_wake)
                                continue
                        # Case B: Saturation super-additive wave pairing
                        if (
                            superadd_sink and cfg.enable_batching and cfg.enable_pareto_pairing
                            and saturation_coalesce and max_b >= 2 and head_meta.priority_class != "urgent"
                        ):
                            target_b = min(max_b, 4 if total_inflight >= 8 else 2)
                            if len(batch) < target_b <= len(requests_by_id):
                                inf_map = {r.id: r for r in inf_reqs}
                                has_up = any(compatible_batch_fn(vs, head_req, r) for r in inf_reqs) or bool(up_ready)
                                if not has_up:
                                    for ad in active_dispatches.values():
                                        if ad.stage in sink_set:
                                            continue
                                        kn = [inf_map[rid] for rid in ad.request_ids if rid in inf_map]
                                        if not kn or any(compatible_batch_fn(vs, head_req, cr) for cr in kn):
                                            has_up = True
                                            break
                                cap_ms = 4.0 if len(batch) >= 2 else 12.0
                                can_up = True if len(batch) < 2 else any(
                                    d.stage in pred_set and 0.0 < (d.expected_end_s - now_s) * 1000.0 <= cap_ms
                                    for d in active_dispatches.values()
                                )
                                fd = self._defer_started_at.get(head_req.id)
                                rem_hold = cap_ms - (0.0 if fd is None else (now_s - fd) * 1000.0)
                                if has_up and can_up and rem_hold > 0.25:
                                    ends = [
                                        d.expected_end_s for d in active_dispatches.values()
                                        if d.stage not in sink_set and d.expected_end_s > now_s + 0.0002
                                    ]
                                    wake = min(min(ends) if ends else now_s + 0.001, now_s + rem_hold / 1000.0)
                                    self._defer_started_at.setdefault(head_req.id, now_s)
                                    self._set_wakeup_hint(wake)
                                    continue
                        # Case C: General slack-bounded sink wave coalescing
                        if not saturation_coalesce and not desync_dual_b1 and max_b >= 2 and len(batch) < max_b:
                            ancs = dag.ancestors(vs)
                            extra = (
                                bool(inf_reqs) or bool(up_ready)
                                or any(d.stage in ancs for d in active_dispatches.values())
                            )
                            if _try_hold_wave(vs, batch, head_req, head_meta, valid, extra):
                                continue
                else:
                    if not inf_reqs:
                        continue
                    head_req, head_meta = inf_reqs[0], requests_by_id[inf_reqs[0].id]
                    is_preempt = bool(done_reqs)
                    allow_overlap = superadd_sink and (desync_dual_b1 or total_inflight < funnel_inflight)
                    if (superadd_sink and not single_sink_superadd
                            and n_act_preds >= 1 and total_inflight >= funnel_inflight):
                        continue
                    if cfg.enable_wave_coalescing and n_sink_act > 0 and not is_preempt and not allow_overlap:
                        continue
                    if (
                        cfg.enable_wave_coalescing and cfg.enable_batching and max_b >= 2
                        and head_meta.priority_class != "urgent" and not is_preempt
                        and not allow_overlap and n_act_preds >= 2
                    ):
                        continue
                    if cfg.enable_batching and max_b >= 2 and not self.hw_stream_priorities:
                        batch = self._select_feasible_batch(
                            vs, head_req, head_meta, v_reqs, requests_by_id,
                            compatible_batch_fn, valid if max_b > 1 else (1,), now_s,
                        )
                    else:
                        batch = [head_req]

                if not _shared_slack_ok(vs, head_meta):
                    continue
                if (cmd := _emit(vs, int(ln), batch, head_meta)) is not None:
                    return cmd
            return None

        def _try_upstream() -> DispatchCommand | None:
            if not up_ready:
                return None
            max_up = (
                int(cfg.max_active_upstream) if cfg.max_active_upstream is not None
                else 4 if (superadd_sink or multi_up)
                else 2 if (dag.can_expand_upstream_at_saturation() and total_inflight >= cfg.saturation_expand_inflight)
                else 1
            )
            n_up_act = (
                len({rid for d in active_dispatches.values() if d.stage not in sink_set for rid in d.request_ids})
                if superadd_sink else sum(1 for d in active_dispatches.values() if d.stage not in sink_set)
            )
            if n_up_act >= max_up:
                return None
            r_done = [it for it in up_ready if VertexRunQueue.are_predecessors_complete(it[1], dag.in_edges(it[0]))]
            r_chain = [
                it for it in up_ready if not VertexRunQueue.are_predecessors_complete(it[1], dag.in_edges(it[0]))
            ]
            prefer_done = r_done and (not r_chain or r_chain[0][2].deadline_s >= r_done[0][2].deadline_s - drain_s)
            ordered = (r_done + r_chain) if prefer_done else (r_chain + r_done)

            for v, head_req, head_meta in ordered:
                n_act_v = sum(1 for d in active_dispatches.values() if d.stage == v)
                kappa_v = dag.self_concurrency_cap(
                    v, lane_cap=_lane_cap(v), alpha_cap=cfg.self_contention_alpha_cap,
                    dominance_margin=cfg.funnel_dominance_margin, min_saving_ms=cfg.min_batch_saving_ms,
                    overrides=cfg.vertex_concurrency_caps,
                )
                if n_act_v >= kappa_v:
                    continue
                head_done = VertexRunQueue.are_predecessors_complete(head_req, dag.in_edges(v))
                if not dag.is_source(v) and not head_done and n_act_v >= 1 and not single_sink_superadd and not (
                    superadd_sink and (saturation_coalesce or desync_dual_b1 or total_inflight < funnel_inflight)
                ):
                    continue
                ln = free_lanes.get(v)
                if ln is None or f"{v}_{int(ln)}" in active_dispatches or not _shared_slack_ok(v, head_meta):
                    continue
                valid = self._valid_sizes_for(v, int(max_batch_by_stage.get(v, 1)), allowed_batch_sizes)
                if cfg.enable_wave_coalescing and cfg.enable_batching and valid[-1] >= 2:
                    pool = [
                        r for r in ready_by_stage.get(v, ())
                        if r.id in requests_by_id
                        and (not head_done or VertexRunQueue.are_predecessors_complete(r, dag.in_edges(v)))
                    ]
                    batch = self._select_feasible_batch(
                        v, head_req, head_meta, pool, requests_by_id, compatible_batch_fn, valid, now_s
                    )
                    if len(batch) < valid[-1] and _try_hold_wave(v, batch, head_req, head_meta, valid, False):
                        continue
                else:
                    batch = [head_req]
                if (cmd := _emit(v, int(ln), batch, head_meta)) is not None:
                    return cmd
            return None

        # Step 3: Cross-group arbitration
        if sink_ready and up_ready and (min_up_dl + drain_s < min_sink_dl):
            if (cmd := _try_upstream()) is not None:
                return cmd
        if (cmd := _try_sink()) is not None:
            return cmd
        return _try_upstream()
