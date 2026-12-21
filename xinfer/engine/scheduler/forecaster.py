"""Per-robot periodic phase & deadline forecaster for blocking guard and auto-period tightening."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass
class _RobotPhaseState:
    arrivals: deque[float] = field(default_factory=lambda: deque(maxlen=8))
    period_s: float = 0.180
    last_budget_ms: float = 150.0
    ewma_period_s: float | None = None
    ewma_jitter_ratio: float = 0.0


@dataclass(frozen=True)
class ForecastedArrival:
    robot: str
    predicted_arrival_s: float
    predicted_deadline_s: float
    predicted_budget_ms: float


class PhaseArrivalForecaster:
    """Tracks per-robot inter-arrival period ``T_r`` and phase to predict imminent requests."""

    def __init__(
        self, *, default_period_s: float = 0.180, min_samples: int = 3, max_jitter_ratio: float = 0.35
    ) -> None:
        self.default_period_s = float(default_period_s)
        self.min_samples = int(min_samples)
        self.max_jitter_ratio = float(max_jitter_ratio)
        self._robots: dict[str, _RobotPhaseState] = {}

    @staticmethod
    def _norm(robot: str | None) -> str | None:
        if not robot:
            return None
        key = str(robot)
        return key.rsplit(":", 1)[0] if (":" in key and key.rsplit(":", 1)[1].isdigit()) else key

    def observe(self, robot: str | None, arrival_s: float, budget_ms: float) -> None:
        key = self._norm(robot)
        if key is None:
            return
        st = self._robots.get(key)
        if st is None:
            st = _RobotPhaseState(period_s=self.default_period_s, last_budget_ms=float(budget_ms))
            st.arrivals.append(arrival_s)
            self._robots[key] = st
            if len(self._robots) > 64:
                stale = [
                    k for k, v in self._robots.items()
                    if k != key and v.arrivals and arrival_s - v.arrivals[-1] > 2.0
                ]
                for k in stale:
                    del self._robots[k]
            return
        dt = arrival_s - st.arrivals[-1]
        st.arrivals.append(arrival_s)
        st.last_budget_ms = float(budget_ms)
        if 0.025 <= dt <= 1.0:
            if st.ewma_period_s is None:
                if len(st.arrivals) == 2 and dt < 0.8 * self.default_period_s:
                    return
                st.ewma_period_s, st.ewma_jitter_ratio = dt, 0.0
            else:
                rel = abs(dt - st.ewma_period_s) / max(st.ewma_period_s, 1e-3)
                st.ewma_jitter_ratio = 0.7 * st.ewma_jitter_ratio + 0.3 * rel
                st.ewma_period_s = 0.7 * st.ewma_period_s + 0.3 * dt
            st.period_s = st.ewma_period_s

    def locked_period_ms(self, robot: str | None) -> float | None:
        key = self._norm(robot)
        st = self._robots.get(key) if key is not None else None
        if st is None or len(st.arrivals) < 4:
            return None
        dts = [
            st.arrivals[i] - st.arrivals[i - 1]
            for i in range(1, len(st.arrivals)) if 0.025 <= st.arrivals[i] - st.arrivals[i - 1] <= 0.500
        ]
        if len(dts) < 3:
            return None
        inliers = sorted(dt for dt in dts if dt <= 1.75 * min(dts))
        if len(inliers) < 3:
            return None
        med = inliers[len(inliers) // 2]
        mad = sorted(abs(dt - med) for dt in inliers)[len(inliers) // 2]
        return med * 1000.0 if (mad / max(med, 1e-6) <= 0.15) else None

    def forecast(
        self, now_s: float, *, horizon_s: float = 0.040, active_robots: set[str] | None = None
    ) -> list[ForecastedArrival]:
        active = {self._norm(r) or r for r in (active_robots or ())}
        end_s = now_s + horizon_s
        out: list[ForecastedArrival] = []
        for key, st in self._robots.items():
            if key in active or len(st.arrivals) < self.min_samples or st.ewma_jitter_ratio > self.max_jitter_ratio:
                continue
            last = st.arrivals[-1]
            if now_s - last > max(2.5 * st.period_s, 0.500):
                continue
            pred = last + st.period_s
            while pred < now_s - 0.004:
                pred += st.period_s
            if now_s - 0.004 <= pred <= end_s:
                t = max(now_s, pred)
                out.append(ForecastedArrival(key, t, t + st.last_budget_ms / 1000.0, st.last_budget_ms))
        out.sort(key=lambda item: item.predicted_deadline_s)
        return out

    def update_budget(self, robot: str | None, budget_ms: float) -> None:
        if (key := self._norm(robot)) is not None and (st := self._robots.get(key)) is not None:
            st.last_budget_ms = float(budget_ms)

    def remove_robot(self, robot: str | None) -> None:
        if (key := self._norm(robot)) is not None:
            self._robots.pop(key, None)

    def estimated_demand_rate_rps(self, now_s: float) -> float:
        rate = 0.0
        for st in self._robots.values():
            if not st.arrivals or now_s - st.arrivals[-1] > max(2.2 * st.period_s, 0.420):
                continue
            dts = sorted(
                st.arrivals[i] - st.arrivals[i - 1]
                for i in range(1, len(st.arrivals)) if 0.025 <= st.arrivals[i] - st.arrivals[i - 1] <= 1.0
            )
            p_est = (
                st.period_s if not dts
                else self.default_period_s if (len(dts) == 1 and dts[0] < 0.8 * self.default_period_s)
                else dts[len(dts) // 2]
            )
            rate += 1.0 / max(p_est, 0.025)
        return rate
