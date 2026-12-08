"""Safety layer (hard rule 1): sits between the agent and the signal and overrides unsafe actions.

Enforced in code, never learned:
  - fixed flashing green + yellow + all-red between greens (SignalTimer inserts them; they cannot
    be shortened)
  - minimum green, and the pedestrian minimum on through / one-road-at-a-time phases
  - maximum green per phase
  - fixed phase order (Riyadh signals, intersection.fixed_order): the only possible next phase is
    the next one in the order
  - maximum red per approach, by a feasibility check: a request is only accepted if, after it,
    every other phase can still be served before its red reaches max_red - margin when they are
    served back-to-back at minimum green (in the fixed order, or earliest deadline first when the
    order is free). Otherwise the next (most overdue) phase is served instead.
The PhaseTracker reads the real signal state from SUMO every second, so the checks also hold
across fallback periods when SUMO's actuated program was in charge.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.common.config import IntersectionCfg, SafetyLayerCfg
from src.env.network import NetworkInfo

STAGES = ("green", "flash", "yellow", "all_red")


class PhaseTracker:
    """Current phase/stage, green start and per-phase red start, read from SUMO each second."""

    def __init__(self, net: NetworkInfo, n_phases: int, t0: float):
        self.net = net
        self.n = n_phases
        self.phase = 0
        self.stage = "green"
        self.green_start = t0
        self.red_since = {p: t0 for p in range(n_phases)}  # last time each phase stopped being green

    def update(self, traci, t: float) -> bool:
        """Read the signal; returns True if a new green started this second."""
        phase, stage = self.net.stage_of(traci.trafficlight.getPhase(self.net.tls_id))
        started = stage == "green" and (self.stage != "green" or phase != self.phase)
        if self.stage == "green" and (stage != "green" or phase != self.phase):
            self.red_since[self.phase] = t        # red counted from the end of green (conservative)
        if started:
            self.green_start = t
        self.phase, self.stage = phase, stage
        return started

    def green_elapsed(self, t: float) -> float:
        return t - self.green_start if self.stage == "green" else 0.0

    def red_time(self, p: int, t: float) -> float:
        if p == self.phase and self.stage == "green":
            return 0.0
        return t - self.red_since[p]


@dataclass(frozen=True)
class SafetyDecision:
    requested: int | None
    applied: int | None          # phase green after this decision (None: no change possible now)
    switch: bool                 # a phase change starts now
    override: bool               # the agent's request was replaced
    reason: str | None           # min_green | pedestrian_min | max_green | max_red | fixed_order | in_clearance

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class SafetyLayer:
    def __init__(self, inter: IntersectionCfg, cfg: SafetyLayerCfg, decision_interval_s: float):
        self.inter = inter
        self.cfg = cfg
        self.dt = decision_interval_s
        self.min_green = [inter.min_green_for(p) for p in inter.phases]
        self.max_green = [inter.max_green_for(p) for p in inter.phases]
        self.clear = inter.timing.clearance_s
        self.limit = inter.timing.max_red_s - cfg.max_red_margin_s

    def edf_order(self, tr: PhaseTracker, t: float, exclude: set[int]) -> list[int]:
        """Order in which the other phases would be served: the fixed order after the current
        phase (Riyadh), or by deadline (longest red first) when the order is free."""
        if self.inter.fixed_order:
            seq = [(tr.phase + k) % tr.n for k in range(1, tr.n)]
            return [p for p in seq if p not in exclude]
        return sorted((p for p in range(tr.n) if p not in exclude), key=lambda p: -tr.red_time(p, t))

    def next_phase(self, tr: PhaseTracker) -> int:
        return (tr.phase + 1) % tr.n

    def feasible(self, tr: PhaseTracker, t: float, current_ends: float, first: int | None) -> bool:
        """Can every other phase still be served in time if the current green ends at `current_ends`,
        `first` is served next (None = deadline order), then the rest in deadline order?"""
        seq = ([first] if first is not None else []) + self.edf_order(tr, t, {tr.phase, first})
        t_end = current_ends
        for p in seq:
            start = t_end + self.clear
            if start - tr.red_since[p] > self.limit:
                return False
            t_end = start + self.min_green[p]
        return True

    def _min_green_reason(self, cur: int, elapsed: float) -> str:
        ped = (self.inter.phases[cur].kind in ("through", "approach")
               and self.min_green[cur] > self.inter.timing.min_green_s)
        return "pedestrian_min" if ped and elapsed >= self.inter.timing.min_green_s else "min_green"

    def decide(self, requested: int, tr: PhaseTracker, t: float) -> SafetyDecision:
        if tr.stage != "green":
            return SafetyDecision(requested, None, False, False, "in_clearance")
        cur, el = tr.phase, tr.green_elapsed(t)
        if el < self.min_green[cur]:
            reason = self._min_green_reason(cur, el)
            return SafetyDecision(requested, cur, False, requested != cur, reason if requested != cur else None)
        most_overdue = self.edf_order(tr, t, {cur})[0]
        if requested == cur:
            if el + self.dt > self.max_green[cur]:  # the next decision would come too late
                return SafetyDecision(requested, most_overdue, True, True, "max_green")
            if not self.feasible(tr, t, t + self.dt, None):
                return SafetyDecision(requested, most_overdue, True, True, "max_red")
            return SafetyDecision(requested, cur, False, False, None)
        if self.inter.fixed_order and requested != self.next_phase(tr):
            return SafetyDecision(requested, self.next_phase(tr), True, True, "fixed_order")
        if not self.feasible(tr, t, t, requested):
            return SafetyDecision(requested, most_overdue, True, most_overdue != requested, "max_red")
        return SafetyDecision(requested, requested, True, False, None)
