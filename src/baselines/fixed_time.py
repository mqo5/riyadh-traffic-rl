"""Fixed-time controller running Webster time-of-day plans.

Plans switch only at a cycle boundary (start of phase 0), never mid-cycle.
"""
from __future__ import annotations

from src.baselines.webster import Plan, plan_for
from src.common.config import IntersectionCfg
from src.demand.calendar import DayInfo
from src.env.network import NetworkInfo
from src.env.safety_config import check_cyclic_program
from src.env.signal import SignalTimer


class FixedTimeController:
    name = "fixed"

    def __init__(self, cfg: IntersectionCfg, plans: dict[str, list[Plan]]):
        self.cfg = cfg
        self.plans = plans
        for ps in plans.values():
            for p in ps:
                errs = check_cyclic_program(list(p.greens_s), cfg)
                if errs:
                    raise ValueError(f"unsafe Webster plan {p.day_type} {p.start_h}-{p.end_h}: {errs}")
        self.timer: SignalTimer | None = None
        self.day_plans: list[Plan] = []
        self.plan: Plan | None = None

    def on_start(self, traci, t: float, info: DayInfo, net: NetworkInfo) -> None:
        self.day_plans = self.plans[info.day_type]
        self.plan = plan_for(self.day_plans, t)
        self.timer = SignalTimer(self.cfg, net, traci, start_phase=0)
        self.timer.start(t)

    def on_step(self, t: float) -> None:
        tm = self.timer
        assert tm is not None and self.plan is not None
        if tm.tick(t) and tm.phase == 0:
            self.plan = plan_for(self.day_plans, t)
        if tm.in_green and tm.elapsed(t) >= self.plan.greens_s[tm.phase]:
            tm.request_switch(t, (tm.phase + 1) % len(self.cfg.phases))
