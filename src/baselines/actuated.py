"""SUMO built-in actuated control (gap-based extension between min and max green).

Default timing comes from configs/intersection.yaml (min green = pedestrian minimum, max green,
max-gap). An ActuatedTiming re-times SUMO's actuated program at the start of the run through TraCI
(used by the tuned-actuated baseline, Phase 5b); the shared network files are not changed. The RL
harness uses the default timing unless the experiment sets harness_actuated_timing (RL v2).
"""
from __future__ import annotations

from dataclasses import dataclass

from src.common.config import IntersectionCfg
from src.demand.calendar import DayInfo
from src.env.network import ACTUATED_PROGRAM, NetworkInfo
from src.env.safety_config import check_actuated, check_greens, check_max_red


@dataclass(frozen=True)
class ActuatedTiming:
    min_green_s: float          # applied to every phase; must be >= that phase's pedestrian minimum
    max_green_s: float
    max_gap_s: float

    @property
    def name(self) -> str:
        return f"actuated_min{self.min_green_s:g}_max{self.max_green_s:g}_gap{self.max_gap_s:g}"


def check_timing(t: ActuatedTiming, cfg: IntersectionCfg) -> list[str]:
    n = len(cfg.phases)
    errs = check_greens([t.min_green_s] * n, cfg) + check_max_red([t.max_green_s] * n, cfg)
    if t.max_green_s < t.min_green_s:
        errs.append("max green < min green")
    if t.max_gap_s <= 0:
        errs.append("max gap must be > 0")
    return errs


class ActuatedController:
    def __init__(self, cfg: IntersectionCfg, timing: ActuatedTiming | None = None, name: str | None = None):
        errs = check_actuated(cfg) if timing is None else check_timing(timing, cfg)
        if errs:
            raise ValueError(f"unsafe actuated timing: {errs}")
        self.cfg = cfg
        self.timing = timing
        self.name = name or ("actuated" if timing is None else timing.name)

    def on_start(self, traci, t: float, info: DayInfo, net: NetworkInfo) -> None:
        tls = net.tls_id
        if self.timing is not None:
            self._retime(traci, tls)
        traci.trafficlight.setProgram(tls, ACTUATED_PROGRAM)
        traci.trafficlight.setPhase(tls, 0)          # (re)starts phase 0 with the program's timing

    def _retime(self, traci, tls: str) -> None:
        retime_actuated(traci, tls, self.timing)

    def on_step(self, t: float) -> None:
        return None  # SUMO runs the actuated logic itself


def retime_actuated(traci, tls: str, tm: ActuatedTiming) -> None:
    """Set min/max green of every green phase and the max-gap of SUMO's actuated program (in this run only)."""
    act = next(lg for lg in traci.trafficlight.getAllProgramLogics(tls) if lg.programID == ACTUATED_PROGRAM)
    phases = []
    for p in act.phases:
        if p.name:                                # named phases are the greens (see network.py)
            phases.append(traci.trafficlight.Phase(tm.min_green_s, p.state, tm.min_green_s, tm.max_green_s,
                                                   p.next, p.name))
        else:
            phases.append(traci.trafficlight.Phase(p.duration, p.state, p.minDur, p.maxDur, p.next, p.name))
    params = dict(act.subParameter)
    params["max-gap"] = str(tm.max_gap_s)
    traci.trafficlight.setProgramLogic(tls, traci.trafficlight.Logic(act.programID, act.type, 0, phases, params))
    traci.trafficlight.setParameter(tls, "max-gap", str(tm.max_gap_s))
