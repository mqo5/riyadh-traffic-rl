"""Fallback to actuated control (hard rule 2) when observations are missing or confidence is low.

A decision is "bad" when any lane is missing or any lane's confidence is below min_confidence.
  enter: `enter_after` bad decisions in a row  -> hand over to SUMO's actuated program
  exit:  `exit_after` good decisions in a row  -> hand back to the agent
Handovers happen only at the START of a green, so no phase is cut short or stretched:
  RL -> actuated: the safety layer ends the current green (respecting min green); when the next
                  green starts, SUMO's actuated program takes over at that phase.
  actuated -> RL: when SUMO's actuated program starts a green, the Python timer takes over there.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from src.common.config import FallbackCfg
from src.observation.base import IntersectionObservation

Mode = Literal["rl", "to_fallback", "fallback", "to_rl"]


@dataclass
class FallbackState:
    mode: Mode
    bad_streak: int
    good_streak: int
    reason: str | None           # why the last decision was bad (missing lanes / low confidence)


class FallbackManager:
    def __init__(self, cfg: FallbackCfg, start_in_fallback: bool = True):
        self.cfg = cfg
        self.state = FallbackState("fallback" if start_in_fallback else "rl", 0, 0, None)

    @property
    def agent_in_control(self) -> bool:
        return self.state.mode == "rl"

    @property
    def actuated_in_control(self) -> bool:
        return self.state.mode in ("fallback", "to_rl")

    def assess(self, obs: IntersectionObservation) -> tuple[bool, str | None]:
        missing = obs.missing_lanes
        if missing:
            return False, f"missing: {','.join(missing)}"
        low = [k for k, lo in obs.lanes.items() if lo.confidence < self.cfg.min_confidence]
        if low:
            return False, f"low_confidence: {','.join(low)} (min {obs.min_confidence():.2f})"
        return True, None

    def update(self, obs: IntersectionObservation, allow_exit: bool = True) -> FallbackState:
        """Call once per decision. allow_exit=False keeps actuated control (e.g. during warm-up)."""
        ok, why = self.assess(obs)
        s = self.state
        s.reason = why
        s.good_streak = s.good_streak + 1 if ok else 0
        s.bad_streak = 0 if ok else s.bad_streak + 1
        if s.mode == "rl" and s.bad_streak >= self.cfg.enter_after:
            s.mode = "to_fallback"
        elif s.mode == "fallback" and allow_exit and s.good_streak >= self.cfg.exit_after:
            s.mode = "to_rl"
        elif s.mode == "to_rl" and not ok:
            s.mode = "fallback"          # camera went bad again before the handover happened
        return s

    def handed_over(self) -> None:
        """Called when a pending handover has been executed at a green start."""
        if self.state.mode == "to_fallback":
            self.state.mode = "fallback"
        elif self.state.mode == "to_rl":
            self.state.mode = "rl"
