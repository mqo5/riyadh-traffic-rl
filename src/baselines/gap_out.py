"""Gap-out rule run through the RL agent's own path (a diagnostic probe, not a new baseline).

It is the tuned-actuated logic (min green, max green, end the green after a gap of max_gap_s), but it
is decided by the ControlHarness exactly like the agent: only at decision times (every
rl.env.decision_interval_s), through the safety layer, with the camera-confidence fallback. So it shows
what the decision interval and the information source cost, without any learning:
  info="actdet"  gap at SUMO's own actuated detectors (<tls>_actuated_D*, ~2 s of travel before the
                 stop line): the tuned-actuated controller itself, only decided less often
  info="zone"    gap = time since the camera last saw any vehicle in the 100 m zone of the green road
                 (agent-visible data; the zone is longer than the detector distance, so it is stricter)
  info="camgap"  the camera's virtual detector on the actdet line (LaneObservation.gap_s, needs
                 observation.camera.gap_detector): detector logic with camera misses
A stop-line loop is NOT used: queue discharge headways there are ~2 s, so a 1.5 s gap would cut
greens while the queue is still leaving (found in the first probe run).
Action: 0 = keep the current road green, 1 = next road (the agent's action space).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from src.agents.rl_controller import RLController
from src.common.config import ExperimentCfg
from src.common.movements import bay_edge
from src.env.network import ACTUATED_PROGRAM, pid

INFOS = ("actdet", "zone", "camgap")


@dataclass(frozen=True)
class GapRule:
    min_green_s: float
    max_green_s: float
    max_gap_s: float

    def action(self, green_elapsed: float, gap_s: float) -> int:
        """1 (next road) once the minimum is served and the road went quiet, or at the maximum."""
        if green_elapsed < self.min_green_s:
            return 0
        return int(green_elapsed >= self.max_green_s or gap_s >= self.max_gap_s)


class ZoneGap:
    """Seconds since the camera last saw a vehicle in the zone of the current green road.
    A frame counts at its capture time; an invalid lane counts as 'vehicle seen' (no gap-out on missing data)."""

    def __init__(self) -> None:
        self.last_seen = -math.inf

    def update(self, obs, approach: str) -> None:
        for lo in obs.lanes.values():
            if lo.approach == approach and (not lo.valid or (lo.vehicle_count or 0) > 0):
                self.last_seen = max(self.last_seen, obs.time_s)

    def gap(self, t: float, green_start: float) -> float:
        return t - max(self.last_seen, green_start)


def actuated_detectors(traci, tls: str, approach_bay_edge: str) -> list[str]:
    """SUMO's own detectors of the actuated program on one approach (it builds them on the bay lanes)."""
    head = f"{tls}_{ACTUATED_PROGRAM}_D"
    return [d for d in traci.inductionloop.getIDList()
            if d.startswith(head) and traci.inductionloop.getLaneID(d).rsplit("_", 1)[0] == approach_bay_edge]


class GapOutController(RLController):
    """The gap-out rule in place of a trained model (variant 'live': no forecaster is loaded)."""

    def __init__(self, cfg: ExperimentCfg, rule: GapRule, info: str, name: str):
        if info not in INFOS:
            raise ValueError(f"info must be one of {INFOS}, not {info!r}")
        super().__init__(cfg, "live", model=None, name=name)
        self.rule, self.info = rule, info
        self.zone_gap = ZoneGap()
        self._dets: dict[str, list[str]] = {}

    def _road(self) -> str:
        return self.net.phase_names[self.harness.tracker.phase]

    def _det_gap(self, a: str) -> float:
        if a not in self._dets:
            self._dets[a] = actuated_detectors(self.tc, self.net.tls_id, pid(self.net.prefix, bay_edge(a)))
            if not self._dets[a]:
                raise RuntimeError(f"no actuated detectors found for approach {a}")
        return min(self.tc.inductionloop.getTimeSinceDetection(d) for d in self._dets[a])

    def choose(self, t: float, ctx) -> tuple[int, list[float] | None, str | None]:
        elapsed = self.harness.tracker.green_elapsed(t)
        a = self._road()
        self.zone_gap.update(ctx.obs, a)
        if self.info == "actdet":
            gap = self._det_gap(a)
        elif self.info == "zone":
            gap = self.zone_gap.gap(t, t - elapsed)
        else:   # invalid lanes count as 'vehicle just seen' (no gap-out on missing data)
            gap = min(lo.gap_s if lo.valid else 0.0 for lo in ctx.obs.lanes.values() if lo.approach == a)
        return self.rule.action(elapsed, gap), [gap, elapsed], "gap_s,green_elapsed_s"
