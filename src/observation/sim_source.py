"""SimObservationSource: SUMO ground truth + camera noise model -> shared observation format.

Timing: a frame is captured every `interval_s` at times t with (t + latency) % interval == 0,
and delivered `latency_s` later. So a consumer deciding every interval_s seconds always gets
an observation that is exactly latency_s old (or a missing one before the first delivery).

The runner must call `on_sim_step(t)` after every simulation step.
`last_truth` exposes the ground truth of the last delivered frame for EVALUATION ONLY;
controllers must never read it.
"""
from __future__ import annotations

from collections import deque

from src.common.config import IntersectionCfg, ObservationCfg
from src.common.seeding import rng_for
from src.demand.calendar import DayInfo
from src.env.network import NetworkInfo
from src.observation.base import IntersectionObservation, LaneObservation, ObservationSource
from src.observation.noise import CameraCondition, CameraNoiseModel, sample_conditions
from src.observation.sim_truth import LaneTruth, TruthTracker


class SimObservationSource(ObservationSource):
    name = "sim"

    def __init__(self, cfg: ObservationCfg, inter: IntersectionCfg, net: NetworkInfo, traci,
                 info: DayInfo, seed: int, conditions: list[CameraCondition] | None = None):
        self.cfg = cfg
        self.truth = TruthTracker(cfg.rules, inter, net, traci, gap_detector=cfg.camera.gap_detector)
        self.conditions = (conditions if conditions is not None
                           else sample_conditions(info, cfg, list(net.approaches), seed))
        self.noise = CameraNoiseModel(cfg, self.conditions, rng_for(seed, info.date, "observation"),
                                      rng_for(seed, info.date, "observation_gap") if cfg.camera.gap_detector else None)
        self._lanes = [lane for lane, _, _ in self.truth.lanes]
        self._meta = {lane: (a, i) for lane, a, i in self.truth.lanes}
        self._pending: deque[tuple[IntersectionObservation, dict[str, LaneTruth]]] = deque()
        self._latest: IntersectionObservation | None = None
        self.last_truth: dict[str, LaneTruth] | None = None

    def lane_ids(self) -> list[str]:
        return list(self._lanes)

    def on_sim_step(self, t: float) -> None:
        self.truth.step(t)
        cam = self.cfg.camera
        if int(round(t + cam.latency_s)) % cam.interval_s == 0:
            truths = self.truth.capture(t)
            obs = self.noise.apply(truths, received_s=t + cam.latency_s)
            self._pending.append((obs, truths))

    def observe(self, t: float) -> IntersectionObservation:
        while self._pending and self._pending[0][0].received_s <= t + 1e-9:
            self._latest, self.last_truth = self._pending.popleft()
        if self._latest is None:
            return IntersectionObservation(t, t, self.name, {
                lane: LaneObservation.missing(lane, *self._meta[lane]) for lane in self._lanes})
        return self._latest
