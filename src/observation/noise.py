"""Camera error model: turns ground truth (LaneTruth) into what a CV pipeline would report.

Errors modelled (all parameters in configs/observation.yaml):
  - missed detections: probability falls linearly from p_near (stop line) to p_far (zone end)
  - occlusion: a vehicle right behind a van/bus may be hidden
  - phantom vehicles (false positives) and phantom line crossings (fixed rate, and optionally per true
    crossing, as measured for the real tracker in Phase 6)
  - speed estimation error (relative, per vehicle)
  - frame dropouts (one approach, one observation) and camera outages (minutes)
  - degradation episodes: dust storms (all cameras), low-sun glare (east camera at sunrise,
    west camera at sunset) multiply the detection probability
  - incident flags: whole flag episodes can be missed; false alarms appear at a fixed rate

The reported confidence is the camera's OWN estimate (image quality x visible occlusion);
it never uses the true error, so no ground truth leaks into the observation.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np

from src.common.config import ObservationCfg
from src.common.seeding import rng_for
from src.demand.calendar import DayInfo
from src.observation.base import IntersectionObservation, LaneObservation
from src.observation.sim_truth import LaneTruth

CONDITIONS_FILE = "camera_conditions.json"
ConditionKind = Literal["outage", "dust", "glare"]


@dataclass(frozen=True)
class CameraCondition:
    kind: ConditionKind
    approaches: tuple[str, ...]
    start_s: float
    end_s: float
    detection_factor: float        # 0 for outages

    def active(self, t: float) -> bool:
        return self.start_s <= t < self.end_s


# ---------------------------------------------------------------- per-day conditions
def sample_conditions(info: DayInfo, cfg: ObservationCfg, approaches: list[str], seed: int) -> list[CameraCondition]:
    """Outages, dust and glare episodes for one day (own seed stream, same for every controller)."""
    c = cfg.conditions
    rng = rng_for(seed, info.date, "camera_conditions")
    out: list[CameraCondition] = []
    for _ in range(int(rng.poisson(c.outages.rate_per_day))):
        start = float(rng.uniform(0, 86400))
        dur = float(rng.uniform(*c.outages.duration_s))
        out.append(CameraCondition("outage", (str(rng.choice(approaches)),), start, min(86400.0, start + dur), 0.0))
    for _ in range(int(rng.poisson(c.dust.rate_per_day))):
        start = float(rng.uniform(0, 86400))
        dur = float(rng.uniform(*c.dust.duration_min)) * 60
        out.append(CameraCondition("dust", tuple(approaches), start, min(86400.0, start + dur),
                                   round(float(rng.uniform(*c.dust.detection_factor)), 3)))
    g = c.glare
    for approach, sun_h in ((g.sunrise_approach, info.prayers.sunrise), (g.sunset_approach, info.prayers.maghrib)):
        if rng.random() < g.prob_per_event:
            dur = float(rng.uniform(*g.duration_min)) * 60
            # sunrise glare starts at sunrise; sunset glare ends at sunset
            start = sun_h * 3600 if approach == g.sunrise_approach else sun_h * 3600 - dur
            out.append(CameraCondition("glare", (approach,), start, start + dur,
                                       round(float(rng.uniform(*g.detection_factor)), 3)))
    out.sort(key=lambda x: (x.start_s, x.kind))
    return out


def save_conditions(conds: list[CameraCondition], path: Path) -> None:
    path.write_text(json.dumps([asdict(c) for c in conds], indent=2), encoding="utf-8")


def load_conditions(path: Path) -> list[CameraCondition]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [CameraCondition(**{**r, "approaches": tuple(r["approaches"])}) for r in raw]


# ---------------------------------------------------------------- noise model
class _FlagState:
    __slots__ = ("prev_truth", "suppressed", "false_until")

    def __init__(self) -> None:
        self.prev_truth = False
        self.suppressed = False
        self.false_until = -1.0


class CameraNoiseModel:
    def __init__(self, cfg: ObservationCfg, conditions: list[CameraCondition], rng: np.random.Generator,
                 gap_rng: np.random.Generator | None = None):
        self.cfg = cfg
        self.gap_rng = gap_rng          # virtual detector (camera.gap_detector); own stream
        self._gap_last: dict[str, float] = {}
        self._gap_prev_t: dict[str, float] = {}
        self.n = cfg.noise
        self.zone = cfg.camera.zone_length_m
        self.large = set(cfg.rules.large_vtypes)
        self.conditions = conditions
        self.rng = rng
        self._flags: dict[tuple[str, str], _FlagState] = {}

    # -- conditions
    def camera_down(self, t: float, approach: str) -> bool:
        return any(c.kind == "outage" and c.active(t) and approach in c.approaches for c in self.conditions)

    def detection_factor(self, t: float, approach: str) -> float:
        f = 1.0
        for c in self.conditions:
            if c.kind != "outage" and c.active(t) and approach in c.approaches:
                f *= c.detection_factor
        return f

    def p_detect(self, dist_m: float, factor: float) -> float:
        d = self.n.detection
        frac = min(max(dist_m / self.zone, 0.0), 1.0)
        return (d.p_near + (d.p_far - d.p_near) * frac) * factor

    # -- main entry
    def apply(self, truths: dict[str, LaneTruth], received_s: float) -> IntersectionObservation:
        """Noisy observation of one capture (all lanes share the capture time)."""
        t = next(iter(truths.values())).time_s
        if not self.n.enabled:
            lanes = {k: v.perfect() for k, v in truths.items()}
            if self.cfg.camera.gap_detector:              # error-free virtual detector
                for k, v in truths.items():
                    last = max([self._gap_last.get(k, -np.inf), *v.vd_crossings])
                    self._gap_last[k] = last
                    lanes[k] = replace(lanes[k], gap_s=float(min(self.GAP_CAP_S, t - last)))
            return IntersectionObservation(t, received_s, "sim", lanes)
        rng = self.rng
        approaches = sorted({lt.approach for lt in truths.values()})
        dropped = {a for a in approaches if rng.random() < self.n.frame_dropout_prob}
        lanes = {}
        for lane_id, lt in truths.items():
            flags = self._flag_noise(lt, t)  # keep flag state evolving even while the camera is down
            if lt.approach in dropped or self.camera_down(t, lt.approach):
                lanes[lane_id] = LaneObservation.missing(lane_id, lt.approach, lt.lane_index)
                if self.cfg.camera.gap_detector:
                    self._gap_prev_t[lane_id] = t           # crossings in a lost frame are never seen
            else:
                lanes[lane_id] = self._lane(lt, t, flags)
                if self.cfg.camera.gap_detector:
                    lanes[lane_id] = replace(lanes[lane_id], gap_s=self._gap(lt, t))
        return IntersectionObservation(t, received_s, "sim", lanes)

    GAP_CAP_S = 600.0

    def _gap(self, lt: LaneTruth, t: float) -> float:
        """Seconds since the camera last saw a vehicle on the virtual detector line: each second with a
        vehicle on it is seen with the camera's detection probability at that distance; phantoms at a fixed rate."""
        rng = self.gap_rng
        factor = self.detection_factor(t, lt.approach)
        p = self.p_detect(lt.vd_dist_m, factor)
        last = self._gap_last.get(lt.lane_id, -np.inf)
        for c in lt.vd_crossings:
            if rng.random() < p:
                last = max(last, c)
        prev = self._gap_prev_t.get(lt.lane_id, t - self.cfg.camera.interval_s)
        span = max(0.0, t - prev)
        if self.n.gap_phantom_per_s > 0 and span > 0:
            for _ in range(int(rng.poisson(self.n.gap_phantom_per_s * span))):
                last = max(last, float(rng.uniform(prev, t)))
        self._gap_last[lt.lane_id] = last
        self._gap_prev_t[lt.lane_id] = t
        return float(min(self.GAP_CAP_S, t - last))

    def _lane(self, lt: LaneTruth, t: float, flags: tuple[bool, bool]) -> LaneObservation:
        rng, n = self.rng, self.n
        factor = self.detection_factor(t, lt.approach)
        detected = []
        prev = None
        for v in lt.vehicles:  # front to back
            hidden = False
            if prev is not None and prev.vtype in self.large and \
                    v.dist_m - prev.dist_m <= prev.length_m + n.occlusion.max_gap_m:
                hidden = rng.random() < n.occlusion.p_hidden_behind_large
            seen = (not hidden) and rng.random() < self.p_detect(v.dist_m, factor)
            if seen:
                detected.append(v)
            prev = v
        fp = int(rng.poisson(n.false_positives_per_obs))
        fp_halted = int(rng.binomial(fp, n.false_positive_halted_share)) if fp else 0
        count = len(detected) + fp
        queue = sum(v.speed < lt.halt_speed for v in detected) + fp_halted
        speeds = [max(0.0, v.speed * (1 + rng.normal(0, n.speed_rel_sd))) for v in detected]
        mean_speed = float(np.mean(speeds)) if speeds else None
        p_in = self.p_detect(self.zone, factor) if n.flow_in_recall is None else n.flow_in_recall * factor
        p_out = self.p_detect(0.0, factor) if n.flow_out_recall is None else n.flow_out_recall * factor
        flow_in = int(rng.binomial(lt.flow_in, p_in)) + int(rng.poisson(n.flow_false_per_obs))
        flow_out = int(rng.binomial(lt.flow_out, p_out)) + int(rng.poisson(n.flow_false_per_obs))
        if n.flow_in_phantom_per_vehicle > 0 and lt.flow_in:   # only drawn when set (keeps old streams)
            flow_in += int(rng.poisson(n.flow_in_phantom_per_vehicle * lt.flow_in))
        if n.flow_out_phantom_per_vehicle > 0 and lt.flow_out:
            flow_out += int(rng.poisson(n.flow_out_phantom_per_vehicle * lt.flow_out))

        # confidence: image quality x visible occlusion (computed from detections only)
        behind_large = sum(
            1 for a, b in zip(detected, detected[1:])
            if a.vtype in self.large and b.dist_m - a.dist_m <= a.length_m + n.occlusion.max_gap_m
        )
        occl = n.occlusion.p_hidden_behind_large * behind_large / max(1, len(detected))
        mid = self.p_detect(self.zone / 2, factor)
        conf = float(np.clip(mid * (1 - occl) + rng.normal(0, n.confidence_sd), 0.0, 1.0))
        return LaneObservation(lt.lane_id, lt.approach, lt.lane_index, True, count, queue, mean_speed,
                               flow_in, flow_out, flags[0], flags[1], conf)

    def _flag_noise(self, lt: LaneTruth, t: float) -> tuple[bool, bool]:
        """(lane_blocked, stopped_vehicle) after misses and false alarms."""
        f = self.n.flags
        dt_h = self.cfg.camera.interval_s / 3600
        out = []
        for name, truth in (("blocked", lt.lane_blocked), ("stopped", lt.stopped_vehicle)):
            st = self._flags.setdefault((lt.lane_id, name), _FlagState())
            if truth and not st.prev_truth:
                st.suppressed = self.rng.random() < f.miss_prob
            st.prev_truth = truth
            if not truth and t >= st.false_until and self.rng.random() < f.false_alarm_per_lane_hour * dt_h:
                st.false_until = t + float(self.rng.uniform(*f.false_alarm_duration_s))
            out.append((truth and not st.suppressed) or t < st.false_until)
        return out[0], out[1]
