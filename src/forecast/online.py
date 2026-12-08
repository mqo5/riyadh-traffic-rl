"""ForecastPipeline: live forecaster + trust gate driven by IntersectionObservations.

Feed it every observation (every 5 s). When a minute completes it:
  1. stores that minute's camera inflow per approach (valid frames only) and coverage,
  2. checks the 5-min forecast made 5 minutes ago against the camera window that just ended
     (trust gate update),
  3. issues new forecasts for every horizon, using exactly the offline feature function.
Phase 4 reads `state` (forecasts + trust) for the RL observation and the decision log.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src.common.config import TrustCfg
from src.demand.calendar import DayInfo
from src.forecast.data import MINUTES
from src.forecast.features import feature_frame
from src.forecast.model import InflowForecaster
from src.forecast.trust import TrustGate, TrustState
from src.observation.base import IntersectionObservation


@dataclass(frozen=True)
class ForecastState:
    minute: int                                   # issue minute (forecasts use data < minute)
    forecasts: dict[str, dict[int, float]]        # approach -> horizon (min) -> veh/h
    trust: TrustState

    def to_dict(self) -> dict:
        return {"minute": self.minute, "forecasts": self.forecasts, "trust": self.trust.to_dict()}


class ForecastPipeline:
    def __init__(self, forecaster: InflowForecaster, trust_cfg: TrustCfg, phi: float, info: DayInfo,
                 approaches: list[str], lanes_per_approach: int, interval_s: int,
                 prev_day_cam: np.ndarray | None = None):
        self.f = forecaster
        self.cfg = forecaster.cfg
        self.info = info
        self.approaches = list(approaches)
        self.expected_frames = lanes_per_approach * (60 // interval_s)
        self.gate = TrustGate(trust_cfg, approaches, phi)
        A = len(approaches)
        self.raw = np.zeros((MINUTES, A))
        self.frames = np.zeros((MINUTES, A))
        self.flag_s = np.zeros((MINUTES, A))   # seconds of incident flag per approach and minute
        self.full_frames = np.zeros((MINUTES, A))  # frames in which some lane's queue filled the zone
        self.any_frames = np.zeros((MINUTES, A))   # frames with at least one valid lane
        self.interval_s = interval_s
        self.trust_cfg = trust_cfg
        self.seen = np.zeros(MINUTES, dtype=bool)
        self.prev = prev_day_cam
        self.profile = forecaster.profiles[info.day_type]
        self.history: dict[int, dict[int, np.ndarray]] = {}   # issue minute -> horizon -> (A,)
        self.state: ForecastState | None = None
        self._minute: int | None = None
        self._last_time: float | None = None

    # -- data
    def prefill(self, cam_corrected: np.ndarray, until_minute: int) -> None:
        """Seed minutes before `until_minute` with recorded (corrected) camera counts, e.g. when an
        RL episode starts mid-day. Missing minutes (NaN) stay missing."""
        k = max(0, min(until_minute, MINUTES))
        ok = np.isfinite(cam_corrected[:k])
        self.raw[:k] = np.where(ok, cam_corrected[:k] * self.f.calib * 1.0, 0.0)
        self.frames[:k] = np.where(ok, self.expected_frames, 0.0)
        self.seen[:k] = True

    def cam_corrected(self) -> np.ndarray:
        cov = self.frames / self.expected_frames
        with np.errstate(divide="ignore", invalid="ignore"):
            c = self.raw / cov / self.f.calib
        c[(cov < self.cfg.min_coverage) | ~self.seen[:, None]] = np.nan
        return c

    def observe(self, obs: IntersectionObservation) -> ForecastState | None:
        """Ingest one observation; returns a new ForecastState when a minute boundary passes."""
        if self._last_time is not None and obs.time_s <= self._last_time:
            return None  # same frame delivered again
        self._last_time = obs.time_s
        m = int(obs.time_s // 60)
        new_state = None
        if self._minute is not None and m > self._minute:
            new_state = self._close_minutes(m)
        self._minute = m
        if m >= MINUTES:
            return new_state
        self.seen[m] = True
        for k, a in enumerate(self.approaches):
            for lo in obs.by_approach(a):
                if lo.valid:
                    self.raw[m, k] += lo.flow_in
                    self.frames[m, k] += 1
            if any(lo.valid and (lo.lane_blocked or lo.stopped_vehicle) for lo in obs.by_approach(a)):
                self.flag_s[m, k] += self.interval_s
            lanes = [lo for lo in obs.by_approach(a) if lo.valid]
            if lanes:
                self.any_frames[m, k] += 1
                if any(lo.queue_length >= self.trust_cfg.saturation_queue_per_lane for lo in lanes):
                    self.full_frames[m, k] += 1
        return new_state

    # -- minute boundary
    def _close_minutes(self, m: int) -> ForecastState:
        """All minutes < m are complete: update trust, issue forecasts at minute m."""
        W = self.cfg.window_min
        cam = self.cam_corrected()
        A = len(self.approaches)
        # trust: forecast issued at m - W for window [m - W, m) vs camera over that window
        past = self.history.get(m - W, {}).get(W)
        observed, forecast, incident, saturated = {}, {}, {}, {}
        for k, a in enumerate(self.approaches):
            win = cam[max(0, m - W):m, k]
            cov = self.frames[max(0, m - W):m, k].sum() / (self.expected_frames * W)
            observed[a] = float(np.nanmean(win) * 60) if cov >= self.cfg.min_coverage and np.isfinite(win).any() \
                else math.nan
            forecast[a] = float(past[k]) if past is not None else math.nan
            # debounced: a lane flag must persist for incident_min_flagged_s within the last minute
            incident[a] = bool(m >= 1 and self.flag_s[m - 1, k] >= self.trust_cfg.incident_min_flagged_s)
            n = self.any_frames[m - 1, k] if m >= 1 else 0
            saturated[a] = bool(n > 0 and self.full_frames[m - 1, k] / n >= self.trust_cfg.saturation_frame_share)
        trust = self.gate.update(m, forecast, observed, incident, saturated)
        # forecasts at issue minute m
        fc: dict[int, np.ndarray] = {}
        for h in self.cfg.horizons_min:
            if m + h > MINUTES:
                fc[h] = np.full(A, math.nan)
                continue
            X = feature_frame(cam, self.prev, self.profile, self.info, np.array([m]), h, self.cfg)
            fc[h] = self.f.predict(X, h)
        self.history[m] = fc
        self.state = ForecastState(m, {a: {h: float(fc[h][k]) for h in fc} for k, a in enumerate(self.approaches)},
                                   trust)
        return self.state
