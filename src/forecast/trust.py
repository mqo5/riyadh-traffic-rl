"""Trust gate: how far to believe the forecast right now, per approach.

Every minute, for each approach, the 5-min forecast made 5 minutes ago is compared with what the
camera measured in that window (corrected). The residual is scaled like Poisson count noise:
    z = (observed - forecast) / (phi * sqrt(12 * max(forecast, min_scale)))     [veh/h units]
phi is fitted on train days so that |z| is ~0.67 at the median for a working forecast.

  score   = mean |z| over the last `residual_window_min` checks
  target  = 1 below score_full_trust, 0 above score_zero_trust, linear in between
            capped at incident_trust_cap while a lane of the approach reports lane_blocked /
            stopped_vehicle (or did within incident_hold_min)
  trust   drops to target immediately, rises towards it by at most recovery_per_min per minute
  zone saturated (queue beyond the camera zone) for saturation_min_minutes -> camera inflow is only
            a lower bound on demand, the forecast can't be verified: target capped at saturation_trust_cap
  camera missing for the window -> no new evidence: trust is held (unless a cap applies)
  anomaly = score >= anomaly_score for anomaly_min_minutes consecutive checks, an incident flag, or
            saturation lasting anomaly_min_minutes
Every update returns the numbers it used, so explanations can be built from logged values only.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass

import numpy as np

from src.common.config import TrustCfg

REASONS = ("warming_up", "normal", "large_residuals", "incident_flag", "zone_saturated", "camera_missing",
           "recovering")


@dataclass(frozen=True)
class ApproachTrust:
    approach: str
    trust: float
    target: float
    score: float              # mean |z| over the window (NaN until the first check)
    z: float                  # this minute's residual z (NaN if not checked)
    forecast_vph: float       # forecast for the window just finished (NaN if none)
    observed_vph: float       # camera inflow for that window, corrected (NaN if camera missing)
    anomaly: bool
    incident_flag: bool
    saturated_min: int        # consecutive minutes the camera zone has been saturated
    verified: bool            # a residual check happened this minute
    reason: str


@dataclass(frozen=True)
class TrustState:
    minute: int
    approaches: dict[str, ApproachTrust]

    @property
    def overall(self) -> float:
        return min(a.trust for a in self.approaches.values())

    @property
    def anomaly(self) -> bool:
        return any(a.anomaly for a in self.approaches.values())

    def to_dict(self) -> dict:
        return {"minute": self.minute, "overall": self.overall, "anomaly": self.anomaly,
                "approaches": {k: asdict(v) for k, v in self.approaches.items()}}


def residual_scale(forecast_vph: np.ndarray | float, phi: float, min_scale: float) -> np.ndarray:
    return phi * np.sqrt(12.0 * np.maximum(forecast_vph, min_scale))


def fit_phi(forecast_vph: np.ndarray, observed_vph: np.ndarray, min_scale: float) -> float:
    """Robust dispersion so that median |z| = 0.6745 (as for a standard normal)."""
    ok = ~(np.isnan(forecast_vph) | np.isnan(observed_vph))
    r = np.abs(observed_vph[ok] - forecast_vph[ok]) / np.sqrt(12.0 * np.maximum(forecast_vph[ok], min_scale))
    return float(np.median(r) / 0.6745)


def target_from_score(score: float, cfg: TrustCfg) -> float:
    if math.isnan(score):
        return 1.0
    x = (score - cfg.score_full_trust) / (cfg.score_zero_trust - cfg.score_full_trust)
    return float(np.clip(1.0 - x, 0.0, 1.0))


class _State:
    def __init__(self, n: int):
        self.res: deque[float] = deque(maxlen=n)
        self.trust = 1.0
        self.over = 0
        self.last_flag = -10**9
        self.sat = 0


class TrustGate:
    def __init__(self, cfg: TrustCfg, approaches: list[str], phi: float):
        self.cfg = cfg
        self.approaches = list(approaches)
        self.phi = phi
        self._s = {a: _State(cfg.residual_window_min) for a in self.approaches}

    def update(self, minute: int, forecast: dict[str, float], observed: dict[str, float],
               incident: dict[str, bool], saturated: dict[str, bool] | None = None) -> TrustState:
        """forecast/observed: veh/h for the window that just ended (NaN when unavailable).
        saturated: the approach's camera zone was full during the last minute."""
        saturated = saturated or {}
        c = self.cfg
        out = {}
        for a in self.approaches:
            st = self._s[a]
            fc, ob = forecast.get(a, math.nan), observed.get(a, math.nan)
            if incident.get(a, False):
                st.last_flag = minute
            flag = minute - st.last_flag <= c.incident_hold_min
            st.sat = st.sat + 1 if saturated.get(a, False) else 0
            sat = st.sat >= c.saturation_min_minutes
            verified = not (math.isnan(fc) or math.isnan(ob))
            z = math.nan
            if verified:
                z = float((ob - fc) / residual_scale(fc, self.phi, c.min_scale_vph))
                st.res.append(abs(z))
            score = float(np.mean(st.res)) if st.res else math.nan
            target = target_from_score(score, c)
            if flag:
                target = min(target, c.incident_trust_cap)
            if sat:
                target = min(target, c.saturation_trust_cap)
            if verified or flag or sat:
                st.trust = target if target < st.trust else min(target, st.trust + c.recovery_per_min)
            if verified:
                st.over = st.over + 1 if score >= c.anomaly_score else 0
            anomaly = flag or st.over >= c.anomaly_min_minutes or st.sat >= c.anomaly_min_minutes
            if flag:
                reason = "incident_flag"
            elif sat:
                reason = "zone_saturated"
            elif not st.res:
                reason = "warming_up"
            elif not verified:
                reason = "camera_missing"
            elif target < 1.0:
                reason = "large_residuals"
            elif st.trust < target:
                reason = "recovering"
            else:
                reason = "normal"
            out[a] = ApproachTrust(a, round(st.trust, 4), round(target, 4), score, z, fc, ob, anomaly, flag,
                                   st.sat, verified, reason)
        return TrustState(minute, out)
