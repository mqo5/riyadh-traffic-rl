"""Forecast ablation (Phase 5b): does the agent's use of the forecast change its results?

The trained agent runs whole days exactly as in Phase 5, except that the FORECAST inputs it sees are
replaced (the reward, action space and ObservationSource are untouched; the trust gate still checks
the real forecast, so trust, modes and fallback are as in Phase 5):

  profile   the historical mean for this day type and target window (the Phase 3 "profile"
            baseline, built from TRAIN days only): keeps the usual daily pattern, removes all
            information about today (in-distribution values)
  constant  one value per approach and horizon for the whole day (median of the profile over all day
            types and minutes): removes all forecast information; values the agent may never have
            seen at that time of day (out of distribution), so read it next to "profile"

The state vector is changed in place before the agent acts, so the decision log records exactly what
the agent saw.
"""
from __future__ import annotations

import math
from typing import Literal

import numpy as np

from src.forecast.features import _window_mean

MINUTES = 1440
Mode = Literal["profile", "constant"]


def profile_forecast(profile: np.ndarray, minute: int, horizons: list[int], window_min: int) -> dict[int, np.ndarray]:
    """Profile forecast (veh/h per approach) issued at `minute`, per horizon; NaN past the day end."""
    out = {}
    for h in horizons:
        if minute + h > MINUTES:
            out[h] = np.full(profile.shape[1], math.nan)
            continue
        out[h] = _window_mean(profile, np.array([minute + h - window_min]), np.array([minute + h]))[0] * 60
    return out


def constant_forecast(profiles: dict[str, np.ndarray], horizons: list[int], window_min: int) -> dict[int, np.ndarray]:
    """Median over all day types and issue minutes of the profile forecast, per approach and horizon."""
    out = {}
    for h in horizons:
        vals = np.vstack([np.vstack([profile_forecast(p, m, [h], window_min)[h] for m in range(MINUTES - h)])
                          for p in profiles.values()])
        out[h] = np.nanmedian(vals, axis=0)
    return out


class ForecastAblation:
    def __init__(self, mode: Mode, names: list[str], approaches: list[str], horizons: list[int],
                 window_min: int, norm_vph: float, profiles: dict[str, np.ndarray], day_type: str):
        if mode not in ("profile", "constant"):
            raise ValueError(f"unknown ablation mode {mode!r}")
        self.mode = mode
        self.horizons = list(horizons)
        self.window = window_min
        self.norm = norm_vph
        self.profile = profiles[day_type]
        self.const = constant_forecast(profiles, self.horizons, window_min) if mode == "constant" else None
        self.idx = {(a, h): names.index(f"forecast.{a}.h{h}") for a in approaches for h in self.horizons}
        self.k = {a: k for k, a in enumerate(approaches)}

    def values(self, t: float) -> dict[int, np.ndarray]:
        """Forecast (veh/h) the agent sees at simulation time t."""
        if self.mode == "constant":
            return self.const
        return profile_forecast(self.profile, int(t // 60), self.horizons, self.window)

    def apply(self, vec: np.ndarray, t: float) -> None:
        """Overwrite the forecast inputs of the state vector in place (same scaling as StateBuilder)."""
        fc = self.values(t)
        for (a, h), i in self.idx.items():
            x = fc[h][self.k[a]]
            vec[i] = 0.0 if math.isnan(x) else x / self.norm
