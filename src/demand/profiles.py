"""Layered, noise-free demand rate function (expected veh/h per approach).

rate(t, a) = peak_vph[a] * level(t) * directional_bias(t, a) * event(t, a)

level(t) = base hourly profile of the day type, plus/times overlays:
  school bumps, Thursday evening, Friday Jumu'ah, Ramadan (pre-iftar, iftar, late night,
  lighter weekend daytime), optional daily-prayer dips (weight 0 by default).
Every window fades in/out linearly over `ramp_min`, so there are no hard steps.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common.config import DemandCfg
from src.demand.calendar import DayInfo


def interval_starts_h(cfg: DemandCfg) -> np.ndarray:
    """Start of each noise/rate interval in hours (e.g. 0, 1/12, ... for 5-min intervals)."""
    step = cfg.noise.interval_min / 60.0
    return np.arange(0, 24, step)


def interval_centers_h(cfg: DemandCfg) -> np.ndarray:
    return interval_starts_h(cfg) + cfg.noise.interval_min / 120.0


def window(t: np.ndarray, start_h: float, end_h: float, ramp_h: float) -> np.ndarray:
    """Trapezoid in [0, 1]: 1 inside [start, end], linear ramps of width ramp_h centred on the edges."""
    if end_h <= start_h:
        return np.zeros_like(t)
    half = min(ramp_h / 2.0, (end_h - start_h) / 2.0)
    if half <= 0:
        return ((t >= start_h) & (t < end_h)).astype(float)
    up = np.clip((t - (start_h - half)) / (2 * half), 0, 1)
    down = np.clip(((end_h + half) - t) / (2 * half), 0, 1)
    return np.minimum(up, down)


def _scale(level: np.ndarray, w: np.ndarray, factor: float) -> np.ndarray:
    return level * (1.0 + (factor - 1.0) * w)


def base_profile(hourly: list[float], t: np.ndarray) -> np.ndarray:
    """Periodic linear interpolation of 24 hourly values placed at hour centres."""
    xs = np.arange(24) + 0.5
    xs_ext = np.concatenate([xs - 24, xs, xs + 24])
    ys_ext = np.tile(np.asarray(hourly, float), 3)
    return np.interp(t, xs_ext, ys_ext)


def level_profile(info: DayInfo, cfg: DemandCfg, t: np.ndarray) -> np.ndarray:
    """Approach-independent demand level at times t (hours)."""
    ov = cfg.overlays
    ramp = ov.ramp_min / 60.0
    p = info.prayers
    level = base_profile(cfg.profiles[info.day_type], t)

    if info.school_day:
        windows = ov.school.ramadan if info.is_ramadan else ov.school.regular
        for w in windows:
            level = level + w.add * window(t, w.start_h, w.end_h, ramp)

    if info.is_thursday and not info.is_ramadan:
        te = ov.thursday_evening
        level = _scale(level, window(t, te.start_h, te.end_h, ramp), te.factor)

    if info.is_ramadan:
        r = ov.ramadan
        if info.is_weekend:
            level = _scale(level, window(t, 8.0, 17.0, ramp), r.weekend_day_factor)
        level = _scale(
            level,
            window(t, p.maghrib - r.pre_iftar_start_min / 60, p.maghrib - r.pre_iftar_end_min / 60, ramp),
            r.pre_iftar_factor,
        )
        level = _scale(level, window(t, p.maghrib, p.maghrib + r.iftar_dip_min / 60, ramp), r.iftar_factor)
        late = window(t, p.isha + r.late_night_start_after_isha_min / 60, 24.0 + ramp, ramp)
        late = np.maximum(late, window(t, -ramp, r.late_night_end_h, ramp))
        level = _scale(level, late, r.late_night_factor)

    if info.is_friday:
        j = ov.jumuah
        level = _scale(level, window(t, p.dhuhr - j.pre_min / 60, p.dhuhr + j.post_min / 60, ramp), j.factor)
        rb0 = p.dhuhr + j.post_min / 60
        level = _scale(level, window(t, rb0, rb0 + j.rebound_min / 60, ramp), j.rebound_factor)

    dp = ov.daily_prayer
    if dp.weight > 0:
        for name, h in p.as_dict().items():
            if name == "sunrise" or (name == "dhuhr" and info.is_friday):
                continue
            level = _scale(level, window(t, h, h + dp.duration_min / 60, ramp), 1 - dp.weight * dp.dip_depth)

    if cfg.peak_boost is not None:  # heavy-demand scenario: scale only the busy part of the day
        pb = cfg.peak_boost
        ramp = np.clip((level - pb.threshold) / (1.0 - pb.threshold), 0.0, 1.0)
        level = level * (1.0 + (pb.factor - 1.0) * ramp)
    return np.maximum(level, 0.0)


def approach_multiplier(info: DayInfo, cfg: DemandCfg, t: np.ndarray, approach: str) -> np.ndarray:
    """Per-approach factor: tidal commute bias (weekdays) and event windows."""
    ramp = cfg.overlays.ramp_min / 60.0
    m = np.ones_like(t)
    if not info.is_weekend:
        for w in cfg.directional_bias:
            m = _scale(m, window(t, w.start_h, w.end_h, ramp), w.multipliers.get(approach, 1.0))
    if info.event is not None:
        for w in info.event.windows:
            m = _scale(m, window(t, w.start_h, w.end_h, ramp), w.multipliers.get(approach, 1.0))
    return m


def expected_rates(info: DayInfo, cfg: DemandCfg) -> pd.DataFrame:
    """Noise-free expected inflow (veh/h) per approach for each interval of the day."""
    t = interval_centers_h(cfg)
    level = level_profile(info, cfg, t)
    data = {"interval_start_s": (interval_starts_h(cfg) * 3600).round().astype(int)}
    for a, ad in cfg.approaches.items():
        data[a] = ad.peak_vph * level * approach_multiplier(info, cfg, t, a)
    return pd.DataFrame(data)


def peak_onsets(info: DayInfo, cfg: DemandCfg, frac: float = 0.7, smooth_min: int = 30,
                min_gap_h: float = 2.0) -> list[float]:
    """Start times (hours) of the day's recurring peaks: upward crossings of `frac` x the day's
    maximum total expected inflow (30-min smoothed). Used for the peak-onset evaluation window."""
    r = expected_rates(info, cfg)
    total = r[list(cfg.approaches)].sum(axis=1).to_numpy()
    k = max(1, smooth_min // cfg.noise.interval_min)
    sm = np.convolve(np.concatenate([total[-k:], total, total[:k]]), np.ones(k) / k, mode="same")[k:-k]
    thr = frac * sm.max()
    hours = r["interval_start_s"].to_numpy() / 3600
    ups = [hours[i] for i in range(1, len(sm)) if sm[i - 1] < thr <= sm[i]]
    out: list[float] = []
    for h in ups:
        if not out or h - out[-1] >= min_gap_h:
            out.append(float(h))
    return out
