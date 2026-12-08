"""Forecast features: ONE function used both offline (training) and online (live), so they match.

A forecast is issued at minute m (the start of minute m). It may only use camera data from
minutes < m. Calendar information (time of day, day type, prayer times, the historical profile,
yesterday's counts) is known in advance and may describe the target window.
Target window for horizon h: minutes [m + h - W, m + h), W = window_min, reported in veh/h.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src.common.config import ForecasterCfg
from src.demand.calendar import DayInfo
from src.forecast.data import MINUTES, DayData

CALENDAR = ["tod_sin", "tod_cos", "target_minute", "weekday", "is_weekend", "is_friday", "is_thursday",
            "is_ramadan", "school_day", "min_to_dhuhr", "min_to_maghrib", "min_to_isha"]


def feature_names(cfg: ForecasterCfg) -> list[str]:
    lags = [f"lag_{L}" for L in cfg.lags_min]
    return (["approach"] + lags + ["trend_5", "prof_now_15", "ratio_now_15", "prof_target", "yday_target"]
            + CALENDAR)


def build_profiles(days: list[DayData], calib: float, min_coverage: float) -> dict[str, np.ndarray]:
    """Historical mean camera inflow (veh/min, corrected) per day type and minute. Train days only."""
    by_type: dict[str, list[np.ndarray]] = {}
    for dd in days:
        if dd.info.event is not None:
            continue  # events are not part of "normal" history
        by_type.setdefault(dd.info.day_type, []).append(dd.cam_corrected(calib, min_coverage))
    with warnings.catch_warnings():  # minutes where every day had a camera gap -> NaN, expected
        warnings.simplefilter("ignore", RuntimeWarning)
        return {k: np.nanmean(np.stack(v), axis=0) for k, v in by_type.items()}


def _window_mean(ext: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Mean over rows [start, end) of a (T, A) array ignoring NaN; NaN if no valid minute.
    Returns (len(start), A). Indices are clipped to the array."""
    vals = np.nan_to_num(ext, nan=0.0)
    ok = (~np.isnan(ext)).astype(float)
    cs = np.vstack([np.zeros((1, ext.shape[1])), np.cumsum(vals, axis=0)])
    cn = np.vstack([np.zeros((1, ext.shape[1])), np.cumsum(ok, axis=0)])
    s = np.clip(start, 0, len(ext))
    e = np.clip(end, 0, len(ext))
    tot = cs[e] - cs[s]
    cnt = cn[e] - cn[s]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(cnt > 0, tot / cnt, np.nan)


def feature_frame(cam_today: np.ndarray, cam_prev: np.ndarray | None, profile: np.ndarray,
                  info: DayInfo, minutes: np.ndarray, h: int, cfg: ForecasterCfg) -> pd.DataFrame:
    """Features for issue minutes `minutes` and horizon h. Camera arrays are corrected veh/min
    with NaN for missing minutes; only rows < m of cam_today are read for issue minute m."""
    A = cam_today.shape[1]
    W = cfg.window_min
    prev = cam_prev if cam_prev is not None else np.full_like(cam_today, np.nan)
    ext = np.vstack([prev, cam_today])
    end = MINUTES + minutes                     # exclusive end: data strictly before minute m
    cols: dict[str, np.ndarray] = {}
    for L in cfg.lags_min:
        cols[f"lag_{L}"] = _window_mean(ext, end - L, end) * 60
    # last 5 min minus the 5 min before: is inflow rising or falling right now?
    cols["trend_5"] = (_window_mean(ext, end - 5, end) - _window_mean(ext, end - 10, end - 5)) * 60
    t0, t1 = minutes + h - W, minutes + h       # target window
    prof_ext = np.vstack([profile, profile])    # wrap for the "now" window at day start
    cols["prof_now_15"] = _window_mean(prof_ext, MINUTES + minutes - 15, MINUTES + minutes) * 60
    with np.errstate(divide="ignore", invalid="ignore"):
        lag15 = _window_mean(ext, end - 15, end) * 60
        cols["ratio_now_15"] = np.where(cols["prof_now_15"] > 1, lag15 / cols["prof_now_15"], np.nan)
    cols["prof_target"] = _window_mean(profile, t0, t1) * 60
    cols["yday_target"] = _window_mean(prev, t0, t1) * 60

    center = minutes + h - W / 2
    p = info.prayers
    cal = {
        "tod_sin": np.sin(2 * np.pi * center / MINUTES), "tod_cos": np.cos(2 * np.pi * center / MINUTES),
        "target_minute": center.astype(float), "weekday": np.full(len(minutes), info.date.weekday(), float),
        "is_weekend": np.full(len(minutes), float(info.is_weekend)),
        "is_friday": np.full(len(minutes), float(info.is_friday)),
        "is_thursday": np.full(len(minutes), float(info.is_thursday)),
        "is_ramadan": np.full(len(minutes), float(info.is_ramadan)),
        "school_day": np.full(len(minutes), float(info.school_day)),
        "min_to_dhuhr": center - p.dhuhr * 60, "min_to_maghrib": center - p.maghrib * 60,
        "min_to_isha": center - p.isha * 60,
    }
    frames = []
    for a in range(A):
        d = {"approach": np.full(len(minutes), a, float)}
        d.update({k: v[:, a] for k, v in cols.items()})
        d.update(cal)
        frames.append(pd.DataFrame(d))
    df = pd.concat(frames, ignore_index=True)
    df.insert(0, "issue_minute", np.tile(minutes, A))
    return df


def target(truth: np.ndarray, minutes: np.ndarray, h: int, window_min: int) -> np.ndarray:
    """True inflow (veh/h) over the target window, stacked per approach like feature_frame rows."""
    t0, t1 = minutes + h - window_min, minutes + h
    m = _window_mean(truth, t0, t1) * 60
    return np.concatenate([m[:, a] for a in range(truth.shape[1])])


def issue_minutes(h: int, cfg: ForecasterCfg) -> np.ndarray:
    """All issue minutes of a day whose target window ends inside the day."""
    return np.arange(0, MINUTES - h + 1, cfg.issue_every_min)
