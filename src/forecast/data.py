"""Per-minute inflow data for the forecaster.

truth   true arrivals per approach and minute: every vehicle in routes.rou.xml plus the surge
        vehicles of incidents.json (surges are real traffic the forecaster cannot know about).
camera  what the simulated camera measured: sum of flow_in over the approach's lanes per minute,
        with coverage = share of expected lane-frames that were valid. Missing frames lose their
        counts, so the corrected value scales by coverage and divides by the calibration factor
        (camera/true ratio learned on train days, ~0.88 because far vehicles are missed).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config import ExperimentCfg
from src.demand.calendar import DayInfo, day_info
from src.demand.generator import ROUTES_FILE
from src.demand.incidents import INCIDENTS_FILE, Incident, load_schedule

MINUTES = 1440
_VEH_RE = re.compile(r'<vehicle id="[^"]*" depart="([0-9.]+)" route="r_([A-Z])_')
OBS_FILE = "observations.csv.gz"


@dataclass
class DayData:
    date: date
    info: DayInfo
    approaches: list[str]
    truth: np.ndarray                     # (1440, A) true arrivals per minute
    cam_raw: np.ndarray                   # (1440, A) camera flow_in per minute (valid frames only)
    coverage: np.ndarray                  # (1440, A) valid lane-frames / expected lane-frames
    incidents: list[Incident] = field(default_factory=list)

    def cam_corrected(self, calib: float, min_coverage: float) -> np.ndarray:
        """Coverage- and bias-corrected camera counts per minute; NaN where coverage is too low."""
        with np.errstate(divide="ignore", invalid="ignore"):
            c = self.cam_raw / self.coverage / calib
        c[self.coverage < min_coverage] = np.nan
        return c


def true_arrivals(day_dir: Path, approaches: list[str]) -> np.ndarray:
    """Vehicles per approach per minute from the route file and surge vehicles."""
    idx = {a: i for i, a in enumerate(approaches)}
    out = np.zeros((MINUTES, len(approaches)))
    text = (day_dir / ROUTES_FILE).read_text(encoding="utf-8")
    for dep, a in _VEH_RE.findall(text):
        m = int(float(dep) // 60)
        if m < MINUTES:
            out[m, idx[a]] += 1
    for c in load_schedule(day_dir / INCIDENTS_FILE):
        for v in c.vehicles:
            m = int(v.depart // 60)
            if m < MINUTES:
                out[m, idx[c.approach]] += 1
    return out


def camera_minutes(obs_csv: Path, approaches: list[str], lanes_per_approach: int,
                   interval_s: int) -> tuple[np.ndarray, np.ndarray]:
    """(camera flow_in per minute, coverage) per approach from a recorded observation log."""
    df = pd.read_csv(obs_csv, usecols=["time_s", "approach", "valid", "flow_in"])
    df["minute"] = (df["time_s"] // 60).astype(int)
    df = df[df["minute"] < MINUTES]
    valid = df[df["valid"]]
    raw = valid.groupby(["minute", "approach"])["flow_in"].sum().unstack(fill_value=0)
    frames = valid.groupby(["minute", "approach"]).size().unstack(fill_value=0)
    raw = raw.reindex(index=range(MINUTES), columns=approaches, fill_value=0).to_numpy(float)
    frames = frames.reindex(index=range(MINUTES), columns=approaches, fill_value=0).to_numpy(float)
    expected = lanes_per_approach * (60 // interval_s)
    return raw, frames / expected


def load_day(cfg: ExperimentCfg, d: date) -> DayData:
    approaches = list(cfg.intersection.approaches)
    day_dir = cfg.abs_path(cfg.paths.days_dir) / d.isoformat()
    obs = cfg.abs_path(cfg.forecast.camera_logs_dir) / d.isoformat() / OBS_FILE
    if not obs.exists():
        raise FileNotFoundError(f"no camera log for {d}: run scripts/eval_observation.py for that day")
    raw, cov = camera_minutes(obs, approaches, cfg.intersection.in_lanes, cfg.observation.camera.interval_s)
    return DayData(d, day_info(d, cfg.demand), approaches, true_arrivals(day_dir, approaches), raw, cov,
                   load_schedule(day_dir / INCIDENTS_FILE))


def load_days(cfg: ExperimentCfg, dates: list[date], cache_dir: Path | None = None) -> dict[date, DayData]:
    """Load several days, caching the arrays (npz) because parsing camera logs is slow."""
    out = {}
    for d in dates:
        cache = cache_dir / f"{d.isoformat()}.npz" if cache_dir else None
        obs = cfg.abs_path(cfg.forecast.camera_logs_dir) / d.isoformat() / OBS_FILE
        fresh = cache is not None and cache.exists() and (not obs.exists() or cache.stat().st_mtime >= obs.stat().st_mtime)
        if fresh:
            z = np.load(cache)
            day_dir = cfg.abs_path(cfg.paths.days_dir) / d.isoformat()
            out[d] = DayData(d, day_info(d, cfg.demand), list(cfg.intersection.approaches), z["truth"],
                             z["cam_raw"], z["coverage"], load_schedule(day_dir / INCIDENTS_FILE))
            continue
        dd = load_day(cfg, d)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, truth=dd.truth, cam_raw=dd.cam_raw, coverage=dd.coverage)
        out[d] = dd
    return out


def previous_day(days: dict[date, DayData], d: date) -> DayData | None:
    return days.get(d - timedelta(days=1))


def calibration_factor(days: list[DayData], min_coverage: float) -> float:
    """camera/true inflow ratio over well-covered minutes (train days only)."""
    cam, tru = 0.0, 0.0
    for dd in days:
        ok = dd.coverage >= min_coverage
        with np.errstate(divide="ignore", invalid="ignore"):
            cam += float(np.nansum(np.where(ok, dd.cam_raw / dd.coverage, 0.0)))
        tru += float(dd.truth[ok].sum())
    return cam / tru
