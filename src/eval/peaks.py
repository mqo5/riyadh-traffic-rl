"""Peak-onset metrics: does acting BEFORE recurring congestion help? (owner's core hypothesis)

Onsets come from the demand profile (src/demand/profiles.peak_onsets: upward crossing of 70% of
the day's peak expected inflow). The window is [onset - 30 min, onset + 30 min].
  onset_avg_queue_veh   time-mean total queue over all approaches in the windows (step log)
  onset_avg_wait_s      mean waiting time of trips that departed inside the windows (tripinfo)
  onset_max_wait_s      longest single-vehicle wait seen in the windows (fairness)
Computed from saved logs, so it works for every controller run (baselines and RL alike).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config import DemandCfg
from src.demand.calendar import DayInfo
from src.demand.profiles import peak_onsets

BEFORE_MIN, AFTER_MIN = 30, 30


def onset_windows(info: DayInfo, demand: DemandCfg) -> list[tuple[float, float]]:
    return [(h * 3600 - BEFORE_MIN * 60, h * 3600 + AFTER_MIN * 60) for h in peak_onsets(info, demand)]


def peak_metrics(steps: pd.DataFrame, trips: pd.DataFrame, windows: list[tuple[float, float]]) -> dict:
    if not windows:
        return {"onset_n": 0}
    in_s = np.zeros(len(steps), bool)
    in_t = np.zeros(len(trips), bool)
    for a, b in windows:
        in_s |= steps["time_s"].between(a, b).to_numpy()
        in_t |= trips["depart"].between(a, b).to_numpy()
    q = steps[in_s].groupby("time_s")["queue_veh"].sum()
    fin = trips[in_t & (trips["arrival"] >= 0).to_numpy()]
    return {
        "onset_n": len(windows),
        "onset_avg_queue_veh": float(q.mean()) if len(q) else np.nan,
        "onset_avg_wait_s": float(fin["waiting_time"].mean()) if len(fin) else np.nan,
        "onset_max_wait_s": float(steps[in_s]["max_wait_s"].max()) if in_s.any() else np.nan,
    }


def run_peak_metrics(run_day_dir: Path, info: DayInfo, demand: DemandCfg) -> dict:
    steps = pd.read_csv(run_day_dir / "steps.csv.gz", usecols=["time_s", "queue_veh", "max_wait_s"])
    trips = pd.read_csv(run_day_dir / "trips.csv.gz", usecols=["depart", "arrival", "waiting_time"])
    return peak_metrics(steps, trips, onset_windows(info, demand))
