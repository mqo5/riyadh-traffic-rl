"""Day-level metrics from the step log and SUMO tripinfo. Definitions (used by every comparison):

avg_wait_s          mean tripinfo waitingTime (s spent at speed < 0.1 m/s) over finished trips
avg_time_loss_s     mean tripinfo timeLoss (delay vs free-flow) over finished trips
avg_depart_delay_s  mean insertion delay (time a vehicle could not enter because of spillback)
avg_queue_veh       time-mean of total queued vehicles over all approaches (step log)
throughput_veh      vehicles that crossed the stop line during the day
max_wait_<A>_s      max accumulated wait of any single vehicle on approach A (fairness)
recovery_s          per incident: time after the incident ends until the affected approach's
                    5-min rolling mean queue returns to <= 1.1 x (10-min pre-incident mean) + 1 vehicle;
                    NaN if not within 1 h
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from src.demand.incidents import Incident
from src.eval.step_logger import approach_of_vehicle

RECOVERY_BASELINE_S = 600
RECOVERY_SMOOTH_S = 300  # >= 2 signal cycles, so in-cycle queue swings are averaged out
RECOVERY_HORIZON_S = 3600
INCIDENT_COLUMNS = ["incident_id", "type", "approach", "lane", "start_s", "end_s", "effective_start_s",
                    "peak_queue_veh", "recovery_s"]


def read_tripinfo(path: Path) -> pd.DataFrame:
    """Compact per-vehicle table from SUMO tripinfo XML (blockers excluded)."""
    rows = []
    for _, el in ET.iterparse(path, events=("end",)):
        if el.tag != "tripinfo":
            continue
        vid = el.get("id")
        if not vid.startswith("blk_"):
            rows.append((
                vid,
                approach_of_vehicle(vid),   # from the id: independent of the edge naming of the layout
                el.get("vType"),
                float(el.get("depart")),
                float(el.get("arrival")),
                float(el.get("waitingTime")),
                float(el.get("timeLoss")),
                float(el.get("departDelay")),
                vid.startswith("srg_"),
            ))
        el.clear()
    return pd.DataFrame(rows, columns=["id", "approach", "vtype", "depart", "arrival", "waiting_time",
                                       "time_loss", "depart_delay", "surge"])


def recovery_time(steps: pd.DataFrame, inc: Incident, interval_s: int) -> float:
    q = steps[steps["approach"] == inc.approach].set_index("time_s")["queue_veh"].sort_index()
    pre = q[(q.index >= inc.start_s - RECOVERY_BASELINE_S) & (q.index < inc.start_s)]
    if pre.empty:
        return math.nan
    target = 1.1 * pre.mean() + 1.0
    win = max(1, RECOVERY_SMOOTH_S // interval_s)
    smooth = q.rolling(win, min_periods=1).mean()
    after = smooth[(smooth.index >= inc.end_s) & (smooth.index <= inc.end_s + RECOVERY_HORIZON_S)]
    ok = after[after <= target]
    return float(ok.index[0] - inc.end_s) if not ok.empty else math.nan


def summarize(steps: pd.DataFrame, trips: pd.DataFrame, incidents: list[Incident],
              interval_s: int, approaches: list[str],
              effective_start: dict[str, float] | None = None) -> tuple[dict, pd.DataFrame]:
    """Return (day summary dict, per-incident table)."""
    finished = trips[trips["arrival"] >= 0]
    total_q = steps.groupby("time_s")["queue_veh"].sum()
    s: dict[str, float] = {
        "n_trips": int(len(finished)),
        "n_unfinished": int((trips["arrival"] < 0).sum()),
        "avg_wait_s": float(finished["waiting_time"].mean()),
        "p95_wait_s": float(finished["waiting_time"].quantile(0.95)),
        "avg_time_loss_s": float(finished["time_loss"].mean()),
        "avg_depart_delay_s": float(finished["depart_delay"].mean()),
        "avg_queue_veh": float(total_q.mean()),
        "max_queue_veh": float(total_q.max()),
        "throughput_veh": int(steps["departures"].sum()),
        "teleports": int(steps["teleports_cum"].max()),
        "max_backlog_veh": int(steps.groupby("time_s")["backlog_veh"].sum().max()),
    }
    for a in approaches:
        sa = steps[steps["approach"] == a]
        s[f"avg_queue_{a}_veh"] = float(sa["queue_veh"].mean())
        s[f"max_wait_{a}_s"] = float(sa["max_wait_s"].max())
        s[f"avg_wait_{a}_s"] = float(finished.loc[finished["approach"] == a, "waiting_time"].mean())
    s["max_wait_any_s"] = max(s[f"max_wait_{a}_s"] for a in approaches)

    inc_rows = []
    for c in incidents:
        inc_rows.append({
            "incident_id": c.id, "type": c.type, "approach": c.approach, "lane": c.lane,
            "start_s": c.start_s, "end_s": c.end_s,
            "effective_start_s": (effective_start or {}).get(c.id, math.nan),
            "peak_queue_veh": float(steps[(steps["approach"] == c.approach)
                                          & steps["time_s"].between(c.start_s, c.end_s)]["queue_veh"].max()),
            "recovery_s": recovery_time(steps, c, interval_s),
        })
    inc_df = pd.DataFrame(inc_rows, columns=INCIDENT_COLUMNS)
    s["n_incidents"] = len(incidents)
    s["mean_recovery_s"] = float(np.nanmean(inc_df["recovery_s"])) if len(inc_df) and inc_df["recovery_s"].notna().any() else math.nan
    return s, inc_df
