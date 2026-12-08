"""Phase 5 analysis: everything is computed from the saved run logs (hard rule 6).

Per run-day (`analyze_run_day`):
  summary     the day metrics from summary.json; the onset metrics are RECOMPUTED with the
              recurring onset windows of the NORMAL demand profile, so every scenario and
              controller is compared on the same windows (heavy peaks move the 70% crossing)
  onsets      one row per recurring onset window ([onset - 30, onset + 30] min)
  events      one row per event window ([start, end + 30] min; event scenario only)
  incidents   one row per incident: the logged recovery, plus
                green_share_inc / _after    share of the time the affected approach had green
                                            during the incident / the 15 min after it
                wait_inc_app_s              mean wait of trips on the affected approach that
                                            departed between start and end + 15 min
                queue_inc_app / queue_other mean queue on the affected / other approaches then
                pre_queue                   affected approach's mean queue in the 10 min before
Per decision log (`decision_modes`): share of decisions per mode, mean forecast trust and the
share with trust < 0.5, overall and inside incident / event / onset windows.
Paired comparison (`paired_diff`): per day, controller A minus B (each averaged over seeds);
mean difference with a bootstrap 95% CI over days and the share of days A is better.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.eval.peaks import AFTER_MIN, BEFORE_MIN, peak_metrics
from src.eval.step_logger import approach_of_vehicle
from src.eval.summary import RECOVERY_HORIZON_S, RECOVERY_SMOOTH_S

AFTER_INCIDENT_S = 900
EVENT_TAIL_S = 1800
GREEN_STAGES = ("green", "flash")   # flashing green still lets vehicles go (Riyadh layout)


def served_by(phase: str) -> str:
    """Approach a phase gives green to: split phases are named after their road (N, E, S, W)."""
    return phase


def window_metrics(steps: pd.DataFrame, trips: pd.DataFrame, a: float, b: float) -> dict:
    return peak_metrics(steps, trips, [(a, b)])


def green_share(steps: pd.DataFrame, approach: str, a: float, b: float) -> float:
    """Share of logged times in [a, b) at which `approach` had a green (incl. flashing green)."""
    s = steps[(steps["time_s"] >= a) & (steps["time_s"] < b)].drop_duplicates("time_s")
    if s.empty:
        return np.nan
    served = s["phase"].astype(str).map(served_by).str.contains(approach) & s["stage"].isin(GREEN_STAGES)
    return float(served.mean())


def recovery_to(q: pd.Series, end_s: float, target: float, interval_s: int) -> float:
    """Seconds after end_s until the smoothed queue is <= target (NaN if not within the horizon)."""
    win = max(1, RECOVERY_SMOOTH_S // interval_s)
    sm = q.rolling(win, min_periods=1).mean()
    after = sm[(sm.index >= end_s) & (sm.index <= end_s + RECOVERY_HORIZON_S)]
    ok = after[after <= target]
    return float(ok.index[0] - end_s) if not ok.empty else np.nan


def incident_rows(steps: pd.DataFrame, trips: pd.DataFrame, incidents: pd.DataFrame,
                  interval_s: int) -> list[dict]:
    rows = []
    for _, inc in incidents.iterrows():
        a, s0, s1 = inc["approach"], float(inc["start_s"]), float(inc["end_s"])
        w1 = s1 + AFTER_INCIDENT_S
        q = steps[steps["approach"] == a].set_index("time_s")["queue_veh"].sort_index()
        win = steps[(steps["time_s"] >= s0) & (steps["time_s"] < w1)]
        tr = trips[(trips["approach"] == a) & trips["depart"].between(s0, w1) & (trips["arrival"] >= 0)]
        rows.append({
            "incident_id": inc["incident_id"], "type": inc["type"], "approach": a,
            "start_s": s0, "end_s": s1, "duration_s": s1 - s0,
            "peak_queue_veh": inc.get("peak_queue_veh", np.nan), "recovery_s": inc.get("recovery_s", np.nan),
            "pre_queue": float(q[(q.index >= s0 - 600) & (q.index < s0)].mean()),
            "green_share_inc": green_share(steps, a, s0, s1),
            "green_share_after": green_share(steps, a, s1, w1),
            "wait_inc_app_s": float(tr["waiting_time"].mean()) if len(tr) else np.nan,
            "queue_inc_app": float(win[win["approach"] == a].groupby("time_s")["queue_veh"].sum().mean()),
            "queue_other": float(win[win["approach"] != a].groupby("time_s")["queue_veh"].sum().mean()),
            "_q": q, "_interval": interval_s,
        })
    return rows


def analyze_run_day(day_dir: Path, onsets_h: list[float], events: list[tuple[str, float, float]],
                    interval_s: int) -> dict:
    """All per-run-day numbers for the Phase 5 report (see module docstring)."""
    summ = json.loads((day_dir / "summary.json").read_text(encoding="utf-8"))
    steps = pd.read_csv(day_dir / "steps.csv.gz",
                        usecols=["time_s", "approach", "phase", "stage", "queue_veh", "max_wait_s"])
    trips = pd.read_csv(day_dir / "trips.csv.gz", usecols=["id", "depart", "arrival", "waiting_time"])
    # approach from the vehicle id: trips files written before 2026-12-02 hold a wrong approach
    # column on the Riyadh layout (it was parsed from the edge name)
    trips["approach"] = trips["id"].map(approach_of_vehicle)
    wins = [(h * 3600 - BEFORE_MIN * 60, h * 3600 + AFTER_MIN * 60) for h in onsets_h]
    summ.update(peak_metrics(steps, trips, wins))
    onsets = [{"onset_h": h, **window_metrics(steps, trips, a, b)} for h, (a, b) in zip(onsets_h, wins)]
    ev = [{"window": n, "start_h": a, "end_h": b,
           **window_metrics(steps, trips, a * 3600, b * 3600 + EVENT_TAIL_S)} for n, a, b in events]
    inc_file = day_dir / "incidents.csv"
    incs = pd.read_csv(inc_file) if inc_file.exists() and inc_file.stat().st_size > 0 else pd.DataFrame()
    inc = incident_rows(steps, trips, incs, interval_s) if len(incs) else []
    return {"summary": summ, "onsets": onsets, "events": ev, "incidents": inc}


def add_common_recovery(inc: pd.DataFrame, ref: str = "actuated") -> pd.DataFrame:
    """Recovery to a COMMON target per incident (the reference controller's pre-incident level),
    so a controller is not penalised for having had a shorter queue before the incident."""
    inc = inc.copy()
    key = ["scenario", "date", "incident_id"]
    tgt = inc[inc["controller"] == ref].set_index(key)["pre_queue"]
    out = []
    for _, r in inc.iterrows():
        t = tgt.get(tuple(r[k] for k in key), np.nan)
        out.append(recovery_to(r["_q"], r["end_s"], 1.1 * t + 1.0, int(r["_interval"])) if pd.notna(t) else np.nan)
    inc["recovery_common_s"] = out
    return inc.drop(columns=["_q", "_interval"])


def decision_modes(path: Path, windows: dict[str, list[tuple[float, float]]]) -> list[dict]:
    """Mode shares and forecast trust from one decision log, overall and per window kind."""
    t, mode, trust, override = [], [], [], []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            t.append(r["t"])
            mode.append(r["mode"])
            fc = r.get("forecast") or {}
            tr = (fc.get("trust") or {}).get("overall")
            trust.append(np.nan if tr is None else tr)
            override.append(bool((r.get("safety") or {}).get("override")))
    df = pd.DataFrame({"t": t, "mode": mode, "trust": trust, "override": override})
    kinds = {"all": [(-np.inf, np.inf)], **windows}
    rows = []
    for k, ws in kinds.items():
        m = np.zeros(len(df), bool)
        for a, b in ws:
            m |= df["t"].between(a, b).to_numpy()
        sub = df[m]
        if sub.empty:
            continue
        row = {"window": k, "decisions": len(sub), "override_share": float(sub["override"].mean()),
               "trust_mean": float(sub["trust"].mean()) if sub["trust"].notna().any() else np.nan,
               "trust_below_05": float((sub["trust"] < 0.5).mean()) if sub["trust"].notna().any() else np.nan}
        row.update({f"mode_{x}": float((sub["mode"] == x).mean())
                    for x in ("forecast-driven", "reactive", "incident", "fallback")})
        rows.append(row)
    return rows


def paired_diff(per_day: pd.DataFrame, a: str, b: str, metric: str, n_boot: int = 10000,
                seed: int = 0) -> dict:
    """per_day: rows (day key, controller, metric), already averaged over seeds.
    Returns A - B per day: mean, bootstrap 95% CI, relative change and share of days A < B."""
    p = per_day.pivot_table(index="day", columns="controller", values=metric)
    p = p[[a, b]].dropna()
    d = (p[a] - p[b]).to_numpy()
    if len(d) == 0:
        return {"a": a, "b": b, "metric": metric, "n_days": 0}
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"a": a, "b": b, "metric": metric, "n_days": len(d), "mean_a": float(p[a].mean()),
            "mean_b": float(p[b].mean()), "diff": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
            "rel_pct": float(100 * d.mean() / p[b].mean()) if p[b].mean() else np.nan,
            "a_better_share": float((d < 0).mean())}
