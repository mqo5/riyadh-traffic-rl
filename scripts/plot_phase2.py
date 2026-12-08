"""Phase 2 figures: simulated camera vs ground truth.

Usage: python scripts/plot_phase2.py --config configs/phase2.yaml [--day 2026-01-05 --lane in_N_1]
Writes results/phase2/plots/*.png, obs_incidents_all.csv and obs_overall.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.plot_phase1 import BAND, GRID, SERIES, TEXT, TEXT2, hour_axis  # noqa: E402  (shared style)
from src.common.config import load_experiment  # noqa: E402

OBS_DTYPES = {"incident_type": str, "incident_id": str}
TRUTH_COLOR, OBS_COLOR = TEXT, SERIES[0]


def run_dir(cfg) -> Path:
    return cfg.abs_path(cfg.paths.results_dir) / cfg.run.controllers[0]


def load_obs(cfg, day: str) -> pd.DataFrame:
    return pd.read_csv(run_dir(cfg) / day / "observations.csv.gz", dtype=OBS_DTYPES, keep_default_na=False,
                       na_values={"mean_speed": [""], "true_mean_speed": [""], "count": [""], "queue": [""],
                                  "flow_in": [""], "flow_out": [""]})


def plot_lane_day(cfg, day: str, lane: str, out: Path) -> None:
    """True vs observed queue on one lane, confidence below, camera conditions shaded."""
    df = load_obs(cfg, day)
    d = df[df["lane"] == lane].set_index("time_s").sort_index()
    conds = json.loads((run_dir(cfg) / day / "camera_conditions.json").read_text())
    approach = next(p for p in lane.split("_") if p in cfg.intersection.approaches)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True, height_ratios=[2, 1])
    roll = 60  # 5-min mean of 5-s observations
    h = d.index / 3600
    ax1.plot(h, d["true_queue"].rolling(roll, min_periods=1).mean(), color=TRUTH_COLOR, lw=1.5, label="True queue")
    ax1.plot(h, d["queue"].astype(float).rolling(roll, min_periods=1).mean(), color=OBS_COLOR, lw=1.2,
             label="Camera (simulated)")
    ax2.plot(h, d["confidence"].rolling(12, min_periods=1).mean(), color=OBS_COLOR, lw=1)
    for c in conds:
        if approach in c["approaches"]:
            for ax in (ax1, ax2):
                ax.axvspan(c["start_s"] / 3600, c["end_s"] / 3600, color=BAND, alpha=0.7, lw=0)
            ax1.text(c["start_s"] / 3600, ax1.get_ylim()[1] * 0.95, c["kind"], fontsize=8, color=TEXT2, va="top")
    for ax in (ax1, ax2):
        hour_axis(ax)
    ax1.set_ylabel("Stopped vehicles in zone (5-min mean)")
    ax2.set_ylabel("Confidence (1-min mean)")
    ax2.set_ylim(0, 1.05)
    ax1.legend(loc="upper left")
    ax1.set_title(f"{day}, lane {lane}: camera vs truth. Grey = camera condition (outage / dust / glare)")
    fig.savefig(out / f"lane_{lane}_{day}.png")
    plt.close(fig)


def plot_errors(all_obs: pd.DataFrame, out: Path) -> None:
    """Count error distribution, normal vs degraded conditions (small multiples, shared x)."""
    v = all_obs[all_obs["valid"]]
    err = v["count"].astype(float) - v["true_count"]
    deg = v["detection_factor"] < 1
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    bins = np.arange(-8.5, 4.5, 1)
    for ax, mask, title in ((axes[0], ~deg, "Normal conditions"), (axes[1], deg, "Dust / glare")):
        e = err[mask]
        ax.hist(e, bins=bins, color=OBS_COLOR, edgecolor="white", weights=np.ones(len(e)) / max(1, len(e)))
        ax.set_title(f"{title}\nmean {e.mean():+.2f}, MAE {e.abs().mean():.2f} veh (n={len(e):,})", loc="left")
        ax.set_xlabel("Observed - true vehicles in zone")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Share of lane observations")
    fig.savefig(out / "count_error.png")
    plt.close(fig)


def plot_flow(all_obs: pd.DataFrame, out: Path) -> None:
    """15-min approach inflow: camera vs truth (what the trust gate will compare)."""
    v = all_obs[all_obs["valid"]].copy()
    v["bin"] = (v["time_s"] // 900).astype(int)
    agg = v.groupby(["day", "approach", "bin"])[["flow_in", "true_flow_in"]].sum() * 4  # veh/h
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.scatter(agg["true_flow_in"], agg["flow_in"], s=8, color=OBS_COLOR, alpha=0.35, lw=0)
    lim = float(max(agg.max().max(), 1)) * 1.05
    ax.plot([0, lim], [0, lim], color=TEXT2, lw=1, ls=(0, (3, 3)))
    ax.text(lim * 0.97, lim * 0.85, "observed = true", color=TEXT2, fontsize=8, ha="right", va="top")
    ratio = agg["flow_in"].sum() / max(1, agg["true_flow_in"].sum())
    ax.set_title(f"15-min inflow per approach (camera/true = {ratio:.2f})", loc="left")
    ax.set_xlabel("True inflow (veh/h)")
    ax.set_ylabel("Camera inflow (veh/h)")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    fig.savefig(out / "flow_in_scatter.png")
    plt.close(fig)


def plot_incidents(inc: pd.DataFrame, out: Path) -> None:
    """Incident detection recall and delay by type and camera visibility."""
    inc = inc[inc["effective_start_s"].notna()]
    groups = [("stalled_vehicle", True, "stalled,\nin zone"), ("stalled_vehicle", False, "stalled,\nbeyond zone"),
              ("lane_closure", True, "lane\nclosure")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    recalls, delays, labels = [], [], []
    for ty, vis, lab in groups:
        g = inc[(inc["type"] == ty) & (inc["in_camera_zone"] == vis)]
        recalls.append(g["detected"].mean() if len(g) else np.nan)
        delays.append(g.loc[g["detected"], "delay_s"].dropna().to_numpy())
        labels.append(f"{lab}\n(n={len(g)})")
    x = np.arange(len(groups))
    ax1.bar(x, recalls, color=OBS_COLOR, width=0.5)
    for xi, r in zip(x, recalls):
        if not np.isnan(r):
            ax1.text(xi, r + 0.02, f"{r:.0%}", ha="center", color=TEXT, fontsize=9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 1.1)
    ax1.set_ylabel("Detected (flag raised while active)")
    ax1.grid(axis="x", visible=False)
    for xi, dl in zip(x, delays):
        if len(dl):
            ax2.scatter(np.full(len(dl), xi) + np.random.default_rng(0).uniform(-0.12, 0.12, len(dl)), dl,
                        s=14, color=OBS_COLOR, alpha=0.7, lw=0)
            ax2.hlines(np.median(dl), xi - 0.25, xi + 0.25, color=TEXT, lw=2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Detection delay (s), bar = median")
    ax2.grid(axis="x", visible=False)
    fig.suptitle("Incident detection by the simulated camera", color=TEXT, fontweight="bold")
    fig.savefig(out / "incident_detection.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/phase2.yaml")
    ap.add_argument("--day", default=None)
    ap.add_argument("--lane", default="in_N_1")
    args = ap.parse_args()
    cfg = load_experiment(args.config)
    res = cfg.abs_path(cfg.paths.results_dir)
    out = res / "plots"
    out.mkdir(parents=True, exist_ok=True)
    days = sorted(p.name for p in run_dir(cfg).iterdir() if (p / "observations.csv.gz").exists())

    frames, incs = [], []
    for day in days:
        frames.append(load_obs(cfg, day).assign(day=day))
        f = run_dir(cfg) / day / "obs_incident_detection.csv"
        if f.stat().st_size > 5:
            incs.append(pd.read_csv(f).assign(day=day))
    all_obs = pd.concat(frames)
    inc = pd.concat(incs) if incs else pd.DataFrame()
    if len(inc):  # header-only files (no incidents that day) turn the bool columns into objects
        inc = inc.astype({"in_camera_zone": bool, "detected": bool})
    inc.to_csv(res / "obs_incidents_all.csv", index=False)

    # pick the day with a camera condition on the chosen lane's approach, if not given
    day = args.day
    if day is None:
        approach = next(p for p in args.lane.split("_") if p in cfg.intersection.approaches)
        for d in days:
            conds = json.loads((run_dir(cfg) / d / "camera_conditions.json").read_text())
            if any(approach in c["approaches"] and c["kind"] != "glare" for c in conds):
                day = d
                break
        day = day or days[0]
    plot_lane_day(cfg, day, args.lane, out)
    plot_errors(all_obs, out)
    plot_flow(all_obs, out)
    if len(inc):
        plot_incidents(inc, out)

    s = pd.read_csv(res / "obs_summary.csv")
    overall = s[[c for c in s.columns if c.startswith("obs_")]].mean(numeric_only=True)
    took = inc[inc["effective_start_s"].notna()] if len(inc) else inc
    if len(took):
        for ty in ("stalled_vehicle", "lane_closure"):
            g = took[took["type"] == ty]
            gz = g[g["in_camera_zone"]]
            overall[f"recall_{ty}_in_zone"] = gz["detected"].mean()
            overall[f"n_{ty}_in_zone"] = len(gz)
            overall[f"median_delay_{ty}_s"] = gz.loc[gz["detected"], "delay_s"].median()
        overall["recall_stalled_beyond_zone"] = took[(took["type"] == "stalled_vehicle") & ~took["in_camera_zone"]]["detected"].mean()
    # flag quality vs the camera rule, pooled over all days (not an average of daily ratios)
    v = all_obs[all_obs["valid"]]
    for name in ("blocked", "stopped"):
        pred, truth = v[name].astype(bool), v[f"true_{name}"].astype(bool)
        tp = int((pred & truth).sum())
        overall[f"obs_{name}_flag_precision_vs_rule"] = tp / max(1, int(pred.sum()))
        overall[f"obs_{name}_flag_recall_vs_rule"] = tp / max(1, int(truth.sum()))
        overall[f"n_{name}_true_obs"] = int(truth.sum())
    overall.round(4).to_csv(res / "obs_overall.csv", header=["value"])
    print(overall.round(3).to_string())
    print(f"plots in {out} (lane plot day {day})")


if __name__ == "__main__":
    main()
