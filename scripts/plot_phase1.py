"""Phase 1 figures + scenario table from generated days and baseline results.

Usage: python scripts/plot_phase1.py --config configs/phase1.yaml [--day 2026-01-22]
Writes results/phase1/plots/*.png and results/phase1/summary_by_scenario.csv
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.common.config import load_experiment  # noqa: E402
from src.demand.calendar import day_info  # noqa: E402
from src.demand.incidents import INCIDENTS_FILE, load_schedule  # noqa: E402
from src.demand.profiles import expected_rates  # noqa: E402

# Reference categorical palette (fixed order), light mode; text inks never use series colours.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
TEXT, TEXT2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#d9d9d9"
CTRL_COLOR = {"fixed": SERIES[0], "actuated": SERIES[1]}
CTRL_NAME = {"fixed": "Fixed-time (Webster)", "actuated": "Actuated (SUMO)"}
SCENARIOS = ["weekday", "weekend", "ramadan_weekday", "ramadan_weekend", "event"]

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.titlecolor": TEXT, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "legend.labelcolor": TEXT, "lines.linewidth": 2, "figure.dpi": 130, "savefig.bbox": "tight",
})


def hour_axis(ax) -> None:
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 3))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 3)])


def plot_demand_profiles(cfg, out: Path) -> None:
    """Expected total inflow (veh/h) for one representative day of each type."""
    days = [("Weekday (Mon)", date(2026, 1, 5)), ("Weekend (Sat)", date(2026, 1, 10)),
            ("Friday, where it differs (Jumu'ah)", date(2026, 1, 9)), ("Ramadan weekday", date(2026, 2, 22))]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    totals = {}
    for (name, d), color in zip(days, SERIES):
        info = day_info(d, cfg.demand)
        r = expected_rates(info, cfg.demand)
        h = r["interval_start_s"] / 3600 + cfg.demand.noise.interval_min / 120
        total = r[list(cfg.demand.approaches)].sum(axis=1)
        totals[name] = total
        if name.startswith("Friday"):  # identical to Saturday except around Jumu'ah
            same = (total - totals["Weekend (Sat)"]).abs() < 1.0
            ax.plot(h, total.where(~same | ~same.shift(1, fill_value=True) | ~same.shift(-1, fill_value=True)),
                    color=color, label=name)
            continue
        ax.plot(h, total, color=color, label=name)
        ax.annotate(name, (h.iloc[-1], total.iloc[-1]), xytext=(4, 0), textcoords="offset points",
                    color=TEXT, fontsize=8, va="center")
    ram = day_info(days[3][1], cfg.demand).prayers
    fri = day_info(days[2][1], cfg.demand).prayers
    for x, label in [(ram.maghrib, "Iftar (Maghrib, Ramadan)"), (fri.dhuhr, "Jumu'ah (Fri Dhuhr)")]:
        ax.axvline(x, color=TEXT2, lw=0.8, ls=(0, (3, 3)))
        ax.text(x + 0.1, ax.get_ylim()[1] * 0.97, label, color=TEXT2, fontsize=8, va="top")
    hour_axis(ax)
    ax.set_ylabel("Expected inflow, all approaches (veh/h)")
    ax.set_title("Riyadh demand model: expected inflow by day type "
                 "(Thursday = weekday with evening x1.2)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4)
    fig.savefig(out / "demand_profiles.png")
    plt.close(fig)


def plot_realized_vs_expected(cfg, d: date, out: Path) -> None:
    """Noise model check: sampled 5-min counts vs expected, per approach (small multiples)."""
    rates = pd.read_csv(cfg.abs_path(cfg.paths.days_dir) / d.isoformat() / "rates.csv")
    h = rates["interval_start_s"] / 3600
    iv_h = cfg.demand.noise.interval_min / 60
    aps = list(cfg.demand.approaches)
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.5), sharex=True, sharey=True)
    for ax, a in zip(axes.flat, aps):
        ax.plot(h, rates[f"{a}_count"] / iv_h, color=SERIES[0], lw=1, label="Sampled count (veh/h)")
        ax.plot(h, rates[f"{a}_expected_vph"], color=TEXT, lw=1.5, label="Expected (veh/h)")
        ax.set_title(f"Approach {a}", loc="left")
        hour_axis(ax)
    axes[0, 0].legend(loc="upper left", fontsize=8)
    fig.suptitle(f"Sampled vs expected inflow, {d} ({day_info(d, cfg.demand).label})", color=TEXT,
                 fontweight="bold")
    fig.savefig(out / f"realized_vs_expected_{d}.png")
    plt.close(fig)


def plot_day_timeline(cfg, d: date, out: Path) -> None:
    """Total queue and worst wait over a day, both controllers, incidents shaded."""
    res = cfg.abs_path(cfg.paths.results_dir)
    incs = load_schedule(cfg.abs_path(cfg.paths.days_dir) / d.isoformat() / INCIDENTS_FILE)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    for ctrl in ("fixed", "actuated"):
        p = res / ctrl / d.isoformat() / "steps.csv.gz"
        if not p.exists():
            continue
        s = pd.read_csv(p, dtype={"incident_type": str, "incident_lane": str, "incident_id": str})
        g = s.groupby("time_s").agg(queue=("queue_veh", "sum"), maxwait=("max_wait_s", "max"))
        g = g.rolling(60, min_periods=1).mean()  # 5-min rolling mean (5-s rows)
        h = g.index / 3600
        ax1.plot(h, g["queue"], color=CTRL_COLOR[ctrl], label=CTRL_NAME[ctrl])
        ax2.plot(h, g["maxwait"], color=CTRL_COLOR[ctrl], label=CTRL_NAME[ctrl])
    for ax in (ax1, ax2):
        for c in incs:
            ax.axvspan(c.start_s / 3600, c.end_s / 3600, color=BAND, alpha=0.6, lw=0)
        hour_axis(ax)
    top = ax1.get_ylim()[1]
    for c in incs:
        lane = "" if c.lane is None else f" L{c.lane}"
        ax1.text(c.start_s / 3600, top * 0.98, f"{c.type.replace('_', ' ')}\n{c.approach}{lane}",
                 fontsize=7, color=TEXT2, va="top")
    ax1.set_ylabel("Queued vehicles, all approaches")
    ax2.set_ylabel("Longest current wait (s)")
    ax1.set_title(f"{d} ({day_info(d, cfg.demand).label}): queues and worst wait, 5-min mean. "
                  f"Grey = incident")
    ax1.legend(loc="upper left")
    fig.savefig(out / f"day_timeline_{d}.png")
    plt.close(fig)


def scenario_table(cfg) -> pd.DataFrame:
    res = cfg.abs_path(cfg.paths.results_dir)
    frames = []
    for f in sorted(res.glob("summary_*.csv")):
        if f.name == "summary_by_scenario.csv":    # this function's own output, not a per-day file
            continue
        frames.append(pd.read_csv(f))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames)
    metrics = ["avg_wait_s", "avg_time_loss_s", "avg_queue_veh", "throughput_veh", "max_wait_any_s",
               "teleports", "mean_recovery_s"]
    t = df.groupby(["use_incidents", "label", "controller"])[metrics].mean().round(2)
    t["days"] = df.groupby(["use_incidents", "label", "controller"]).size()
    t = t.reset_index()
    t.to_csv(res / "summary_by_scenario.csv", index=False)
    return df


def plot_scenario_bars(df: pd.DataFrame, out: Path) -> None:
    """Average wait per vehicle by scenario: fixed vs actuated, with and without incidents."""
    if df.empty:
        return
    metrics = [("avg_wait_s", "Average wait per vehicle (s)"), ("max_wait_any_s", "Worst single wait (s)")]
    fig, axes = plt.subplots(len(metrics), 2, figsize=(12, 7), sharey="row")
    for col, use_inc in enumerate([False, True]):
        sub = df[df["use_incidents"] == use_inc]
        labels = [s for s in SCENARIOS if s in set(sub["label"])]
        x = np.arange(len(labels))
        for row, (m, ylab) in enumerate(metrics):
            ax = axes[row, col]
            for k, ctrl in enumerate(("fixed", "actuated")):
                vals = [sub[(sub.label == lab) & (sub.controller == ctrl)][m].mean() for lab in labels]
                ax.bar(x + (k - 0.5) * 0.38, vals, width=0.36, color=CTRL_COLOR[ctrl],
                       label=CTRL_NAME[ctrl], edgecolor="white", linewidth=1)
            ax.set_xticks(x)
            ax.set_xticklabels([lab.replace("_", "\n") for lab in labels])
            ax.grid(axis="x", visible=False)
            if col == 0:
                ax.set_ylabel(ylab)
            if row == 0:
                ax.set_title("With incidents" if use_inc else "No incidents", loc="left")
    axes[0, 0].legend(loc="upper left")
    fig.suptitle("Baselines by scenario (mean over days)", color=TEXT, fontweight="bold")
    fig.savefig(out / "scenario_bars.png")
    plt.close(fig)


def plot_recovery(cfg, out: Path) -> None:
    """Mean recovery time after incidents, by incident type."""
    res = cfg.abs_path(cfg.paths.results_dir)
    rows = []
    for ctrl in ("fixed", "actuated"):
        for f in (res / ctrl).glob("*/incidents.csv"):
            if f.stat().st_size < 5:  # days without incidents
                continue
            t = pd.read_csv(f)
            if len(t):
                t["controller"] = ctrl
                rows.append(t)
    if not rows:
        return
    df = pd.concat(rows)
    df.to_csv(res / "incidents_all.csv", index=False)
    types = ["stalled_vehicle", "lane_closure", "demand_surge"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, (m, ylab) in zip(axes, [("recovery_s", "Mean recovery time (s)"),
                                    ("peak_queue_veh", "Mean peak queue on approach (veh)")]):
        x = np.arange(len(types))
        for k, ctrl in enumerate(("fixed", "actuated")):
            vals = [df[(df.type == ty) & (df.controller == ctrl)][m].mean() for ty in types]
            ax.bar(x + (k - 0.5) * 0.38, vals, width=0.36, color=CTRL_COLOR[ctrl], label=CTRL_NAME[ctrl],
                   edgecolor="white", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels([t.replace("_", " ") for t in types])
        ax.set_ylabel(ylab)
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper left")
    n = df.groupby("controller").size().iloc[0]
    fig.suptitle(f"Incident impact and recovery ({n} incidents per controller)", color=TEXT,
                 fontweight="bold")
    fig.savefig(out / "incident_recovery.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--day", default="2026-01-22", help="day for the timeline plot")
    args = ap.parse_args()
    cfg = load_experiment(args.config)
    out = cfg.abs_path(cfg.paths.results_dir) / "plots"
    out.mkdir(parents=True, exist_ok=True)
    d = date.fromisoformat(args.day)
    plot_demand_profiles(cfg, out)
    plot_realized_vs_expected(cfg, date(2026, 1, 5), out)
    for day in sorted({d, date(2026, 1, 5), date(2026, 2, 22)}):
        plot_day_timeline(cfg, day, out)
    df = scenario_table(cfg)
    plot_scenario_bars(df, out)
    plot_recovery(cfg, out)
    print(f"plots in {out}")


if __name__ == "__main__":
    main()
