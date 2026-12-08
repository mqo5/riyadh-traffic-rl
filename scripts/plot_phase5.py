"""Phase 5 figures (test days, all scenarios), from the CSVs of scripts/analyze_phase5.py.

Usage: python scripts/plot_phase5.py [--event-day 2026-02-10] [--tag rd600_best]
Writes PNGs to results/phase5/plots/.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.plot_phase1 import TEXT, TEXT2  # noqa: E402
from scripts.plot_phase4 import NAME, PALETTE  # noqa: E402
from src.common.config import generation_demand, load_experiment  # noqa: E402
from src.demand.calendar import day_info  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "phase5"
CTRL = ["fixed", "actuated", "rl_live", "rl_forecast", "rl_hybrid"]
SCEN = ["normal", "heavy", "event"]
SCEN_NAME = {"normal": "Normal", "heavy": "Heavy demand", "event": "Unannounced events", "all": "All 42 days"}


def who(c: str) -> str:
    return c.replace("rl_", "")


def plot_scenarios(days: pd.DataFrame, out: Path) -> None:
    per_seed = days.groupby(["scenario", "controller", "seed"], dropna=False)
    metrics = [("avg_wait_s", "Average wait (s)"), ("onset_avg_wait_s", "Wait around recurring peak onsets (s)")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    w = 0.16
    for ax, (m, lab) in zip(axes, metrics):
        ps = per_seed[m].mean().reset_index()
        for j, c in enumerate(CTRL):
            for i, s in enumerate(SCEN):
                v = ps[(ps["scenario"] == s) & (ps["controller"] == c)][m]
                x = i + (j - 2) * w
                ax.bar(x, v.mean(), width=w, color=PALETTE[who(c)], edgecolor="white", linewidth=1.5,
                       label=NAME[who(c)] if i == 0 else None)
                sd = v.std() if len(v) > 1 else 0.0
                if len(v) > 1:
                    ax.errorbar(x, v.mean(), yerr=sd, color=TEXT, capsize=2, lw=1)
                ax.text(x, v.mean() + sd + 0.6, f"{v.mean():.0f}", ha="center", va="bottom", fontsize=7.5, color=TEXT2)
        ax.set_xticks(range(len(SCEN)), [SCEN_NAME[s] for s in SCEN])
        ax.grid(axis="x", visible=False)
        ax.set_title(lab, loc="left")
    axes[0].legend(loc="upper left", fontsize=8.5, ncol=2)
    fig.suptitle("Test days (14 per scenario): mean over days, whiskers = sd over 3 seeds",
                 color=TEXT, fontweight="bold", x=0.01, ha="left", y=1.02)
    fig.savefig(out / "scenarios.png")
    plt.close(fig)


def plot_forest(paired: pd.DataFrame, out: Path) -> None:
    pairs = [("rl_live", "actuated"), ("rl_hybrid", "actuated"), ("rl_hybrid", "rl_live")]
    colors = {pairs[0]: PALETTE["live"], pairs[1]: PALETTE["hybrid"], pairs[2]: TEXT}
    metrics = [("avg_wait_s", "Average wait"), ("onset_avg_wait_s", "Wait around peak onsets"),
               ("max_wait_any_s", "Worst single wait")]
    scen = SCEN + ["all"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5), sharey=True)
    ylabels, ys = [], []
    for ax, (m, lab) in zip(axes, metrics):
        y = 0
        ylabels, ys = [], []
        for s in scen:
            for p in pairs:
                r = paired[(paired["scenario"] == s) & (paired["a"] == p[0]) & (paired["b"] == p[1])
                           & (paired["metric"] == m)]
                if r.empty:
                    continue
                r = r.iloc[0]
                ax.plot([r["ci_lo"], r["ci_hi"]], [y, y], color=colors[p], lw=2, solid_capstyle="round")
                ax.plot(r["diff"], y, "o", color=colors[p], ms=7, mec="white", mew=1.5)
                ylabels.append(f"{NAME[who(p[0])]} - {NAME[who(p[1])].replace('RL ', '')}")
                ys.append(y)
                y -= 1
            y -= 0.6
        ax.axvline(0, color=TEXT2, lw=1)
        ax.set_title(f"{lab} (s)", loc="left")
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("difference A - B (negative = A better)")
    axes[0].set_yticks(ys, ylabels, fontsize=8.5)
    axes[0].set_ylim(min(ys) - 0.7, 1.4)   # room for the first scenario label below the titles
    # scenario labels on the left panel
    y = 0
    for s in scen:
        axes[0].text(axes[0].get_xlim()[0], y + 0.55, SCEN_NAME[s], fontsize=9, fontweight="bold", color=TEXT,
                     va="bottom")
        y -= len(pairs) + 0.6
    fig.suptitle("Paired day-by-day differences with bootstrap 95% CI (each RL variant averaged over 3 seeds)",
                 color=TEXT, fontweight="bold", x=0.01, ha="left", y=1.02)
    fig.savefig(out / "paired_differences.png")
    plt.close(fig)


def plot_onsets(onsets: pd.DataFrame, out: Path) -> None:
    ctrl = ["actuated", "rl_live", "rl_hybrid"]
    o = onsets[onsets["controller"].isin(ctrl)].copy()
    o["onset"] = o["onset_h"].map(lambda h: f"{int(h):02d}:{round(h % 1 * 60):02d}")
    o["day_type"] = o["label"].str.replace("ramadan_", "Ramadan\n", regex=False)
    g = o.groupby(["scenario", "day_type", "onset", "controller"])["onset_avg_wait_s"].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
    for ax, s in zip(axes, ["normal", "heavy"]):
        sub = g[g["scenario"] == s]
        groups = sub[["day_type", "onset"]].drop_duplicates().sort_values(["day_type", "onset"]).values.tolist()
        w = 0.26
        for j, c in enumerate(ctrl):
            vals = [sub[(sub["day_type"] == d) & (sub["onset"] == t) & (sub["controller"] == c)]["onset_avg_wait_s"]
                    .mean() for d, t in groups]
            ax.bar(np.arange(len(groups)) + (j - 1) * w, vals, width=w, color=PALETTE[who(c)], edgecolor="white",
                   linewidth=1.5, label=NAME[who(c)])
        ax.set_xticks(range(len(groups)), [f"{d}\n{t}" for d, t in groups], fontsize=8.5)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{SCEN_NAME[s]}: wait from 30 min before to 30 min after each onset (s)", loc="left",
                     fontsize=10)
    axes[0].legend(loc="upper left", fontsize=8.5)
    fig.savefig(out / "onsets.png")
    plt.close(fig)


def plot_incidents(incs: pd.DataFrame, out: Path) -> None:
    ctrl = ["actuated", "rl_live", "rl_hybrid"]
    im = incs[incs["controller"].isin(ctrl)].groupby(["scenario", "date", "incident_id", "type", "controller"])[
        ["wait_inc_app_s", "recovery_s", "recovery_common_s", "green_share_after"]].mean().reset_index()
    for c in ("recovery_s", "recovery_common_s"):
        im[c] = im[c].fillna(3600)
    types = sorted(im["type"].unique())
    metrics = [("wait_inc_app_s", "Wait on the affected approach,\nstart to end + 15 min (s)"),
               ("recovery_s", "Recovery, own pre-incident\nqueue as target (s)"),
               ("recovery_common_s", "Recovery, actuated's pre-incident\nqueue as common target (s)"),
               ("green_share_after", "Green share of the affected\napproach, 15 min after")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2))
    w = 0.26
    for ax, (m, lab) in zip(axes, metrics):
        for j, c in enumerate(ctrl):
            v = [im[(im["type"] == t) & (im["controller"] == c)][m].mean() for t in types]
            ax.bar(np.arange(len(types)) + (j - 1) * w, v, width=w, color=PALETTE[who(c)], edgecolor="white",
                   linewidth=1.5, label=NAME[who(c)])
        n = im[im["controller"] == "actuated"].groupby("type").size()
        ax.set_xticks(range(len(types)), [f"{t.replace('_', ' ')}\n(n={n[t]})" for t in types], fontsize=8.5)
        ax.grid(axis="x", visible=False)
        ax.set_title(lab, loc="left", fontsize=9.5)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, -0.06), ncol=3, fontsize=9, frameon=False)
    fig.suptitle("Incidents on the test days, all scenarios (RL averaged over 3 seeds; not recovered within 1 h "
                 "counted as 1 h)", color=TEXT, fontweight="bold", x=0.01, ha="left", y=1.03)
    fig.savefig(out / "incidents.png")
    plt.close(fig)


def plot_event_day(d: str, tag: str, out: Path) -> None:
    cfg = load_experiment("configs/phase5_event.yaml")
    res = cfg.abs_path(cfg.paths.results_dir)
    ev = day_info(pd.Timestamp(d).date(), generation_demand(cfg)).event
    runs = [("actuated", res / "actuated" / d), ("rl_live", res / f"rl_live_s1_{tag}" / d),
            ("rl_hybrid", res / f"rl_hybrid_s1_{tag}" / d)]
    t0, t1 = 15 * 3600, 24 * 3600
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    for c, p in runs:
        s = pd.read_csv(p / "steps.csv.gz", usecols=["time_s", "queue_veh"])
        q = s.groupby("time_s")["queue_veh"].sum().rolling(60, min_periods=1).mean()
        q = q[(q.index >= t0) & (q.index <= t1)]
        a1.plot(q.index / 3600, q.values, color=PALETTE[who(c)], lw=1.8,
                label=NAME[who(c)] + (" (seed 1)" if c != "actuated" else ""))
    norm = load_experiment("configs/phase5.yaml").abs_path(Path("results/phase5/normal")) / "actuated" / d
    s = pd.read_csv(norm / "steps.csv.gz", usecols=["time_s", "queue_veh"])
    q = s.groupby("time_s")["queue_veh"].sum().rolling(60, min_periods=1).mean()
    q = q[(q.index >= t0) & (q.index <= t1)]
    a1.plot(q.index / 3600, q.values, color="#9c9c9c", lw=1.2, ls="--", label="Actuated, same day without event")
    for ax in (a1, a2):
        for w in ev.windows:
            ax.axvspan(w.start_h, w.end_h, color="#f2f2f2", lw=0, zorder=0)
    for w, name in zip(ev.windows, ["event inbound", "event outbound"]):
        a1.text((w.start_h + w.end_h) / 2, a1.get_ylim()[1] * 0.97, name, ha="center", va="top", fontsize=8.5,
                color=TEXT2)
    a1.set_ylabel("Total queue (veh, 5-min mean)")
    a1.legend(loc="upper left", fontsize=8.5)
    a1.set_title(f"Unannounced event on {d}: queues, and how much the hybrid agent trusted its forecast",
                 loc="left")
    tr, tt = [], []
    with gzip.open(res / f"rl_hybrid_s1_{tag}" / d / "decisions.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if t0 <= r["t"] <= t1:
                v = ((r.get("forecast") or {}).get("trust") or {}).get("overall")
                if v is not None:
                    tt.append(r["t"] / 3600)
                    tr.append(v)
    a2.plot(tt, tr, color=PALETTE["hybrid"], lw=1.5)
    a2.set_ylim(-0.05, 1.05)
    a2.set_ylabel("Forecast trust\n(hybrid, seed 1)")
    a2.set_xlabel("Time of day (h)")
    a2.set_xlim(t0 / 3600, t1 / 3600)
    fig.savefig(out / f"event_day_{d}.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--event-day", default="2026-02-10")
    ap.add_argument("--tag", default="rd600_best")
    args = ap.parse_args()
    out = RES / "plots"
    out.mkdir(parents=True, exist_ok=True)
    plot_scenarios(pd.read_csv(RES / "days.csv"), out)
    plot_forest(pd.read_csv(RES / "paired.csv"), out)
    plot_onsets(pd.read_csv(RES / "onsets.csv"), out)
    plot_incidents(pd.read_csv(RES / "incidents.csv"), out)
    plot_event_day(args.event_day, args.tag, out)
    print(f"plots -> {out}")


if __name__ == "__main__":
    main()
