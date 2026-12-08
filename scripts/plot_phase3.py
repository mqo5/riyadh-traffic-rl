"""Phase 3 figures: forecaster accuracy and trust-gate behaviour (test days).

Usage: python scripts/plot_phase3.py --config configs/phase3.yaml [--day 2026-02-07 --approach E]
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

from scripts.eval_trust import disturbances  # noqa: E402
from scripts.plot_phase1 import BAND, SERIES, TEXT, TEXT2, hour_axis  # noqa: E402
from src.common.config import load_experiment  # noqa: E402
from src.forecast.data import load_days  # noqa: E402
from src.forecast.features import _window_mean  # noqa: E402

METHOD_COLOR = {"xgboost": SERIES[0], "profile": SERIES[1], "last_value": SERIES[2], "yesterday": SERIES[3]}
METHOD_NAME = {"xgboost": "XGBoost", "profile": "Historical profile", "last_value": "Last value",
               "yesterday": "Same time yesterday"}


def plot_day(cfg, d: date, approach: str, out: Path) -> None:
    res = cfg.abs_path(cfg.paths.results_dir)
    log = pd.read_csv(res / "trust" / f"{d.isoformat()}.csv.gz")
    lg = log[log["approach"] == approach].set_index("minute").sort_index()
    dd = load_days(cfg, [d], cache_dir=res / "cache")[d]
    k = cfg.intersection.approaches.index(approach)
    W = cfg.forecast.forecaster.window_min
    mins = np.arange(W, 1441)
    true = _window_mean(dd.truth, mins - W, mins)[:, k] * 60
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True, height_ratios=[2.2, 1])
    ax1.plot(mins / 60, true, color=TEXT, lw=1.0, label="True inflow (5-min)")
    h = 10
    fc = lg[f"fc_h{h}"]
    ax1.plot((fc.index + h) / 60, fc.to_numpy(), color=SERIES[0], lw=1.3, label=f"Forecast made {h} min earlier")
    ax2.plot(lg.index / 60, lg["trust"], color=SERIES[0], lw=1.3, label="forecast_trust")
    an = lg["anomaly"].to_numpy()
    ax2.fill_between(lg.index / 60, 0, 1.05, where=an, color=SERIES[1], alpha=0.25, lw=0, label="anomaly")
    for x in disturbances(dd, cfg):
        if x["approach"] != approach:
            continue
        for ax in (ax1, ax2):
            ax.axvspan(x["start_min"] / 60, x["end_min"] / 60, color=BAND, alpha=0.7, lw=0)
        ax1.text(x["start_min"] / 60, ax1.get_ylim()[1] * 0.97, x["kind"].replace("_", " "), fontsize=8,
                 color=TEXT2, va="top")
    for ax in (ax1, ax2):
        hour_axis(ax)
    ax1.set_ylabel(f"Approach {approach} inflow (veh/h)")
    ax2.set_ylabel("Trust")
    ax2.set_ylim(0, 1.05)
    ax1.legend(loc="upper left")
    ax2.legend(loc="lower left", ncol=2)
    ax1.set_title(f"{d} ({dd.info.label}), approach {approach}: forecast vs actual and trust. Grey = disturbance")
    fig.savefig(out / f"forecast_trust_{d}_{approach}.png")
    plt.close(fig)


def plot_mae(metrics: pd.DataFrame, out: Path) -> None:
    t = metrics[(metrics["split"] == "test") & (metrics["group"] == "all")]
    horizons = sorted(t["horizon_min"].unique())
    methods = ["xgboost", "profile", "last_value", "yesterday"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    x = np.arange(len(horizons))
    w = 0.2
    for i, mth in enumerate(methods):
        vals = [t[(t.method == mth) & (t.horizon_min == h)]["mae"].iloc[0] for h in horizons]
        ax1.bar(x + (i - 1.5) * w, vals, width=w * 0.92, color=METHOD_COLOR[mth], label=METHOD_NAME[mth])
    orc = t[t.method == "oracle_rate"]["mae"].mean()
    ax1.axhline(orc, color=TEXT2, lw=1, ls=(0, (3, 3)), label="Unreachable floor (true rate known)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{h} min ahead" for h in horizons])
    ax1.set_ylabel("MAE (veh/h per approach)")
    ax1.set_title("Test days: error by horizon", loc="left")
    ax1.grid(axis="x", visible=False)
    ax1.legend(loc="upper left", fontsize=8)

    s = metrics[(metrics["split"] == "test") & (metrics["horizon_min"] == 10)]
    groups = ["weekday", "weekend", "ramadan_weekday", "ramadan_weekend", "event"]
    x = np.arange(len(groups))
    for i, mth in enumerate(["xgboost", "profile", "last_value"]):
        vals = [s[(s.method == mth) & (s.group == g)]["mae"].iloc[0] for g in groups]
        ax2.bar(x + (i - 1) * 0.26, vals, width=0.24, color=METHOD_COLOR[mth], label=METHOD_NAME[mth])
    ax2.set_xticks(x)
    ax2.set_xticklabels([g.replace("_", "\n") for g in groups])
    ax2.set_title("Test days: 10 min ahead, by scenario", loc="left")
    ax2.grid(axis="x", visible=False)
    fig.savefig(out / "forecast_mae.png")
    plt.close(fig)


def plot_trust_aligned(cfg, split: str, out: Path) -> None:
    """Mean trust around disturbance starts (minutes relative to start)."""
    res = cfg.abs_path(cfg.paths.results_dir)
    dist = pd.read_csv(res / f"trust_disturbances_{split}.csv")
    rel = np.arange(-30, 61)
    curves: dict[str, list[np.ndarray]] = {}
    for d, g in dist.groupby("date"):
        log = pd.read_csv(res / "trust" / f"{d}.csv.gz")
        for x in g.itertuples():
            lg = log[log["approach"] == x.approach].set_index("minute")["trust"]
            curves.setdefault(x.kind, []).append(lg.reindex(np.round(x.start_min + rel).astype(int)).to_numpy())
    fig, ax = plt.subplots(figsize=(9, 4))
    kinds = ["demand_surge", "lane_closure", "stalled_vehicle", "event"]
    for kind, color in zip(kinds, SERIES):
        if kind not in curves:
            continue
        m = np.nanmean(np.vstack(curves[kind]), axis=0)
        ax.plot(rel, m, color=color, label=f"{kind.replace('_', ' ')} (n={len(curves[kind])})")
    ax.axvline(0, color=TEXT2, lw=0.8, ls=(0, (3, 3)))
    ax.text(0.5, 0.03, "disturbance starts", color=TEXT2, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Minutes relative to disturbance start")
    ax.set_ylabel("Mean forecast_trust on that approach")
    ax.set_title(f"Trust around disturbances ({split} days)", loc="left")
    ax.legend(loc="lower left", fontsize=8)
    fig.savefig(out / f"trust_aligned_{split}.png")
    plt.close(fig)


def plot_error_vs_trust(cfg, split: str, out: Path) -> None:
    res = cfg.abs_path(cfg.paths.results_dir)
    m = pd.read_csv(res / f"trust_metrics_{split}.csv", index_col=0)["value"]
    bins = ["0-0.25", "0.25-0.5", "0.5-0.75", "0.75-1", "1"]
    mae = [m.get(f"fc5_mae_trust_{b}", np.nan) for b in bins]
    share = [m.get(f"share_minutes_trust_{b}", np.nan) for b in bins]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.bar(np.arange(len(bins)), mae, color=SERIES[0], width=0.6)
    for i, (v, s) in enumerate(zip(mae, share)):
        ax.text(i, v + 2, f"{v:.0f}\n({s:.0%} of time)", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(np.arange(len(bins)))
    ax.set_xticklabels([f"trust {b}" for b in bins])
    ax.set_ylabel("5-min forecast MAE vs truth (veh/h)")
    ax.set_title(f"Forecast error by trust level ({split} days)", loc="left")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, max(mae) * 1.25)
    fig.savefig(out / f"error_vs_trust_{split}.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/phase3.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--day", default="2026-02-07")
    ap.add_argument("--approach", default="E")
    args = ap.parse_args()
    cfg = load_experiment(args.config)
    res = cfg.abs_path(cfg.paths.results_dir)
    out = res / "plots"
    out.mkdir(parents=True, exist_ok=True)
    plot_mae(pd.read_csv(res / "forecast_metrics.csv"), out)
    plot_day(cfg, date.fromisoformat(args.day), args.approach, out)
    plot_trust_aligned(cfg, args.split, out)
    plot_error_vs_trust(cfg, args.split, out)
    print(f"plots in {out}")


if __name__ == "__main__":
    main()
