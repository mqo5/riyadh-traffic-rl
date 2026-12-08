"""Phase 6 figures (main venv): detection vs distance, detector choice on dev, confidence vs error.

  python scripts/plot_phase6.py --config configs/phase6.yaml
Output: <results>/plots/*.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

COND = {"day": "#257de0", "night": "#6a4ce2", "rain": "#00b894"}
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e6e6e6"


def style(ax) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def detection_vs_distance(det: pd.DataFrame, cal: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=150)
    d = det[~det.behind_large].copy()
    d["bin"] = (d.dist_m // 5 * 5 + 2.5)
    for c, col in COND.items():
        g = d[d.cond == c].groupby("bin").detected.agg(["mean", "size"])
        g = g[g["size"] >= 100]
        ax.plot(g.index, g["mean"], "-o", color=col, lw=2, ms=4, label=c)
        dy = {"rain": 7, "night": -7}.get(c, 0)
        ax.annotate(c, (g.index[-1], g["mean"].iloc[-1]), xytext=(6, dy), textcoords="offset points",
                    color=INK, fontsize=9, va="center")
    occ = det[det.behind_large]
    ax.axhline(occ.detected.mean(), color=MUTED, lw=1, ls=":")
    ax.annotate(f"behind a bus/van/truck (all distances): {occ.detected.mean():.2f}", (1, occ.detected.mean()),
                xytext=(0, -12), textcoords="offset points", color=MUTED, fontsize=8)
    ph = cal["placeholder"]
    ax.plot([0, 100], [ph["detection.p_near"], ph["detection.p_far"]], ls="--", color="#9c9c9c", lw=1.2)
    ax.annotate("Phase 2 placeholder (0-100 m)", (60, ph["detection.p_near"] - 0.6 * (ph["detection.p_near"] - ph["detection.p_far"])),
                xytext=(0, 6), textcoords="offset points", color=MUTED, fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1.04)
    ax.set_xlabel("distance to the stop line (m)", color=INK)
    ax.set_ylabel("share of vehicles detected", color=INK)
    ax.set_title("YOLO11n + ByteTrack on UA-DETRAC: detection falls with distance and in dense queues",
                 color=INK, fontsize=10, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "phase6_detection_vs_distance.png")
    plt.close(fig)


def model_choice(models: pd.DataFrame, sel: dict, min_fps: float, out: Path) -> None:
    m = models[np.isclose(models.halt, 0.1)]
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
    ax.axvline(min_fps, color=MUTED, lw=1, ls=":")
    ax.annotate("real time (25 fps)", (min_fps, m.count_mae.max()), xytext=(4, 0), textcoords="offset points",
                color=MUTED, fontsize=8)
    for r in m.itertuples():
        chosen = r.model == sel["model"]
        ax.scatter(r.fps, r.count_mae, s=60 if chosen else 36, color="#257de0" if chosen else "#9c9c9c",
                   edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(r.model + (" (chosen)" if chosen else ""), (r.fps, r.count_mae), xytext=(6, 3),
                    textcoords="offset points", fontsize=8, color=INK)
    ax.set_xlabel("frames per second (RTX 3060, 960 px)", color=INK)
    ax.set_ylabel("vehicle count error per lane (MAE)", color=INK)
    ax.set_title("Detector choice on the dev sequences (COCO weights, no fine-tuning)", color=INK, fontsize=10, loc="left")
    ax.set_xlim(0, m.fps.max() * 1.25)
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "phase6_models_dev.png")
    plt.close(fig)


def confidence(obs: pd.DataFrame, out: Path) -> None:
    o = obs.copy()
    o["abs_err"] = o.vehicle_count_err.abs()
    o["cbin"] = pd.cut(o.confidence, [0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    g = o.groupby("cbin", observed=True).abs_err.agg(["mean", "size"])
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=150)
    x = np.arange(len(g))
    ax.bar(x, g["mean"], color="#257de0", width=0.7)
    for i, (v, n) in enumerate(zip(g["mean"], g["size"])):
        ax.annotate(f"{v:.2f}\n(n={n})", (i, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7, color=INK)
    ax.set_xticks(x, [str(c) for c in g.index])
    ax.set_xlabel("pipeline's own confidence (mean detector score in the lane)", color=INK)
    ax.set_ylabel("count error per lane (MAE)", color=INK)
    ax.set_title("Low confidence flags the observations that are wrong", color=INK, fontsize=10, loc="left")
    ax.set_ylim(0, g["mean"].max() * 1.3)
    style(ax)
    fig.tight_layout()
    fig.savefig(out / "phase6_confidence.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase6.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load((REPO / a.config).read_text(encoding="utf-8"))
    res = REPO / cfg["results_dir"]
    out = res / "plots"
    out.mkdir(parents=True, exist_ok=True)
    sel = json.loads((res / "selection.json").read_text(encoding="utf-8"))
    cal = json.loads((res / "calibration.json").read_text(encoding="utf-8"))
    ev = res / "eval" / sel["model"]
    detection_vs_distance(pd.read_parquet(ev / "detections.parquet"), cal, out)
    model_choice(pd.read_csv(res / "dev" / "models.csv"), sel, cfg["detector"]["min_fps"], out)
    obs = pd.read_parquet(ev / "obs_err.parquet")
    confidence(obs[np.isclose(obs.halt, sel["halt_speed_mps"])], out)
    print(f"plots in {out}")


if __name__ == "__main__":
    main()
