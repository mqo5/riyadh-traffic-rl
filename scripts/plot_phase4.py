"""Phase 4 figures (val days): pilots, the fine-tuning trajectory, training curves, variant comparison.

Usage: python scripts/plot_phase4.py --config configs/phase4.yaml --tag rd600
Reads results/phase4/rl_<model>/<date>/summary.json, results/phase1 baselines, runs/ (TensorBoard)
and results/phase4/eval_val_<tag>_best.csv; writes PNGs to results/phase4/plots/.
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

from scripts.plot_phase1 import SERIES, TEXT, TEXT2  # noqa: E402
from src.common.config import load_experiment  # noqa: E402
from src.demand.calendar import select_dates  # noqa: E402

# fixed order: baselines keep their Phase 1 slots, the RL variants take the next ones
PALETTE = {"fixed": SERIES[0], "actuated": SERIES[1], "live": SERIES[2], "forecast": SERIES[3], "hybrid": "#ee7fac"}
NAME = {"fixed": "Fixed-time", "actuated": "Actuated", "live": "RL live-only", "forecast": "RL forecast-only",
        "hybrid": "RL hybrid"}
SHORT = {"fixed": "Fixed-\ntime", "actuated": "Actuated", "live": "RL\nlive", "forecast": "RL\nforecast",
         "hybrid": "RL\nhybrid"}
NEUTRAL = "#9c9c9c"
PILOTS = [  # (model dir, label, warm-started?)
    ("live_s1_pilot2", "DQN from scratch", False),
    ("live_s1_ppo_pilot", "PPO from scratch", False),
    ("live_s1_g099", "DQN, gamma 0.99", False),
    ("live_s1_bc_bconly", "Cloned actuated (no RL)", True),
    ("live_s1_bc_ck400k", "Clone + PPO fine-tune (400k)", True),
]
# the policy is frozen during the critic warm-up, so the model at 200k acts exactly like the clone
TRAJ = [(0, "live_s1_bc_bconly"), (200, "live_s1_bc_bconly"), (250, "live_s1_bc_ck250k"), (300, "live_s1_bc_ck300k"),
        (400, "live_s1_bc_ck400k"), (500, "live_s1_bc_ck500k"), (600, "live_s1_bc_ck600k"),
        (800, "live_s1_bc_ck800k"), (1200, "live_s1_bc_ck1200k"), (1500, "live_s1_bc")]


def day_means(base: Path, dates, metric: str) -> float:
    vals = []
    for d in dates:
        f = base / d.isoformat() / "summary.json"
        if f.exists():
            vals.append(json.loads(f.read_text(encoding="utf-8"))[metric])
    return float(np.mean(vals)) if len(vals) == len(dates) else float("nan")


def baseline(cfg, dates, ctrl: str, metric: str = "avg_wait_s") -> float:
    return day_means(cfg.abs_path(Path("results/phase1")) / ctrl, dates, metric)


def ref_lines(ax, cfg, dates, horizontal: bool = True) -> None:
    for ctrl in ("actuated", "fixed"):
        v = baseline(cfg, dates, ctrl)
        (ax.axhline if horizontal else ax.axvline)(v, color=PALETTE[ctrl], lw=1.2, ls="--")
        if horizontal:
            ax.text(ax.get_xlim()[1], v, f" {NAME[ctrl]} {v:.1f} s", color=TEXT2, va="center", fontsize=9)
        else:
            left = ctrl == "actuated"     # label above the bars: actuated left of its line, fixed-time right
            ax.text(v + (-0.6 if left else 0.6), ax.get_ylim()[1] - 0.05, f"{NAME[ctrl]} {v:.1f} s",
                    color=TEXT2, ha="right" if left else "left", va="top", fontsize=8.5)


def plot_pilots(cfg, dates, out: Path) -> None:
    res = cfg.abs_path(cfg.paths.results_dir)
    rows = [(lab, day_means(res / f"rl_{m}", dates, "avg_wait_s"), warm) for m, lab, warm in PILOTS]
    rows = [r for r in rows if not np.isnan(r[1])]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(9, 3.8))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[1] for r in rows], color=[PALETTE["live"] if r[2] else NEUTRAL for r in rows], height=0.6,
            edgecolor="white", linewidth=2)
    for yi, r in zip(y, rows):
        ax.text(1, yi, f"{r[1]:.1f} s", va="center", color="white", fontsize=9, fontweight="bold")
    ax.set_yticks(y, [r[0] for r in rows])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Average wait per vehicle, mean over val days (s)")
    ax.set_xlim(0, max(r[1] for r in rows) * 1.08)
    ax.set_ylim(-0.5, len(rows) + 0.1)
    ref_lines(ax, cfg, dates, horizontal=False)
    ax.set_title("Live-only RL pilots (seed 1): learning from scratch vs warm start from actuated", loc="left")
    fig.savefig(out / "pilots.png")
    plt.close(fig)


def plot_trajectory(cfg, dates, out: Path) -> None:
    res = cfg.abs_path(cfg.paths.results_dir)
    pts = [(k, day_means(res / f"rl_{m}", dates, "avg_wait_s")) for k, m in TRAJ]
    pts = [p for p in pts if not np.isnan(p[1])]
    if len(pts) < 2:
        return
    fig, ax = plt.subplots(figsize=(9, 4))
    x, v = zip(*pts)
    ax.plot(x, v, color=PALETTE["live"], marker="o", ms=6, mec="white", mew=1.5, label="RL live-only (seed 1)")
    ax.axvspan(0, cfg.rl.agent.bc.critic_warmup_steps / 1000, color="#f0f0f0", lw=0)
    ax.text(5, max(v), "critic warm-up\n(policy frozen)", color=TEXT2, fontsize=8.5, va="top")
    sel = cfg.rl.agent.bc.select_checkpoints
    ax.axvspan(min(sel) / 1000, max(sel) / 1000, color="#e3f5ef", lw=0)
    ax.text(min(sel) / 1000 + 5, max(v), "checkpoints compared\nfor early stopping", color=TEXT2, fontsize=8.5,
            va="top")
    ax.set_xlim(-30, 1550)
    ref_lines(ax, cfg, dates)
    ax.set_xlabel("PPO fine-tuning steps after cloning (thousands)")
    ax.set_ylabel("Average wait, val days (s)")
    ax.set_title("Fine-tuning the cloned policy: improves early, drifts later", loc="left")
    fig.savefig(out / "finetune_trajectory.png")
    plt.close(fig)


def plot_training(cfg, tag: str, out: Path) -> None:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    runs = Path(cfg.abs_path(Path("runs")))
    demo = cfg.abs_path(cfg.paths.results_dir) / "demos" / "actuated.json"
    fig, ax = plt.subplots(figsize=(9, 4))
    any_line = False
    for v in cfg.rl.state.variants:
        curves = []
        for s in cfg.rl.agent.seeds:
            dirs = sorted(runs.glob(f"{v}_s{s}_{tag}_*"))
            if not dirs:
                continue
            ea = EventAccumulator(str(dirs[-1]))
            ea.Reload()
            if "rollout/ep_rew_mean" not in ea.Tags()["scalars"]:
                continue
            sc = ea.Scalars("rollout/ep_rew_mean")
            c = pd.Series([e.value for e in sc], index=[e.step for e in sc]).rolling(10, min_periods=1).mean()
            curves.append(c)
            ax.plot(c.index / 1000, c.values, color=PALETTE[v], lw=0.8, alpha=0.35)
        if curves:
            m = pd.concat(curves, axis=1).mean(axis=1).dropna()
            ax.plot(m.index / 1000, m.values, color=PALETTE[v], lw=2, label=f"{NAME[v]} (mean of {len(curves)} seeds)")
            any_line = True
    if not any_line:
        plt.close(fig)
        return
    if demo.exists():
        r = json.loads(demo.read_text(encoding="utf-8"))["mean_episode_return"]
        ax.axhline(r, color=PALETTE["actuated"], lw=1.2, ls="--")
        ax.text(ax.get_xlim()[1], r, f" Actuated\n (demonstrations)", color=TEXT2, va="center", fontsize=9)
    ax.set_xlabel("Training steps (thousands)")
    ax.set_ylabel("Episode return (2-h episodes)")
    ax.set_title("Training reward (rolling mean; thin lines = single seeds)\n"
                 "Each seed gives every variant the same episode sequence, so the shared waves are episode "
                 "difficulty, not learning", loc="left", fontsize=9.5)
    ax.legend(loc="lower right")
    fig.savefig(out / "training_curves.png")
    plt.close(fig)


def plot_variants(cfg, tag: str, out: Path) -> None:
    f = cfg.abs_path(cfg.paths.results_dir) / f"eval_val_{tag}_best.csv"
    if not f.exists():
        return
    df = pd.read_csv(f)
    df["who"] = df["controller"].str.replace("rl_", "", regex=False)
    order = [w for w in ("fixed", "actuated", "live", "forecast", "hybrid") if w in set(df["who"])]
    metrics = [("avg_wait_s", "Average wait (s)"), ("onset_avg_wait_s", "Wait around peak onsets (s)"),
               ("max_wait_any_s", "Worst single wait (s)")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(13, 4.4))
    for ax, (m, lab) in zip(axes, metrics):
        for i, w in enumerate(order):
            sub = df[df["who"] == w]
            per_seed = sub.groupby(sub["seed"].fillna(-1))[m].mean()
            ax.bar(i, per_seed.mean(), color=PALETTE[w], width=0.7, edgecolor="white", linewidth=2)
            if len(per_seed) > 1:
                ax.errorbar(i, per_seed.mean(), yerr=per_seed.std(), color=TEXT, capsize=4, lw=1.2)
                ax.scatter(np.full(len(per_seed), i) + np.linspace(-0.15, 0.15, len(per_seed)), per_seed.values,
                           s=14, color=TEXT, zorder=3)
            val = per_seed.mean()
            ax.text(i, val / 2, f"{val:.0f}" if val >= 100 else f"{val:.1f}", ha="center", color="white",
                    fontsize=9, fontweight="bold")
        ax.set_xticks(range(len(order)), [SHORT[w] for w in order], fontsize=9)
        ax.grid(axis="x", visible=False)
        ax.set_title(lab, loc="left")
    fig.suptitle("Val days: baselines vs RL variants (bars = mean over seeds, dots = single seeds, "
                 "whiskers = sd)", color=TEXT, fontweight="bold", x=0.01, ha="left", y=1.02)
    fig.savefig(out / "variants_val.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/phase4.yaml")
    ap.add_argument("--tag", default="rd600")
    args = ap.parse_args()
    cfg = load_experiment(args.config)
    dates = select_dates(cfg.demand, "val")
    out = cfg.abs_path(cfg.paths.results_dir) / "plots"
    out.mkdir(parents=True, exist_ok=True)
    plot_pilots(cfg, dates, out)
    plot_trajectory(cfg, dates, out)
    plot_training(cfg, args.tag, out)
    plot_variants(cfg, args.tag, out)
    print(f"plots -> {out}")


if __name__ == "__main__":
    main()
