"""Early stopping on val days: pick the best checkpoint of every (variant, seed) run, same rule for all.

Usage:
  python scripts/select_checkpoints.py --config configs/phase4.yaml --tag rd600 [--workers 14]
For each run <variant>_s<seed>_<tag>, the checkpoints in rl.agent.bc.select_checkpoints (0 = the clone
before PPO) are run on
the val days (full days, same incidents/camera as the baselines) and the one with the lowest mean
rl.agent.bc.select_metric is copied to models/<run>_best/. Writes
  results/phase4/selection_<tag>.csv      every checkpoint's mean metrics (+ which one was chosen)
  results/phase4/eval_val_<tag>_best.csv  per-day rows of the chosen checkpoints + baselines
  results/phase4/compare_val_<tag>.csv    per variant: mean and sd over seeds, next to the baselines
Note: val numbers of the chosen checkpoints are slightly optimistic (chosen on these days);
the unbiased comparison is on the held-out test days (Phase 5).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.common.config import load_experiment  # noqa: E402
from src.demand.calendar import select_dates  # noqa: E402
from src.eval.rl_eval import METRICS, baseline_rows, eval_job  # noqa: E402


def checkpoint_model(models: Path, run: str, k: int) -> str:
    """Make checkpoint k of a run loadable like a model (model.zip + meta.json).
    k = 0 is the cloned policy before any PPO step (<run>_bconly, saved by train_rl.py)."""
    if k == 0:
        return f"{run}_bconly"
    name = f"{run}_ck{k // 1000}k"
    d = models / name
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy2(models / run / "checkpoints" / f"model_{k}_steps.zip", d / "model.zip")
    meta = json.loads((models / run / "meta.json").read_text(encoding="utf-8"))
    meta.update({"timesteps": k, "checkpoint_of": run})
    (d / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return name


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/phase4.yaml")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--days", default="val")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    cfg = load_experiment(args.config)
    bc = cfg.rl.agent.bc
    res = cfg.abs_path(cfg.paths.results_dir)
    models = res / "models"
    dates = select_dates(cfg.demand, args.days)
    runs = [(v, s, f"{v}_s{s}_{args.tag}") for v in cfg.rl.state.variants for s in cfg.rl.agent.seeds]
    runs = [r for r in runs if (models / r[2] / "meta.json").exists()]
    cks = {(run, k): checkpoint_model(models, run, k) for _, _, run in runs for k in bc.select_checkpoints}

    # Resume: a (checkpoint, day) whose full-day run already finished is read back, not re-simulated.
    # eval_job writes summary.json with the "model" key only after the whole day ran, so a run that
    # was interrupted midway has no such summary and is simulated again from the start.
    rows, todo = [], []
    for m in cks.values():
        for d in dates:
            f = res / f"rl_{m}" / d.isoformat() / "summary.json"
            s = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
            if s.get("model") == m:
                rows.append(s)
            else:
                todo.append((m, d))
    n_all = len(cks) * len(dates)
    if rows:
        print(f"resuming: {len(rows)} of {n_all} runs already done", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers or cfg.run.workers) as ex:
        futs = [ex.submit(eval_job, args.config, m, d, False) for m, d in todo]
        for i, f in enumerate(as_completed(futs), len(rows) + 1):
            s = f.result()
            rows.append(s)
            print(f"[{i}/{n_all}] {s['model']:28s} {s['date']} wait={s['avg_wait_s']:6.1f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(res / f"checkpoints_{args.days}_{args.tag}.csv", index=False)   # raw per-day rows first

    sel_rows, best_days = [], []
    for v, s, run in runs:
        means = {k: df[df["model"] == cks[(run, k)]][METRICS].mean() for k in bc.select_checkpoints}
        best = min(means, key=lambda k: means[k][bc.select_metric])
        for k, m in means.items():
            sel_rows.append({"variant": v, "seed": s, "run": run, "checkpoint": k, "chosen": k == best, **m.to_dict()})
        dst = models / f"{run}_best"
        dst.mkdir(parents=True, exist_ok=True)
        src = models / cks[(run, best)]
        shutil.copy2(src / "model.zip", dst / "model.zip")
        meta = json.loads((src / "meta.json").read_text(encoding="utf-8"))
        meta.update({"selected_checkpoint": best, "selection_metric": bc.select_metric, "selection_days": args.days})
        (dst / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        b = df[df["model"] == cks[(run, best)]].copy()
        b["variant"], b["seed"], b["controller"] = v, s, f"rl_{v}"
        best_days.append(b)
        print(f"{run}: best checkpoint {best} ({bc.select_metric} {means[best][bc.select_metric]:.2f})", flush=True)

    sel = pd.DataFrame(sel_rows)
    sel.to_csv(res / f"selection_{args.tag}.csv", index=False)
    days = pd.concat(best_days + [pd.DataFrame(baseline_rows(cfg, dates))], ignore_index=True)
    days.to_csv(res / f"eval_{args.days}_{args.tag}_best.csv", index=False)
    per_seed = days.groupby(["controller", "seed"], dropna=False)[METRICS].mean()
    table = per_seed.groupby("controller")[METRICS].agg(["mean", "std"]).round(2)
    table.to_csv(res / f"compare_{args.days}_{args.tag}.csv")
    show = per_seed.groupby("controller")[["avg_wait_s", "avg_queue_veh", "max_wait_any_s",
                                           "onset_avg_wait_s", "onset_max_wait_s"]].agg(["mean", "std"]).round(2)
    print("\nMean (sd over seeds) on", args.days, "days:\n" + show.to_string())


if __name__ == "__main__":
    main()
