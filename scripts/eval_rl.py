"""Evaluate trained RL agents on full days with the Phase 1 runner, next to the baselines.

Same days, incidents, camera conditions and metrics as the baselines (hard rule 5).
Usage:
  python scripts/eval_rl.py --models live_s1 [hybrid_s1 ...] --days val
Writes results/phase4/<run>/<date>/ (steps, trips, decisions.jsonl.gz, summary) and
results/phase4/compare_<days>.csv (RL vs fixed vs actuated, incl. peak-onset metrics).
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.common.config import load_experiment  # noqa: E402
from src.demand.calendar import select_dates  # noqa: E402
from src.eval.rl_eval import METRICS, baseline_rows, eval_job  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/phase4.yaml")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--days", default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--no-decision-log", action="store_true")
    args = ap.parse_args()
    cfg = load_experiment(args.config)
    sel = args.days or cfg.run.days
    dates = select_dates(cfg.demand, sel)
    jobs = [(m, d) for m in args.models for d in dates]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers or cfg.run.workers) as ex:
        futs = {ex.submit(eval_job, args.config, m, d, not args.no_decision_log): (m, d) for m, d in jobs}
        for f in as_completed(futs):
            s = f.result()
            rows.append(s)
            print(f"{s['controller']:18s} {s['date']} {s['label']:16s} wait={s['avg_wait_s']:6.1f}s "
                  f"queue={s['avg_queue_veh']:5.1f} onset_wait={s.get('onset_avg_wait_s', float('nan')):6.1f}s "
                  f"overrides={s.get('rl_overrides', 0)} fallback_dec={s.get('rl_fallback_decisions', 0)} "
                  f"({s['wall_s']:.0f}s)", flush=True)
    rows += baseline_rows(cfg, dates)
    df = pd.DataFrame(rows)
    res = cfg.abs_path(cfg.paths.results_dir)
    tag = sel if isinstance(sel, str) else "custom"
    df.to_csv(res / f"eval_{tag}_{'_'.join(args.models)}.csv", index=False)
    cols = [c for c in METRICS if c in df.columns]
    table = df.groupby("controller")[cols].mean().round(2)
    table.to_csv(res / f"compare_{tag}_{'_'.join(args.models)}.csv")
    print("\nMean over days:\n" + table.to_string())


if __name__ == "__main__":
    main()
