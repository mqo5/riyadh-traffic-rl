"""Evaluate the simulated camera (SimObservationSource) against ground truth.

Runs the configured controller (actuated by default) on the configured days with the simulated
camera attached, then writes per-day observation logs and results/phase2/obs_summary.csv.

Usage: python scripts/eval_observation.py --config configs/phase2.yaml [--days ...] [--begin s --end s]
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from scripts.run_baselines import make_controller  # noqa: E402
from src.common.config import load_experiment  # noqa: E402
from src.demand.calendar import select_dates  # noqa: E402
from src.env.runner import SimulationRunner  # noqa: E402
from src.eval.obs_eval import ObservationRecorder  # noqa: E402


def _job(config: str, controller: str, d: date, begin: int | None, end: int | None) -> dict:
    cfg = load_experiment(config)
    r = SimulationRunner(cfg, d, make_controller(controller, cfg), begin_s=begin, end_s=end,
                         hooks=[ObservationRecorder(cfg)]).run()
    return r.summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/phase2.yaml")
    ap.add_argument("--controller", default=None)
    ap.add_argument("--days", default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--begin", type=int, default=None)
    ap.add_argument("--end", type=int, default=None)
    args = ap.parse_args()
    cfg = load_experiment(args.config)
    controller = args.controller or cfg.run.controllers[0]
    dates = select_dates(cfg.demand, args.days or cfg.run.days)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers or cfg.run.workers) as ex:
        futs = {ex.submit(_job, args.config, controller, d, args.begin, args.end): d for d in dates}
        for f in as_completed(futs):
            s = f.result()
            results.append(s)
            print(f"{s['date']} {s['label']:16s} avail={s['obs_availability']:.3f} "
                  f"count_mae={s['obs_count_mae']:.2f} queue_mae={s['obs_queue_mae']:.2f} "
                  f"flow_in_wape={s['obs_flow_in_wape']:.3f} "
                  f"inc_recall_zone={s['obs_incident_recall_in_zone']:.2f} ({s['wall_s']:.0f}s)", flush=True)
    res = cfg.abs_path(cfg.paths.results_dir)
    res.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results).sort_values("date")
    cols = ["date", "label", "controller"] + [c for c in df.columns if c.startswith("obs_")]
    df = df[cols]
    path = res / "obs_summary.csv"
    if path.exists():  # merge with earlier runs of other days, newest wins
        old = pd.read_csv(path)
        df = pd.concat([old[~old["date"].isin(df["date"])], df]).sort_values("date")
    df.to_csv(path, index=False)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
