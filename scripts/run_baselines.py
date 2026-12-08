"""Run baseline controllers over simulated days (parallel, one SUMO per worker).

Usage:
  python scripts/run_baselines.py --config configs/phase1.yaml
  python scripts/run_baselines.py --controller fixed --days 2026-01-05,2026-01-09 --no-incidents
Writes per-day outputs and results/phase1/summary_<run>.csv.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.baselines.actuated import ActuatedController  # noqa: E402
from src.baselines.fixed_time import FixedTimeController  # noqa: E402
from src.baselines.webster import compute_plans  # noqa: E402
from src.common.config import ExperimentCfg, load_experiment  # noqa: E402
from src.demand.calendar import select_dates  # noqa: E402
from src.env.runner import SimulationRunner, run_name  # noqa: E402


def make_controller(name: str, cfg: ExperimentCfg):
    if name == "fixed":
        return FixedTimeController(cfg.intersection, compute_plans(cfg.intersection, cfg.demand))
    if name == "actuated":
        return ActuatedController(cfg.intersection)
    raise ValueError(name)


def _job(config: str, controller: str, d: date, use_incidents: bool, begin: int | None, end: int | None) -> dict:
    cfg = load_experiment(config)
    r = SimulationRunner(cfg, d, make_controller(controller, cfg), use_incidents=use_incidents,
                         begin_s=begin, end_s=end).run()
    return r.summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--controller", default=None, help="fixed|actuated (default: all in config)")
    ap.add_argument("--days", default=None, help="all|train|val|test or comma-separated dates")
    ap.add_argument("--no-incidents", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--begin", type=int, default=None)
    ap.add_argument("--end", type=int, default=None)
    args = ap.parse_args()

    cfg = load_experiment(args.config)
    controllers = [args.controller] if args.controller else list(cfg.run.controllers)
    dates = select_dates(cfg.demand, args.days or cfg.run.days)
    use_inc = cfg.run.use_incidents and not args.no_incidents
    workers = args.workers or cfg.run.workers

    jobs = [(c, d) for c in controllers for d in dates]
    results: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_job, args.config, c, d, use_inc, args.begin, args.end): (c, d) for c, d in jobs}
        for f in as_completed(futs):
            c, d = futs[f]
            s = f.result()
            results.append(s)
            print(f"[{len(results):3d}/{len(jobs)}] {c:8s} {d} {s['label']:16s} wait={s['avg_wait_s']:6.1f}s "
                  f"queue={s['avg_queue_veh']:5.1f} thr={s['throughput_veh']:6d} "
                  f"teleports={s['teleports']} ({s['wall_s']:.0f}s)", flush=True)

    res = cfg.abs_path(cfg.paths.results_dir)
    df = pd.DataFrame(results).sort_values(["controller", "date"])
    for c in controllers:
        name = run_name(c, use_inc)
        sub = df[df["controller"] == c]
        path = res / f"summary_{name}.csv"
        if path.exists():  # merge with earlier runs of other days, newest wins
            old = pd.read_csv(path)
            old = old[~old["date"].isin(sub["date"])]
            sub = pd.concat([old, sub]).sort_values("date")
        sub.to_csv(path, index=False)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
