"""Generate every simulated day: routes, rates, meta and incident schedule.

Usage: python scripts/generate_days.py --config configs/phase1.yaml [--days all|train|val|test]
Also writes data/days/index.csv (one row per day) and results/phase1/webster_plans.csv.
Scenario configs (configs/phase5_*.yaml) write to their own paths.days_dir: a heavy scenario
scales the known demand; an event scenario adds its unannounced events to the generated routes
only. Incidents are always sampled from the known demand, so they match across event versions.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.baselines.webster import compute_plans, plans_table  # noqa: E402
from src.common.config import generation_demand, load_experiment  # noqa: E402
from src.demand.calendar import select_dates  # noqa: E402
from src.demand.generator import generate_day  # noqa: E402
from src.demand.incidents import INCIDENTS_FILE, sample_schedule, save_schedule  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--days", default="all")
    ap.add_argument("--heavy", action="store_true",
                    help="heavy-demand variant (rl.heavy in the config): peaks scaled up, own days_dir")
    args = ap.parse_args()
    cfg = load_experiment(args.config)
    days_dir = cfg.abs_path(cfg.paths.days_dir)
    demand = cfg.demand            # what controllers and planners know
    if args.heavy:
        if cfg.rl is None:
            raise SystemExit("--heavy needs a config with an rl section (configs/phase4.yaml)")
        demand = cfg.demand.model_copy(update={"peak_boost": cfg.rl.heavy.peak_boost})
        days_dir = cfg.abs_path(cfg.rl.heavy.days_dir)
    gen = demand if args.heavy else generation_demand(cfg)   # + unannounced scenario events
    rows = []
    for d in select_dates(demand, args.days):
        out = days_dir / d.isoformat()
        meta = generate_day(d, gen, cfg.intersection, cfg.seed, out)
        incs = sample_schedule(d, cfg.incidents, demand, cfg.intersection, cfg.seed)
        save_schedule(incs, out / INCIDENTS_FILE)
        counts = pd.Series([c.type for c in incs]).value_counts().to_dict()
        rows.append({
            "date": meta["date"], "weekday": meta["weekday"], "label": meta["label"],
            "split": meta["split"], "n_vehicles": meta["n_vehicles"],
            "n_stalled": counts.get("stalled_vehicle", 0), "n_closure": counts.get("lane_closure", 0),
            "n_surge": counts.get("demand_surge", 0),
            "fajr": meta["prayers"]["fajr"], "dhuhr": meta["prayers"]["dhuhr"],
            "maghrib": meta["prayers"]["maghrib"], "isha": meta["prayers"]["isha"],
        })
        print(f"{meta['date']} {meta['weekday']} {meta['label']:16s} {meta['split']:5s} "
              f"vehicles={meta['n_vehicles']:6d} incidents={len(incs)}")
    index = pd.DataFrame(rows)
    index_path = days_dir / "index.csv"
    if index_path.exists():  # keep rows of days not regenerated this time
        old = pd.read_csv(index_path)
        index = pd.concat([old[~old["date"].isin(index["date"])], index]).sort_values("date")
    index.to_csv(index_path, index=False)

    if args.heavy:
        print(f"{len(index)} heavy days written to {days_dir}")
        return
    res = cfg.abs_path(cfg.paths.results_dir)
    res.mkdir(parents=True, exist_ok=True)
    plans = compute_plans(cfg.intersection, cfg.demand)
    plans_table(plans, [p.name for p in cfg.intersection.phases]).to_csv(res / "webster_plans.csv", index=False)
    print(f"\n{len(index)} days written to {days_dir}")


if __name__ == "__main__":
    main()
