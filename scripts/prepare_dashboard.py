"""Build the dashboard caches up front (optional; the dashboard builds them on first use otherwise).

  python scripts/prepare_dashboard.py --config configs/dashboard.yaml [--all] [--workers 8]
Always builds the sensitivity reference (typical input values) for each RL variant.
--all also converts every Phase 5 decision log to the flat cached table (about 1-2 s per run-day).
Caches go to cache_dir (configs/dashboard.yaml) and can be deleted and rebuilt at any time.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src  # noqa: E402,F401
from src.dashboard.config import load_dashboard  # noqa: E402
from src.dashboard.data import Store, parse_run  # noqa: E402


def _one(args: tuple[str, str, str, str]) -> str:
    cfg_path, sc, run, day = args
    Store(load_dashboard(cfg_path)).decisions(sc, run, day)
    return f"{sc}/{run}/{day}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/dashboard.yaml")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cfg = load_dashboard(a.config)
    store = Store(cfg)
    sc = cfg.explain.reference_scenario
    for run in store.runs(sc):
        info = parse_run(run)
        if info.model and info.seed == cfg.explain.reference_seed:
            tag = run.split(f"_s{info.seed}_", 1)[1]
            _, _, source = store.reference(info.kind, tag)
            print(f"reference {info.kind}: {source}")
    if not a.all:
        return
    jobs = [(a.config, s, r, d) for s in cfg.scenarios for r in store.runs(s) if parse_run(r).model
            for d in store.days(s, r) if store.has_decisions(s, r, d)]
    print(f"caching {len(jobs)} decision logs with {a.workers} workers ...")
    with ProcessPoolExecutor(a.workers) as ex:
        for k, name in enumerate(ex.map(_one, jobs), start=1):
            if k % 25 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} {name}", flush=True)


if __name__ == "__main__":
    main()
