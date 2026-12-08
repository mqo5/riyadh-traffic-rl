"""Phase 5 runs: every controller on the held-out test days of every scenario (hard rule 5).

Usage:
  python scripts/run_phase5.py --configs configs/phase5.yaml configs/phase5_heavy.yaml \
      configs/phase5_event.yaml --tag rd600_best [--workers 14]
Per scenario config: fixed + actuated (run.controllers) and the frozen agents
<variant>_s<seed>_<tag> for every variant x seed in rl.yaml, on run.days, with decision logs.
Outputs go to <results_dir>/<controller or rl_model>/<date>/ (summary.json, steps, trips,
decisions.jsonl.gz). Runs whose summary.json exists are skipped, so the driver can be restarted.
All jobs share one worker pool. Analysis: scripts/analyze_phase5.py.
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_baselines import _job as baseline_job  # noqa: E402
from src.common.config import load_experiment  # noqa: E402
from src.demand.calendar import select_dates  # noqa: E402
from src.env.runner import run_name  # noqa: E402
from src.eval.rl_eval import eval_job  # noqa: E402


def model_names(cfg, tag: str, variants: list[str] | None = None) -> list[str]:
    return [f"{v}_s{s}_{tag}" for v in (variants or cfg.rl.state.variants) for s in cfg.rl.agent.seeds]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--tag", default="rd600_best")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--variants", nargs="*", default=None, help="subset of rl.state.variants (default: all)")
    args = ap.parse_args()

    jobs = []   # (fn, args, label)
    for path in args.configs:
        cfg = load_experiment(path)
        res = cfg.abs_path(cfg.paths.results_dir)
        sc = cfg.scenario.name if cfg.scenario else Path(path).stem
        dates = select_dates(cfg.demand, cfg.run.days)
        for m in model_names(cfg, args.tag, args.variants):
            if not (cfg.models_dir() / m / "model.zip").exists():
                raise SystemExit(f"missing model {m} in {cfg.models_dir()}")
        for c in cfg.run.controllers:   # baselines first: they are short
            for d in dates:
                if not (res / run_name(c, cfg.run.use_incidents) / d.isoformat() / "summary.json").exists():
                    jobs.append((baseline_job, (path, c, d, cfg.run.use_incidents, None, None), f"{sc}:{c}"))
        for m in model_names(cfg, args.tag, args.variants):
            for d in dates:
                if not (res / f"rl_{m}" / d.isoformat() / "summary.json").exists():
                    jobs.append((eval_job, (path, m, d, True), f"{sc}:{m}"))
    print(f"{len(jobs)} runs to do", flush=True)
    t0 = time.perf_counter()
    workers = args.workers or load_experiment(args.configs[0]).run.workers
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, *a): lab for fn, a, lab in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            s = f.result()
            print(f"[{i}/{len(jobs)}] {futs[f]:32s} {s['date']} wait={s['avg_wait_s']:6.1f}s "
                  f"queue={s['avg_queue_veh']:5.1f} teleports={s['teleports']} "
                  f"({(time.perf_counter() - t0) / 60:.0f} min)", flush=True)


if __name__ == "__main__":
    main()
