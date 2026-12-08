"""Phase 5b forecast ablation runs (see configs/ablation_forecast.yaml and src/eval/ablation.py).

  python scripts/run_ablation.py --config configs/ablation_forecast.yaml [--workers 12] [--limit N]
Runs <variant> x seeds x modes x test days of every scenario. Resumable: runs whose summary.json
exists are skipped. --limit runs only the first N jobs (smoke test).
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402

from src.common.config import REPO_ROOT, load_experiment  # noqa: E402
from src.demand.calendar import select_dates  # noqa: E402
from src.eval.rl_eval import eval_job  # noqa: E402


def load(path: str) -> dict:
    p = Path(path)
    with open(p if p.is_absolute() else REPO_ROOT / p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def jobs_from(ab: dict) -> list[tuple[tuple, str]]:
    jobs = []
    for path in ab["scenarios"]:
        cfg = load_experiment(path)
        if cfg.seed != ab["seed"]:
            raise SystemExit(f"{path}: seed {cfg.seed} != ablation seed {ab['seed']}")
        sc = cfg.scenario.name
        out = Path(ab["results_dir"]) / sc
        for seed in cfg.rl.agent.seeds:
            model = f"{ab['variant']}_s{seed}_{ab['tag']}"
            if not (cfg.models_dir() / model / "model.zip").exists():
                raise SystemExit(f"missing model {model}")
            for mode in ab["modes"]:
                for d in select_dates(cfg.demand, cfg.run.days):
                    if (REPO_ROOT / out / f"rl_{model}_fc{mode}" / d.isoformat() / "summary.json").exists():
                        continue
                    jobs.append(((path, model, d, True, mode, str(out)), f"{sc}:{model}:{mode}"))
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/ablation_forecast.yaml")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    ab = load(a.config)
    jobs = jobs_from(ab)
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"{len(jobs)} runs to do", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers or ab["workers"]) as ex:
        futs = {ex.submit(eval_job, *args): lab for args, lab in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            s = f.result()
            print(f"[{i}/{len(jobs)}] {futs[f]:42s} {s['date']} wait={s['avg_wait_s']:6.1f}s "
                  f"teleports={s['teleports']} ({(time.perf_counter() - t0) / 60:.0f} min)", flush=True)


if __name__ == "__main__":
    main()
