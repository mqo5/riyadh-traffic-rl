"""Train every state variant x seed with the same method and budget (hard rule 5).

Usage:
  python scripts/train_all.py --config configs/phase4.yaml --init bc --tag rd600 [--parallel 2]
Runs scripts/train_rl.py for each (variant, seed) in rl.state.variants x rl.agent.seeds,
`--parallel` at a time; logs to results/phase4/logs/train_<variant>_s<seed>_<tag>.log.
Runs whose model.zip already exists are skipped (so the driver can be restarted).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.config import load_experiment  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/phase4.yaml")
    ap.add_argument("--init", default="bc", choices=["scratch", "bc"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--variants", nargs="*", default=None)
    args = ap.parse_args()
    cfg = load_experiment(args.config)
    res = cfg.abs_path(cfg.paths.results_dir)
    (res / "logs").mkdir(parents=True, exist_ok=True)
    variants = args.variants or list(cfg.rl.state.variants)
    jobs = [(v, s) for s in cfg.rl.agent.seeds for v in variants]
    running: list[tuple[str, subprocess.Popen, object, float]] = []
    t0 = time.perf_counter()
    while jobs or running:
        while jobs and len(running) < args.parallel:
            v, s = jobs.pop(0)
            name = f"{v}_s{s}_{args.tag}"
            if (res / "models" / name / "model.zip").exists():
                print(f"skip {name} (already trained)", flush=True)
                continue
            log = open(res / "logs" / f"train_{name}.log", "w", encoding="utf-8")
            cmd = [sys.executable, "-u", "scripts/train_rl.py", "--config", args.config, "--variant", v,
                   "--seed", str(s), "--init", args.init, "--tag", args.tag]
            running.append((name, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                                   cwd=cfg.abs_path(Path("."))), log, time.perf_counter()))
            print(f"start {name}", flush=True)
        time.sleep(10)
        for item in list(running):
            name, proc, log, ts = item
            if proc.poll() is not None:
                log.close()
                running.remove(item)
                status = "done" if proc.returncode == 0 else f"FAILED (exit {proc.returncode})"
                print(f"{status} {name} in {(time.perf_counter() - ts) / 60:.1f} min "
                      f"(total {(time.perf_counter() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
