"""Watch a trained RL agent control the intersection in sumo-gui (viewer only, not an experiment).

Usage:
  python scripts/watch_rl.py --model hybrid_s1_rd600_best [--day 2026-02-02] [--begin 16:00] [--end 17:00]
                             [--delay 50] [--config configs/phase4.yaml]
Same day, incidents, camera noise and safety layer as the evaluation; only the display differs.
Output (logs, decisions) goes to results/<phase>/watch/, never over evaluation results.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src  # noqa: E402,F401
from src.common.config import load_experiment  # noqa: E402


def hhmm(s: str) -> int:
    h, m = s.split(":")
    return int(h) * 3600 + int(m) * 60


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/phase4.yaml")
    ap.add_argument("--model", required=True)
    ap.add_argument("--day", default="2026-02-02")
    ap.add_argument("--begin", default="16:00")
    ap.add_argument("--end", default="17:00")
    ap.add_argument("--delay", type=int, default=50, help="ms per simulation step in sumo-gui")
    args = ap.parse_args()

    from stable_baselines3 import DQN, PPO

    from src.agents.rl_controller import RLController
    from src.env.runner import SimulationRunner

    cfg = load_experiment(args.config)
    cfg = cfg.model_copy(update={"run": cfg.run.model_copy(
        update={"gui": True, "use_libsumo": False, "gui_delay_ms": args.delay})})
    mdir = cfg.models_dir() / args.model
    meta = json.loads((mdir / "meta.json").read_text(encoding="utf-8"))
    model = {"dqn": DQN, "ppo": PPO}[meta.get("algo", "dqn")].load(mdir / "model.zip", device="cpu")
    out = cfg.abs_path(cfg.paths.results_dir) / "watch"
    ctl = RLController(cfg, meta["variant"], model, f"rl_{args.model}", out / "decisions.jsonl.gz")
    r = SimulationRunner(cfg, date.fromisoformat(args.day), ctl, begin_s=hhmm(args.begin),
                         end_s=hhmm(args.end), out_root=out).run()
    print(f"avg wait {r.summary['avg_wait_s']:.1f} s, teleports {r.summary['teleports']}")


if __name__ == "__main__":
    main()
