"""Live run for the dashboard: a trained agent controls one day (or part of it) at N x real time,
writing every decision to a plain JSONL the dashboard reads while it grows.

Usage (the dashboard's Live page starts this for you):
  python scripts/live_run.py --config configs/dashboard.yaml [--scenario event] [--model hybrid_s1_rd600_best]
                             [--day 2026-02-10] [--begin 17:00] [--end 19:30] [--speed 10] [--gui]
Same days, incidents, camera seed, safety layer and fallback as Phase 5; only the pacing differs.
Output: results/live/<timestamp>_<model>_<day>/ (meta.json, status.json, decisions.jsonl, run files).
A file named STOP in that folder ends the run.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src  # noqa: E402,F401
from src.common.config import load_experiment  # noqa: E402
from src.dashboard.config import hhmm, load_dashboard  # noqa: E402
from src.env.live import LivePacer, LiveStopped, write_status  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/dashboard.yaml")
    ap.add_argument("--scenario")
    ap.add_argument("--model")
    ap.add_argument("--day")
    ap.add_argument("--begin")
    ap.add_argument("--end")
    ap.add_argument("--speed", type=float)
    ap.add_argument("--gui", action="store_true", default=None)
    ap.add_argument("--out", help="live folder (default: new folder under live.out_dir)")
    a = ap.parse_args()

    dcfg = load_dashboard(a.config)
    lv = dcfg.live
    scenario = a.scenario or lv.scenario
    model_name = a.model or lv.model
    day = a.day or lv.day
    begin, end = hhmm(a.begin or lv.begin), hhmm(a.end or lv.end)
    speed = a.speed or lv.speed
    gui = lv.gui if a.gui is None else a.gui
    if end <= begin:
        raise SystemExit("--end must be after --begin")

    from stable_baselines3 import DQN, PPO

    from src.agents.rl_controller import RLController
    from src.env.runner import SimulationRunner

    cfg = load_experiment(dcfg.abs(dcfg.scenarios[scenario]))
    cfg = cfg.model_copy(update={"run": cfg.run.model_copy(
        update={"gui": gui, "use_libsumo": not gui, "gui_delay_ms": 0})})
    mdir = cfg.models_dir() / model_name
    meta = json.loads((mdir / "meta.json").read_text(encoding="utf-8"))
    model = {"dqn": DQN, "ppo": PPO}[meta.get("algo", "dqn")].load(mdir / "model.zip", device="cpu")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = Path(a.out) if a.out else dcfg.abs(lv.out_dir) / f"{stamp}_{model_name}_{day}"
    folder.mkdir(parents=True, exist_ok=True)
    info = {"scenario": scenario, "model": model_name, "variant": meta["variant"], "day": day,
            "begin_s": begin, "end_s": end, "speed": speed, "gui": gui, "config": str(dcfg.scenarios[scenario]),
            "seed": cfg.seed, "started": stamp}
    (folder / "meta.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    write_status(folder, state="starting", t=begin, begin_s=begin, end_s=end, speed=speed)

    ctl = RLController(cfg, meta["variant"], model, f"rl_{model_name}", folder / "decisions.jsonl")
    pacer = LivePacer(folder, speed, begin, end)
    try:
        r = SimulationRunner(cfg, date.fromisoformat(day), ctl, begin_s=begin, end_s=end,
                             out_root=folder, hooks=[pacer]).run()
        print(f"finished: avg wait {r.summary['avg_wait_s']:.1f} s, teleports {r.summary['teleports']}")
    except LiveStopped as e:
        print(e)
    except Exception as e:                       # make the failure visible on the dashboard
        write_status(folder, state="error", error=repr(e), t=begin, begin_s=begin, end_s=end, speed=speed)
        raise


if __name__ == "__main__":
    main()
