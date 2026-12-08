"""Full-day evaluation of trained RL agents next to the Phase 1 baselines (same days, incidents,
camera conditions and metrics: hard rule 5). Shared by scripts/eval_rl.py and select_checkpoints.py."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from src.common.config import ExperimentCfg, load_experiment
from src.demand.calendar import day_info
from src.eval.peaks import run_peak_metrics

METRICS = ["avg_wait_s", "avg_time_loss_s", "avg_queue_veh", "throughput_veh", "max_wait_any_s",
           "mean_recovery_s", "teleports", "onset_avg_wait_s", "onset_avg_queue_veh", "onset_max_wait_s"]


def eval_job(config: str, model_name: str, d: date, log_decisions: bool, forecast_ablation: str | None = None,
             results_dir: str | None = None) -> dict:
    """Run one full day with a trained model (from results/<phase>/models/<model_name>).
    forecast_ablation / results_dir: Phase 5b ablation (run name gets the suffix _fc<mode>)."""
    import src  # noqa: F401
    from stable_baselines3 import DQN, PPO

    from src.agents.rl_controller import RLController
    from src.env.runner import SimulationRunner
    cfg = load_experiment(config)
    if results_dir is not None:
        cfg = cfg.model_copy(update={"paths": cfg.paths.model_copy(update={"results_dir": Path(results_dir)})})
    mdir = cfg.models_dir() / model_name
    meta = json.loads((mdir / "meta.json").read_text(encoding="utf-8"))
    model = {"dqn": DQN, "ppo": PPO}[meta.get("algo", "dqn")].load(mdir / "model.zip", device="cpu")
    name = f"rl_{model_name}" + (f"_fc{forecast_ablation}" if forecast_ablation else "")
    out = cfg.abs_path(cfg.paths.results_dir) / name / d.isoformat()
    ctl = RLController(cfg, meta["variant"], model, name, out / "decisions.jsonl.gz" if log_decisions else None,
                       forecast_ablation=forecast_ablation)
    r = SimulationRunner(cfg, d, ctl).run()
    s = dict(r.summary)
    s.update(run_peak_metrics(r.out_dir, day_info(d, cfg.demand), cfg.demand))
    s["model"] = model_name
    s["forecast_ablation"] = forecast_ablation
    (r.out_dir / "summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    return s


def baseline_rows(cfg: ExperimentCfg, dates: list[date]) -> list[dict]:
    """Baseline runs on the same days, from paths.baselines_dir (+ peak-onset metrics from their logs)."""
    rows = []
    p1 = cfg.abs_path(cfg.paths.baselines_dir)
    for ctrl in ("fixed", "actuated"):
        for d in dates:
            ddir = p1 / ctrl / d.isoformat()
            if not (ddir / "summary.json").exists():
                continue
            s = json.loads((ddir / "summary.json").read_text(encoding="utf-8"))
            s.update(run_peak_metrics(ddir, day_info(d, cfg.demand), cfg.demand))
            rows.append(s)
    return rows
