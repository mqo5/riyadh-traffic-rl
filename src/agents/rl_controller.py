"""RLController: a trained agent as a Controller for the SimulationRunner (full-day evaluation).

Uses the same ControlHarness as training (camera, forecast + trust, safety layer, fallback, state),
so evaluation runs exactly what was trained. Every decision is written to the decision log with
the scores of ALL actions (DQN Q-values or PPO action probabilities).
The camera uses the experiment seed for the day, so every controller sees the same camera
conditions (outages, dust, glare) on the same day (hard rule 5).
"""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import torch

from src.common.config import ExperimentCfg
from src.demand.calendar import DayInfo
from src.env.gym_env import CameraHistory, load_forecaster
from src.env.harness import ControlHarness
from src.env.network import NetworkInfo
from src.env.reward import reward as compute_reward


def action_scores(model, vec: np.ndarray) -> tuple[int, list[float], str]:
    """Greedy action and the scores of all actions."""
    obs = torch.as_tensor(vec[None, :], dtype=torch.float32, device=model.device)
    with torch.no_grad():
        if hasattr(model, "q_net"):                       # DQN
            q = model.q_net(obs)[0].cpu().numpy()
            return int(np.argmax(q)), [float(x) for x in q], "q_values"
        dist = model.policy.get_distribution(obs)         # PPO / A2C
        p = dist.distribution.probs[0].cpu().numpy()
        return int(np.argmax(p)), [float(x) for x in p], "action_probs"


class RLController:
    def __init__(self, cfg: ExperimentCfg, variant: str, model, name: str, decision_log: Path | None = None,
                 forecast_ablation: str | None = None):
        """forecast_ablation: None (normal), or 'profile' / 'constant' (src/eval/ablation.py, Phase 5b)."""
        self.cfg = cfg
        self.forecast_ablation = forecast_ablation
        self.ablation = None
        self.variant = variant
        self.model = model
        self.name = name
        uses_fc = any(b in cfg.rl.state.variants[variant] for b in ("forecast", "trust"))
        self.forecaster, self.phi = load_forecaster(cfg) if uses_fc else (None, 1.0)
        self.history = CameraHistory(cfg, self.forecaster.calib if self.forecaster else 1.0)
        self.decision_log = decision_log
        self.harness: ControlHarness | None = None
        self._begin: float | None = None

    def on_start(self, traci, t: float, info: DayInfo, net: NetworkInfo) -> None:
        self.tc, self.net = traci, net
        self.harness = ControlHarness(self.cfg, self.variant, self.forecaster, self.phi, self.decision_log)
        prev = self.history.get(info.date - timedelta(days=1))
        self.harness.start(traci, t, info, net, camera_seed=self.cfg.seed, prev_day_cam=prev,
                           prefill_cam=None, agent_from=t)
        self._begin = t
        if self.forecast_ablation:
            from src.eval.ablation import ForecastAblation
            if self.forecaster is None or not self.harness.builder.uses_forecast:
                raise ValueError(f"variant {self.variant!r} has no forecast input to ablate")
            fc = self.forecaster.cfg
            self.ablation = ForecastAblation(self.forecast_ablation, self.harness.builder.names, list(net.approaches),
                                             fc.horizons_min, fc.window_min, self.cfg.rl.state.norm.forecast_vph,
                                             self.forecaster.profiles, info.day_type)

    def on_step(self, t: float) -> None:
        h = self.harness
        if t > self._begin:
            h.sim_step(t)
        if t <= self._begin or int(round(t)) % self.cfg.rl.env.decision_interval_s:
            return
        ctx = h.observe(t)
        if self.ablation is not None:
            self.ablation.apply(ctx.vector, t)      # the agent (and the decision log) see the replaced forecast
        parts = compute_reward(self.tc, self.net, self.cfg.rl.reward) if h.log else None
        if ctx.agent_in_control:
            a, scores, kind = self.choose(t, ctx)
            h.act(t, a, scores, kind, parts)
        else:
            h.act(t, None, None, None, parts)

    def choose(self, t: float, ctx) -> tuple[int, list[float] | None, str | None]:
        """The action at a decision time (a rule-based probe overrides this, see src/baselines/gap_out.py)."""
        return action_scores(self.model, ctx.vector)

    def summary(self) -> dict:
        h = self.harness
        out = {f"rl_{k}": v for k, v in h.counts.items()}
        out.update({f"rl_override_{k}": v for k, v in h.override_reasons.items()})
        return out

    def close(self) -> None:
        if self.harness:
            self.harness.close()
