"""Gymnasium environment for training: one 2-hour episode of a train day per reset.

Episode sampling (configs/rl.yaml env):
  - a random TRAIN day; with probability heavy_share its heavy-demand version
  - window: with probability peak_episode_share it starts 15-60 min before a recurring peak onset,
    otherwise uniformly between day_start_h and day_end_h - episode length
  - incidents re-sampled for every episode (fresh seed, per-episode Poisson rates)
  - camera conditions (outages, dust, glare) sampled with the same episode seed
The first `warmup_s` run under actuated control; the agent takes over at the next green start.
Actions (intersection.fixed_order, Riyadh): Discrete(2) = 0 keep the current road green,
1 move on to the next road in the fixed order. Otherwise Discrete(n_phases) = which phase should
be green. The safety layer can override either. Reward: src/env/reward.py.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import gymnasium as gym
import numpy as np

from src.common.config import ExperimentCfg, load_experiment
from src.common.seeding import sumo_seed
from src.demand.calendar import day_info, select_dates
from src.demand.generator import ROUTES_FILE
from src.demand.incidents import IncidentInjector, sample_schedule
from src.demand.profiles import expected_rates, peak_onsets
from src.env.harness import ControlHarness
from src.env.network import NetworkInfo
from src.env.reward import reward as compute_reward
from src.env.runner import traci_module
from src.forecast.data import MINUTES
from src.forecast.model import InflowForecaster

import sumolib


def load_forecaster(cfg: ExperimentCfg) -> tuple[InflowForecaster, float]:
    d = cfg.abs_path(cfg.forecast_model_dir)
    f = InflowForecaster.load(d, cfg.forecast.forecaster)
    phi = json.loads((d / "trust.json").read_text(encoding="utf-8"))["phi"]
    return f, phi


class CameraHistory:
    """Recorded (corrected) camera minutes per day from the Phase 3 cache, for forecast features."""

    def __init__(self, cfg: ExperimentCfg, calib: float):
        self.cfg = cfg
        self.calib = calib
        # no forecaster: no recorded history
        self.dir = cfg.abs_path(cfg.forecast_model_dir).parent / "cache" if cfg.forecast_model_dir else None
        self._mem: dict[date, np.ndarray | None] = {}

    def get(self, d: date) -> np.ndarray | None:
        if self.dir is None:
            return None
        if d not in self._mem:
            f = self.dir / f"{d.isoformat()}.npz"
            if not f.exists():
                self._mem[d] = None
            else:
                z = np.load(f)
                cov, raw = z["coverage"], z["cam_raw"]
                with np.errstate(divide="ignore", invalid="ignore"):
                    c = raw / cov / self.calib
                c[cov < self.cfg.forecast.forecaster.min_coverage] = np.nan
                self._mem[d] = c
        return self._mem[d]


def heavy_ratio(cfg: ExperimentCfg, d: date) -> np.ndarray:
    """Per-minute heavy/normal expected-demand ratio, to scale recorded history on heavy days."""
    normal = cfg.demand
    heavy = cfg.demand.model_copy(update={"peak_boost": cfg.rl.heavy.peak_boost})
    info = day_info(d, normal)
    a = expected_rates(info, normal)
    b = expected_rates(info, heavy)
    aps = list(normal.approaches)
    r = (b[aps].to_numpy() / np.maximum(a[aps].to_numpy(), 1e-9))
    return np.repeat(r, normal.noise.interval_min, axis=0)[:MINUTES]


def state_names(cfg: ExperimentCfg, variant: str, lanes: list[str], approaches: list[str]) -> list[str]:
    """Names of the state vector entries of a variant (same order as the harness builds them)."""
    from src.env.state import StateBuilder
    return StateBuilder(cfg.rl.state, variant, lanes, approaches, forecast_horizons(cfg),
                        len(cfg.intersection.phases)).names


def forecast_horizons(cfg: ExperimentCfg) -> list[int]:
    """Forecast horizons (min) of the state's forecast block; none without a forecaster section."""
    return cfg.forecast.forecaster.horizons_min if cfg.forecast is not None else []


class TrafficSignalEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: str | ExperimentCfg, variant: str, seed: int = 0,
                 dates: list[date] | None = None):
        super().__init__()
        self.cfg = load_experiment(config) if isinstance(config, str) else config
        self.variant = variant
        self.rl = self.cfg.rl
        self.dates = dates or select_dates(self.cfg.demand, "train")
        self.rng = np.random.default_rng(seed)
        self.net_dir = self.cfg.abs_path(self.cfg.paths.net_dir)
        self.net = NetworkInfo.load(self.net_dir)
        uses_fc = any(b in self.rl.state.variants[variant] for b in ("forecast", "trust"))
        self.forecaster, self.phi = load_forecaster(self.cfg) if uses_fc else (None, 1.0)
        self.history = CameraHistory(self.cfg, self.forecaster.calib if self.forecaster else 1.0)
        self.tc = None
        n_ph = len(self.cfg.intersection.phases)
        self.action_space = gym.spaces.Discrete(2 if self.cfg.intersection.fixed_order else n_ph)
        size = self._probe_state_size()
        self.observation_space = gym.spaces.Box(-5.0, 5.0, shape=(size,), dtype=np.float32)
        self.episode: dict = {}

    def _probe_state_size(self) -> int:
        lanes = [lane for a in self.net.approaches for lane in self.net.in_lanes[a]]
        return len(state_names(self.cfg, self.variant, lanes, list(self.net.approaches)))

    # -------------------------------------------------------------- episode sampling
    def sample_episode(self) -> dict:
        e = self.rl.env
        d = self.dates[int(self.rng.integers(len(self.dates)))]
        heavy = bool(self.rng.random() < e.heavy_share)
        info = day_info(d, self.cfg.demand)
        L = e.episode_len_s
        latest = min(e.day_end_h * 3600, 86400) - L
        onsets = [h * 3600 for h in peak_onsets(info, self.cfg.demand)]
        if onsets and self.rng.random() < e.peak_episode_share:
            on = onsets[int(self.rng.integers(len(onsets)))]
            start = on - self.rng.uniform(*e.peak_lead_min) * 60
        else:
            start = self.rng.uniform(e.day_start_h * 3600, latest)
        start = float(np.clip(round(start / e.decision_interval_s) * e.decision_interval_s,
                              e.warmup_s, latest))
        return {"date": d, "heavy": heavy, "start_s": int(start), "end_s": int(start + L),
                "begin_s": int(start - e.warmup_s), "seed": int(self.rng.integers(2**31 - 1))}

    def _episode_incidents(self, ep: dict):
        e = self.rl.env.incidents_per_episode
        inc = self.cfg.incidents.model_copy(update={
            "active_window_h": (ep["start_s"] / 3600, (ep["end_s"] - 600) / 3600),
            "stalled_vehicle": self.cfg.incidents.stalled_vehicle.model_copy(update={"rate_per_day": e.stalled_vehicle}),
            "lane_closure": self.cfg.incidents.lane_closure.model_copy(update={"rate_per_day": e.lane_closure}),
            "demand_surge": self.cfg.incidents.demand_surge.model_copy(update={"rate_per_day": e.demand_surge}),
        })
        demand = self.cfg.demand if not ep["heavy"] else \
            self.cfg.demand.model_copy(update={"peak_boost": self.rl.heavy.peak_boost})
        return sample_schedule(ep["date"], inc, demand, self.cfg.intersection, ep["seed"])

    # -------------------------------------------------------------- gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        ep = (options or {}).get("episode") or self.sample_episode()
        self.start_episode(ep, agent_from=ep["start_s"])
        # run until the agent is in control (warm-up + handover at a green start)
        while True:
            ctx = self._advance()
            if ctx.agent_in_control or self.t >= ep["end_s"]:
                return ctx.vector, {"episode": {**ep, "date": ep["date"].isoformat()}}
            self.harness.act(self.t, None)

    def start_episode(self, ep: dict, agent_from: float) -> None:
        """Start SUMO, incidents and the harness for an episode (actuated in control until agent_from;
        agent_from=inf keeps SUMO actuated in control, used to record demonstrations)."""
        self._close_sim()
        self.episode = ep
        d = ep["date"]
        info = day_info(d, self.cfg.demand)
        days_dir = self.cfg.abs_path(self.rl.heavy.days_dir if ep["heavy"] else self.cfg.paths.days_dir)
        sim = self.cfg.intersection.sim
        self.tc = traci_module(True, False)
        self.tc.start([
            sumolib.checkBinary("sumo"), "-n", str(self.net_dir / self.net.net_file),
            "-r", str(days_dir / d.isoformat() / ROUTES_FILE),
            "-a", f"{self.net_dir / self.net.tls_file},{self.net_dir / self.net.det_file}",
            "--begin", str(ep["begin_s"]), "--end", str(ep["end_s"] + 60),
            "--step-length", str(sim.step_length_s), "--seed", str(sumo_seed(ep["seed"], d)),
            "--time-to-teleport", str(sim.time_to_teleport_s),
            "--waiting-time-memory", str(sim.waiting_time_memory_s),
            "--no-step-log", "true", "--no-warnings", "true", "--duration-log.disable", "true",
        ])
        self.injector = IncidentInjector(self._episode_incidents(ep), self.cfg.intersection,
                                         self.net, self.tc)
        self.injector.setup()
        prev = self.history.get(date.fromordinal(d.toordinal() - 1))
        today = self.history.get(d)
        if today is not None and ep["heavy"]:
            today = today * heavy_ratio(self.cfg, d)
        self.harness = ControlHarness(self.cfg, self.variant, self.forecaster, self.phi)
        t = self.tc.simulation.getTime()
        self.harness.start(self.tc, t, info, self.net, ep["seed"], prev, today, agent_from=agent_from)
        self.t = t

    def _advance(self, on_second=None):
        """Simulate one decision interval, then observe. on_second(t) is called after every second."""
        for _ in range(self.rl.env.decision_interval_s):
            self.tc.simulationStep()
            self.t = self.tc.simulation.getTime()
            self.injector.step(self.t)
            self.harness.sim_step(self.t)
            if on_second is not None:
                on_second(self.t)
        return self.harness.observe(self.t)

    def step(self, action):
        self.harness.act(self.t, int(action))
        ctx = self._advance()
        parts = compute_reward(self.tc, self.net, self.rl.reward)
        truncated = self.t >= self.episode["end_s"]
        info = {"mode": ctx.mode, "agent_in_control": ctx.agent_in_control, "queue": parts.queue,
                "reward_queue": parts.queue_term, "reward_fairness": parts.fairness_term}
        if truncated:
            info["harness_counts"] = dict(self.harness.counts)
            info["override_reasons"] = dict(self.harness.override_reasons)
        return ctx.vector, float(parts.total), False, truncated, info

    def _close_sim(self) -> None:
        if self.tc is not None:
            try:
                self.tc.close()
            except Exception:
                pass
            self.tc = None

    def close(self) -> None:
        self._close_sim()
