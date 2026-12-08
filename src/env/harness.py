"""ControlHarness: everything between SUMO and the agent, shared by training (gym env) and
evaluation (RLController in the SimulationRunner), so the agent behaves identically in both.

  camera (SimObservationSource) -> forecast pipeline + trust gate -> state vector
  agent action -> safety layer -> signal timer        (fallback manager may hand over to actuated)
  every decision -> decision log (optional)

Call order (both in the env and in the runner):
  sim_step(t)  after every simulation second
  observe(t)   at every decision time -> state vector (and context)
  act(t, a)    right after observe; a is the agent's action (ignored when not in control):
               fixed order (Riyadh): 0 = keep the current road green, 1 = next road;
               otherwise the requested phase
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.common.config import ExperimentCfg
from src.demand.calendar import DayInfo
from src.env.decision_log import DecisionLogger
from src.env.fallback import FallbackManager
from src.env.network import ACTUATED_PROGRAM, NetworkInfo
from src.env.reward import RewardParts
from src.env.safety_layer import PhaseTracker, SafetyDecision, SafetyLayer
from src.env.signal import SignalTimer
from src.env.state import StateBuilder
from src.forecast.model import InflowForecaster
from src.forecast.online import ForecastPipeline, ForecastState
from src.observation.base import IntersectionObservation
from src.observation.sim_source import SimObservationSource

MODES = ("forecast-driven", "reactive", "incident", "fallback")
ACTIONS_FIXED_ORDER = ("keep", "next")


@dataclass
class DecisionContext:
    t: float
    obs: IntersectionObservation
    forecast: ForecastState | None
    vector: np.ndarray
    mode: str
    fallback_reason: str | None
    agent_in_control: bool
    extra: dict = field(default_factory=dict)


class ControlHarness:
    def __init__(self, cfg: ExperimentCfg, variant: str, forecaster: InflowForecaster | None, phi: float,
                 decision_log: Path | None = None):
        self.cfg = cfg
        self.rl = cfg.rl
        self.variant = variant
        self.forecaster = forecaster
        self.phi = phi
        self.log = DecisionLogger(decision_log) if decision_log else None
        self.ctx: DecisionContext | None = None

    # -------------------------------------------------------------- lifecycle
    def start(self, traci, t: float, info: DayInfo, net: NetworkInfo, camera_seed: int,
              prev_day_cam: np.ndarray | None, prefill_cam: np.ndarray | None, agent_from: float) -> None:
        cfg = self.cfg
        self.tc, self.info, self.net = traci, info, net
        self.agent_from = agent_from
        n_ph = len(cfg.intersection.phases)
        self.camera = SimObservationSource(cfg.observation, cfg.intersection, net, traci, info, camera_seed)
        lanes = self.camera.lane_ids()
        self.builder = StateBuilder(self.rl.state, self.variant, lanes, list(net.approaches),
                                    cfg.forecast.forecaster.horizons_min if cfg.forecast else [], n_ph)
        self.pipeline = None
        if self.forecaster is not None:
            self.pipeline = ForecastPipeline(self.forecaster, cfg.forecast.trust, self.phi, info,
                                             list(net.approaches), cfg.intersection.in_lanes,
                                             cfg.observation.camera.interval_s, prev_day_cam)
            if prefill_cam is not None:
                self.pipeline.prefill(prefill_cam, int(t // 60))
        self.tracker = PhaseTracker(net, n_ph, t)
        self.timer = SignalTimer(cfg.intersection, net, traci)
        self.safety = SafetyLayer(cfg.intersection, self.rl.safety, self.rl.env.decision_interval_s)
        self.fallback = FallbackManager(self.rl.fallback, start_in_fallback=True)  # actuated until handover
        if cfg.harness_actuated_timing is not None:  # RL v2: warm-up / fallback / demos use tuned actuated
            from src.baselines.actuated import ActuatedTiming, check_timing, retime_actuated
            tm = ActuatedTiming(**cfg.harness_actuated_timing.model_dump())
            errs = check_timing(tm, cfg.intersection)
            if errs:
                raise ValueError(f"unsafe harness actuated timing: {errs}")
            retime_actuated(traci, net.tls_id, tm)
        traci.trafficlight.setProgram(net.tls_id, ACTUATED_PROGRAM)
        traci.trafficlight.setPhase(net.tls_id, 0)
        self.tracker.update(traci, t)
        self.counts = {"decisions": 0, "agent_decisions": 0, "overrides": 0, "fallback_decisions": 0}
        self.override_reasons: dict[str, int] = {}

    def close(self) -> None:
        if self.log:
            self.log.close()

    # -------------------------------------------------------------- per second
    def sim_step(self, t: float) -> None:
        self.camera.on_sim_step(t)
        mode = self.fallback.state.mode
        if mode in ("rl", "to_fallback"):
            self.timer.tick(t)
        started = self.tracker.update(self.tc, t)
        if started and mode == "to_fallback":       # hand over to SUMO actuated at this green start
            tls = self.net.tls_id
            self.tc.trafficlight.setProgram(tls, ACTUATED_PROGRAM)
            self.tc.trafficlight.setPhase(tls, self.net.python_phase_index(self.tracker.phase, "green"))
            # after a program switch SUMO's actuated logic does not restart its min-green clock:
            # hold this green for its minimum explicitly (found by tests/integration/test_rl_safety.py)
            self.tc.trafficlight.setPhaseDuration(tls, float(math.ceil(self.safety.min_green[self.tracker.phase])))
            self.fallback.handed_over()
        elif started and mode == "to_rl":            # the agent takes over at this green start
            self.timer.take_over(t, self.tracker.phase, t)
            self.fallback.handed_over()

    # -------------------------------------------------------------- per decision
    def observe(self, t: float) -> DecisionContext:
        obs = self.camera.observe(t)
        fstate = None
        if self.pipeline is not None:
            self.pipeline.observe(obs)
            fstate = self.pipeline.state
        fb = self.fallback.update(obs, allow_exit=t >= self.agent_from)
        in_fb = fb.mode != "rl"
        vec = self.builder.build(t, obs, fstate, self.tracker, self.info, in_fb)
        self.ctx = DecisionContext(t, obs, fstate, vec, self._mode(obs, fstate, in_fb), fb.reason,
                                   fb.mode == "rl")
        return self.ctx

    def _mode(self, obs: IntersectionObservation, fs: ForecastState | None, in_fb: bool) -> str:
        if in_fb:
            return "fallback"
        flagged = any(lo.valid and (lo.lane_blocked or lo.stopped_vehicle) for lo in obs.lanes.values())
        if flagged or (fs is not None and "trust" in self.builder.blocks and fs.trust.anomaly):
            return "incident"
        if self.builder.uses_forecast and fs is not None and \
                fs.trust.overall >= self.rl.modes.forecast_trust_min and not fs.trust.anomaly:
            return "forecast-driven"
        return "reactive"

    def act(self, t: float, action: int | None, scores: list[float] | None = None, score_kind: str | None = None,
            reward: RewardParts | None = None) -> SafetyDecision | None:
        ctx = self.ctx
        assert ctx is not None and ctx.t == t, "observe(t) must be called before act(t)"
        mode = self.fallback.state.mode
        decision = None
        self.counts["decisions"] += 1
        if mode == "rl" and action is not None:
            decision = self.safety.decide(self.requested_phase(int(action)), self.tracker, t)
            self.counts["agent_decisions"] += 1
        elif mode == "to_fallback":
            # end the current green safely (min green respected) so actuated can take over next green
            nxt = self.safety.edf_order(self.tracker, t, {self.tracker.phase})[0]
            decision = self.safety.decide(nxt, self.tracker, t)
        else:
            self.counts["fallback_decisions"] += 1
        if decision is not None and decision.switch and self.timer.in_green:
            self.timer.request_switch(t, decision.applied)
        if decision is not None and decision.override and mode == "rl":
            self.counts["overrides"] += 1
            self.override_reasons[decision.reason] = self.override_reasons.get(decision.reason, 0) + 1
        if self.log:
            self._write(ctx, action, decision, scores, score_kind, reward)
        return decision

    def requested_phase(self, action: int) -> int:
        """The phase the agent's action asks for."""
        if self.cfg.intersection.fixed_order:
            return self.tracker.phase if action == 0 else (self.tracker.phase + 1) % self.tracker.n
        return action

    def _write(self, ctx, action, decision, scores, score_kind, reward) -> None:
        fs = ctx.forecast
        self.log.write({
            "t": ctx.t, "variant": self.variant, "mode": ctx.mode, "fallback_reason": ctx.fallback_reason,
            "agent_in_control": ctx.agent_in_control, "phase": self.tracker.phase, "stage": self.tracker.stage,
            "time_in_phase": self.tracker.green_elapsed(ctx.t),
            "red": {p: self.tracker.red_time(p, ctx.t) for p in range(self.tracker.n)},
            "requested": None if action is None else int(action),
            "requested_phase": None if action is None else self.requested_phase(int(action)),
            "safety": decision.to_dict() if decision else None,
            "scores": scores, "score_kind": score_kind,
            "state": self.builder.named(ctx.vector),
            "forecast": fs.to_dict() if fs is not None else None,
            "reward": reward.to_dict() if reward else None,
        })
