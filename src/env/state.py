"""RL state vector, built from named blocks (one block set per variant).

  live      per lane: valid, count, queue, speed, flow_in, flow_out, blocked, stopped, confidence
  forecast  per approach and horizon: forecast inflow, plus 'forecast_available'
  trust     per approach: forecast_trust, anomaly
  phase     current phase (one-hot), stage (one-hot), time in phase, red time per phase, fallback
  calendar  time of day (sin, cos), weekend, Ramadan, Friday
  gap       per lane: camera virtual-detector gap (s since a vehicle last crossed ~2 s before the stop
            line), min(gap, norm.gap_s) / norm.gap_s; 0 when the lane is invalid (decide-fast test)
Every value has a name, so the decision log and the explanations can refer to it.
Missing lanes give zeros with valid = 0 (the agent never sees fake numbers).
"""
from __future__ import annotations

import math

import numpy as np

from src.common.config import StateCfg
from src.demand.calendar import DayInfo
from src.env.safety_layer import STAGES, PhaseTracker
from src.forecast.online import ForecastState
from src.observation.base import IntersectionObservation

LANE_FIELDS = ("valid", "count", "queue", "speed", "flow_in", "flow_out", "blocked", "stopped", "confidence")


class StateBuilder:
    def __init__(self, cfg: StateCfg, variant: str, lanes: list[str], approaches: list[str],
                 horizons: list[int], n_phases: int):
        if variant not in cfg.variants:
            raise ValueError(f"unknown variant {variant!r}; configured: {list(cfg.variants)}")
        self.cfg = cfg
        self.variant = variant
        self.blocks = cfg.variants[variant]
        self.lanes = lanes
        self.approaches = approaches
        self.horizons = horizons
        self.n_phases = n_phases
        self.names = self._names()

    @property
    def uses_forecast(self) -> bool:
        return "forecast" in self.blocks

    @property
    def size(self) -> int:
        return len(self.names)

    def _names(self) -> list[str]:
        n: list[str] = []
        for b in self.blocks:
            if b == "live":
                n += [f"{lane}.{f}" for lane in self.lanes for f in LANE_FIELDS]
            elif b == "forecast":
                n += [f"forecast.{a}.h{h}" for a in self.approaches for h in self.horizons] + ["forecast_available"]
            elif b == "trust":
                n += [f"trust.{a}" for a in self.approaches] + [f"anomaly.{a}" for a in self.approaches]
            elif b == "phase":
                n += [f"phase.{p}" for p in range(self.n_phases)] + [f"stage.{s}" for s in STAGES]
                n += ["time_in_phase"] + [f"red.{p}" for p in range(self.n_phases)] + ["fallback"]
            elif b == "calendar":
                n += ["tod_sin", "tod_cos", "is_weekend", "is_ramadan", "is_friday"]
            elif b == "gap":
                n += [f"{lane}.gap" for lane in self.lanes]
        return n

    def build(self, t: float, obs: IntersectionObservation, fc: ForecastState | None, tr: PhaseTracker,
              info: DayInfo, in_fallback: bool) -> np.ndarray:
        nm = self.cfg.norm
        v: list[float] = []
        for b in self.blocks:
            if b == "live":
                for lane in self.lanes:
                    lo = obs.lanes[lane]
                    if not lo.valid:
                        v += [0.0] * len(LANE_FIELDS)
                        continue
                    v += [1.0, lo.vehicle_count / nm.count, lo.queue_length / nm.count,
                          (lo.mean_speed or 0.0) / nm.speed, lo.flow_in / nm.flow_per_obs,
                          lo.flow_out / nm.flow_per_obs, float(lo.lane_blocked), float(lo.stopped_vehicle),
                          lo.confidence]
            elif b == "forecast":
                ok = fc is not None
                for a in self.approaches:
                    for h in self.horizons:
                        x = fc.forecasts[a].get(h, math.nan) if ok else math.nan
                        v.append(0.0 if math.isnan(x) else x / nm.forecast_vph)
                v.append(float(ok))
            elif b == "trust":
                v += [fc.trust.approaches[a].trust if fc else 1.0 for a in self.approaches]
                v += [float(fc.trust.approaches[a].anomaly) if fc else 0.0 for a in self.approaches]
            elif b == "phase":
                v += [float(tr.phase == p) for p in range(self.n_phases)]
                v += [float(tr.stage == s) for s in STAGES]
                v.append(min(tr.green_elapsed(t) / nm.time_in_phase_s, 3.0))
                v += [min(tr.red_time(p, t) / nm.red_s, 2.0) for p in range(self.n_phases)]
                v.append(float(in_fallback))
            elif b == "calendar":
                tod = (t % 86400) / 86400
                v += [math.sin(2 * math.pi * tod), math.cos(2 * math.pi * tod), float(info.is_weekend),
                      float(info.is_ramadan), float(info.is_friday)]
            elif b == "gap":
                for lane in self.lanes:
                    lo = obs.lanes[lane]
                    if lo.valid and lo.gap_s is None:
                        raise ValueError("state block 'gap' needs a camera with gap_detector: true")
                    v.append(min(lo.gap_s, nm.gap_s) / nm.gap_s if lo.valid else 0.0)
        return np.asarray(v, dtype=np.float32)

    def named(self, vec: np.ndarray) -> dict[str, float]:
        return {k: round(float(x), 4) for k, x in zip(self.names, vec)}
