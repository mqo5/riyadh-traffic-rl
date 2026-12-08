"""Synthetic decision records shaped exactly like the harness writes them (src/env/harness.py)."""
from __future__ import annotations

import copy

from src.env.safety_layer import STAGES

A = ["N", "E", "S", "W"]
LANES = [f"in_{a}_{k}" for a in A for k in (1, 2, 3)]
FIELDS = ("valid", "count", "queue", "speed", "flow_in", "flow_out", "blocked", "stopped", "confidence")


def state_names() -> list[str]:
    n = [f"{ln}.{f}" for ln in LANES for f in FIELDS]
    n += [f"forecast.{a}.h{h}" for a in A for h in (5, 10, 15)] + ["forecast_available"]
    n += [f"trust.{a}" for a in A] + [f"anomaly.{a}" for a in A]
    n += [f"phase.{p}" for p in range(4)] + [f"stage.{s}" for s in STAGES]
    n += ["time_in_phase"] + [f"red.{p}" for p in range(4)] + ["fallback"]
    n += ["tod_sin", "tod_cos", "is_weekend", "is_ramadan", "is_friday"]
    return n


def make_record(**over) -> dict:
    """Hybrid agent, N green for 22 s, asks for next and the safety layer accepts."""
    st = {k: 0.0 for k in state_names()}
    for ln in LANES:
        st[f"{ln}.valid"] = 1.0
        st[f"{ln}.confidence"] = 0.9
    st["in_E_1.queue"] = 4 / 13
    st["in_E_2.queue"] = 2 / 13
    st["phase.0"] = 1.0
    st["stage.green"] = 1.0
    for a in A:
        st[f"trust.{a}"] = 1.0
    trust_app = {a: {"approach": a, "trust": 1.0, "target": 1.0, "score": 0.3, "z": 0.1, "forecast_vph": 300.0,
                     "observed_vph": 310.0, "anomaly": False, "incident_flag": False, "saturated_min": 0,
                     "verified": True, "reason": "normal"} for a in A}
    rec = {
        "t": 61205.0, "variant": "hybrid", "mode": "forecast-driven", "fallback_reason": None,
        "agent_in_control": True, "phase": 0, "stage": "green", "time_in_phase": 22.0,
        "red": {"0": 0.0, "1": 89.0, "2": 59.0, "3": 29.0},
        "requested": 1, "requested_phase": 1,
        "safety": {"requested": 1, "applied": 1, "switch": True, "override": False, "reason": None},
        "scores": [0.03, 0.97], "score_kind": "action_probs",
        "state": st,
        "forecast": {"minute": 1020, "forecasts": {a: {"5": 320.0, "10": 330.0, "15": 340.0} for a in A},
                     "trust": {"minute": 1020, "overall": 1.0, "anomaly": False, "approaches": trust_app}},
        "reward": {"reward": -0.12, "queue": 6, "max_wait": {"N": 0.0, "E": 65.0, "S": 54.0, "W": 12.0},
                   "queue_term": -0.12, "fairness_term": 0.0},
    }
    rec = copy.deepcopy(rec)
    for k, v in over.items():
        rec[k] = v
    return rec
