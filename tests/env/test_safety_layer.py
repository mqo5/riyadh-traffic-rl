"""Pure-logic tests of the safety layer, fallback manager, state builder and reward (no SUMO)."""
from datetime import date
from types import SimpleNamespace

import numpy as np
import pytest

from src.demand.calendar import day_info
from src.env.fallback import FallbackManager
from src.env.safety_layer import PhaseTracker, SafetyLayer
from src.env.state import StateBuilder
from src.observation.base import IntersectionObservation, LaneObservation

LANES = [f"{a}_in_{i}" for a in "NESW" for i in range(3)]


@pytest.fixture(scope="module")
def rl(exp4_cfg):
    return exp4_cfg.rl


def tracker(phase=0, green_start=0.0, red_since=None, stage="green"):
    tr = PhaseTracker(SimpleNamespace(tls_id="C"), 4, 0.0)
    tr.phase, tr.stage, tr.green_start = phase, stage, green_start
    tr.red_since = red_since or {p: 0.0 for p in range(4)}
    return tr


def layer(inter_cfg, rl):
    return SafetyLayer(inter_cfg, rl.safety, rl.env.decision_interval_s)


def test_min_green_and_pedestrian(inter_cfg, rl):
    s = layer(inter_cfg, rl)                                        # one road at a time, fixed order
    d = s.decide(1, tracker(0, green_start=100.0), 105.0)           # 5 s into N: base minimum
    assert not d.switch and d.override and d.reason == "min_green"
    d = s.decide(1, tracker(0, green_start=100.0), 115.0)           # 15 s: base min ok, pedestrian not
    assert d.reason == "pedestrian_min" and d.applied == 0
    d = s.decide(1, tracker(0, green_start=100.0), 120.0)           # 20 s >= 18.7 s: allowed
    assert d.switch and not d.override and d.applied == 1


def test_fixed_order(inter_cfg, rl):
    s = layer(inter_cfg, rl)
    d = s.decide(2, tracker(0, green_start=100.0), 130.0)           # skipping E is not possible
    assert d.switch and d.override and d.applied == 1 and d.reason == "fixed_order"
    d = s.decide(0, tracker(3, green_start=100.0), 130.0)           # after W comes N again
    assert d.switch and not d.override and d.applied == 0


def test_max_green(inter_cfg, rl):
    s = layer(inter_cfg, rl)
    d = s.decide(0, tracker(0, green_start=0.0), 47.0)              # 47 + 5 > 50: next road now
    assert d.switch and d.override and d.reason == "max_green" and d.applied == 1
    d = s.decide(0, tracker(0, green_start=0.0), 40.0)
    assert not d.switch and not d.override


def test_max_red_forces_next_phase(inter_cfg, rl):
    s = layer(inter_cfg, rl)
    now = 200.0
    rs = {0: 0.0, 1: now - 165.0, 2: now - 20.0, 3: now - 15.0}     # E red for 165 s: 5 s more is unsafe
    tr = tracker(0, green_start=now - 30, red_since=rs)
    d = s.decide(0, tr, now)
    assert d.switch and d.applied == 1 and d.reason == "max_red"
    d = s.decide(1, tr, now)                                         # agent asks for it: no override
    assert d.applied == 1 and not d.override
    # W is overdue but E and S must be served first (fixed order, at their minimum greens)
    rs = {0: 0.0, 1: now - 20.0, 2: now - 20.0, 3: now - 112.0}
    d = s.decide(0, tracker(0, green_start=now - 30, red_since=rs), now)
    assert d.switch and d.applied == 1 and d.reason == "max_red"


def test_clearance_ignores_actions(inter_cfg, rl):
    for stage in ("flash", "yellow", "all_red"):
        d = layer(inter_cfg, rl).decide(1, tracker(0, stage=stage), 10.0)
        assert d.applied is None and d.reason == "in_clearance" and not d.switch


def obs(conf=0.9, missing=()):
    lanes = {}
    for lid in LANES:
        a, i = lid[0], int(lid[-1])
        lanes[lid] = (LaneObservation.missing(lid, a, i) if lid in missing else
                      LaneObservation(lid, a, i, True, 3, 1, 5.0, 1, 1, False, False, conf))
    return IntersectionObservation(0.0, 1.0, "test", lanes)


def test_fallback_streaks(rl):
    f = FallbackManager(rl.fallback, start_in_fallback=False)
    assert f.agent_in_control
    for _ in range(rl.fallback.enter_after - 1):
        f.update(obs(missing=("N_in_0",)))
    assert f.state.mode == "rl"                                      # single dropouts do not flicker
    f.update(obs(missing=("N_in_0",)))
    assert f.state.mode == "to_fallback" and "missing" in f.state.reason
    f.handed_over()
    assert f.state.mode == "fallback"
    for _ in range(rl.fallback.exit_after - 1):
        f.update(obs())
    assert f.state.mode == "fallback"
    f.update(obs())
    assert f.state.mode == "to_rl"
    f.update(obs(conf=0.2))                                          # low confidence before handover
    assert f.state.mode == "fallback" and "low_confidence" in f.state.reason


def test_fallback_low_confidence_threshold(rl):
    f = FallbackManager(rl.fallback, start_in_fallback=False)
    assert f.assess(obs(conf=rl.fallback.min_confidence + 0.01))[0]
    assert not f.assess(obs(conf=rl.fallback.min_confidence - 0.01))[0]


def test_state_builder_variants(rl, exp4_cfg):
    sizes = {}
    for v in rl.state.variants:
        b = StateBuilder(rl.state, v, LANES, list("NESW"), [5, 10, 15], 4)
        sizes[v] = b.size
        assert len(set(b.names)) == b.size
    assert sizes["hybrid"] == sizes["live"] + 12 + 1 + 8          # + forecasts, availability, trust/anomaly
    live = StateBuilder(rl.state, "live", LANES, list("NESW"), [5, 10, 15], 4)
    assert not any(n.startswith(("forecast", "trust", "anomaly")) for n in live.names)
    fc_only = StateBuilder(rl.state, "forecast", LANES, list("NESW"), [5, 10, 15], 4)
    assert not any(".count" in n or ".queue" in n for n in fc_only.names)   # no live camera data
    info = day_info(date(2026, 1, 5), exp4_cfg.demand)
    v = live.build(3600.0, obs(missing=("E_in_1",)), None, tracker(), info, False)
    named = live.named(v)
    assert named["E_in_1.valid"] == 0 and named["E_in_1.count"] == 0     # missing lane -> zeros
    assert named["N_in_0.valid"] == 1 and named["N_in_0.queue"] == pytest.approx(1 / 13, abs=1e-3)
    assert np.isfinite(v).all()


def test_reward_formula(rl):
    from src.env import reward as rw

    class Veh:
        def __init__(self, data):
            self.d = data

        def getSpeed(self, v):
            return self.d[v][0]

        def getAccumulatedWaitingTime(self, v):
            return self.d[v][1]

    data = {"a": (0.0, 120.0), "b": (5.0, 10.0), "blk_x": (0.0, 999.0), "c": (0.0, 30.0)}
    lanes = {"N_in_0": ["a", "b", "blk_x"], "E_in_0": ["c"]}
    tc = SimpleNamespace(lane=SimpleNamespace(getLastStepVehicleIDs=lambda lane: lanes.get(lane, [])),
                         vehicle=Veh(data))
    net = SimpleNamespace(approach_lanes={"N": ["N_in_0"], "E": ["E_in_0"]})
    p = rw.reward(tc, net, rl.reward)
    assert p.queue == 2                                               # blocker excluded
    assert p.max_wait == {"N": 120.0, "E": 30.0}
    assert p.queue_term == pytest.approx(-2 * rl.reward.queue_scale)
    assert p.fairness_term == pytest.approx(-(120 - 90) / 90)
