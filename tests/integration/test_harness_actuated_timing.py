"""RL v2: with harness_actuated_timing, SUMO's actuated program in the RL harness (warm-up, fallback,
demonstrations) runs the tuned timing, and keeps it after control went to the agent and back."""
from __future__ import annotations

import math

import pytest

from src.env.gym_env import TrafficSignalEnv
from src.env.network import ACTUATED_PROGRAM

pytestmark = pytest.mark.sumo


def actuated_logic(env):
    tc, tls = env.tc, env.net.tls_id
    return next(lg for lg in tc.trafficlight.getAllProgramLogics(tls) if lg.programID == ACTUATED_PROGRAM)


def actuated_greens(env) -> list[tuple[float, float]]:
    return [(p.minDur, p.maxDur) for p in actuated_logic(env).phases if p.name]


def test_harness_uses_tuned_actuated_timing_through_fallback():
    env = TrafficSignalEnv("configs/rl_v2.yaml", "live", seed=3)
    try:
        tm = env.cfg.harness_actuated_timing
        env.reset()
        assert actuated_greens(env) == [(tm.min_green_s, tm.max_green_s)] * len(env.cfg.intersection.phases)
        assert float(actuated_logic(env).subParameter["max-gap"]) == tm.max_gap_s
        # force a fallback (the agent hands control back to actuated) and check the timing is still there
        h = env.harness
        h.fallback.state.mode = "to_fallback"
        for _ in range(40):                 # good camera: fallback -> to_rl at once, actuated still in control
            env.step(0)
            if h.fallback.actuated_in_control:
                break
        assert h.fallback.actuated_in_control
        assert env.tc.trafficlight.getProgram(env.net.tls_id) == ACTUATED_PROGRAM
        assert actuated_greens(env) == [(tm.min_green_s, tm.max_green_s)] * len(env.cfg.intersection.phases)
        assert float(actuated_logic(env).subParameter["max-gap"]) == tm.max_gap_s
    finally:
        env.close()


def test_default_harness_keeps_default_actuated_timing():
    env = TrafficSignalEnv("configs/phase4.yaml", "live", seed=3)
    try:
        assert env.cfg.harness_actuated_timing is None
        env.reset()
        icfg = env.cfg.intersection
        # the network file holds the default program (pedestrian minimum rounded up to whole seconds)
        assert actuated_greens(env) == [(math.ceil(icfg.min_green_for(p)), icfg.max_green_for(p)) for p in icfg.phases]
        assert float(actuated_logic(env).subParameter["max-gap"]) == icfg.actuated.max_gap_s
    finally:
        env.close()
