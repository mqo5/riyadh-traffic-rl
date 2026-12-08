"""RLController in the runner + decision log contents (Phase 4 spec: log state, action, ALL action
scores, mode, and safety overrides with reasons for every decision)."""
from __future__ import annotations

from datetime import date

import pytest

from src.env.decision_log import read_decisions

pytestmark = pytest.mark.sumo
D = date(2026, 2, 2)
T0, T1 = 16 * 3600, 16 * 3600 + 900


@pytest.fixture(scope="module")
def logged_run(tmp_path_factory, exp4_cfg):
    from stable_baselines3 import DQN

    from src.agents.rl_controller import RLController
    from src.env.gym_env import TrafficSignalEnv
    from src.env.runner import SimulationRunner
    env = TrafficSignalEnv(exp4_cfg, "hybrid", seed=0)
    model = DQN("MlpPolicy", env, learning_starts=10**9, seed=0, device="cpu")   # untrained: random-ish
    root = tmp_path_factory.mktemp("rl")
    log = root / "decisions.jsonl.gz"
    ctl = RLController(exp4_cfg, "hybrid", model, "rl_test", log)
    res = SimulationRunner(exp4_cfg, D, ctl, begin_s=T0, end_s=T1, out_root=root).run()
    env.close()
    return list(read_decisions(log)), res.summary


def test_every_decision_logged(logged_run):
    recs, summary = logged_run
    assert len(recs) == (T1 - T0) // 5 - 1
    assert summary["rl_decisions"] == len(recs)
    keys = {"t", "variant", "mode", "agent_in_control", "requested", "safety", "scores", "score_kind",
            "state", "forecast", "reward", "phase", "red"}
    assert all(keys <= set(r) for r in recs)
    assert {r["mode"] for r in recs} <= {"forecast-driven", "reactive", "incident", "fallback"}


def test_agent_decisions_have_all_scores_and_reasons(logged_run):
    recs, _ = logged_run
    agent = [r for r in recs if r["agent_in_control"]]
    assert agent
    for r in agent:
        assert r["score_kind"] == "q_values" and len(r["scores"]) == 2          # keep / next
        assert r["requested"] == max(range(2), key=lambda k: r["scores"][k])   # greedy action logged
        s = r["safety"]
        if s["override"]:
            assert s["reason"] in {"min_green", "pedestrian_min", "max_green", "max_red"}
        if s["reason"] != "in_clearance":
            assert s["applied"] is not None


def test_state_and_reward_are_named_numbers(logged_run):
    recs, _ = logged_run
    r = next(x for x in recs if x["forecast"] is not None)
    assert "in_N_1.queue" in r["state"] and "trust.E" in r["state"] and "forecast.S.h10" in r["state"]
    assert set(r["forecast"]["trust"]["approaches"]) == {"N", "E", "S", "W"}
    assert {"reward", "queue", "max_wait"} <= set(r["reward"])
