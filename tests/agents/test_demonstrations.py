"""Actuated demonstrations + behaviour cloning: labels, returns, column subsets, and one real episode."""
from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from src.agents.demonstrations import (GREEN, actuated_labels, complete_return_mask, discounted_returns,
                                       superset_variant)

Y, R = 1, 2   # stage indices (yellow, all-red)


def test_labels_keep_switch_and_clearance():
    # phase 0 green 0..9, yellow 10..12, all-red 13..14, phase 1 green from 15
    phase = np.array([0] * 15 + [1] * 10)
    stage = np.array([GREEN] * 10 + [Y] * 3 + [R] * 2 + [GREEN] * 10)
    dec = np.array([0, 5, 10, 15, 20])
    y = actuated_labels(phase, stage, dec, dt=5)
    # t=0: green over (0,5] -> keep 0; t=5: yellow at 10 is inside (5,10] -> switch to 1;
    # t=10: in yellow -> not cloned; t=15: phase 1 green, kept -> 1; t=20: end of record, still green -> 1
    assert y.tolist() == [0, 1, -1, 1, 1]


def test_labels_switch_at_window_edge_only():
    phase = np.array([2] * 11 + [2] * 5 + [3] * 3)
    stage = np.array([GREEN] * 11 + [Y] * 3 + [R] * 2 + [GREEN] * 3)
    y = actuated_labels(phase, stage, np.array([0, 5, 10]), dt=5)
    assert y.tolist() == [2, 2, 3]     # yellow starts at 11: only the decision at 10 switches


def test_returns_restart_per_episode_and_tail_mask():
    r = np.array([-1.0, -1.0, -1.0, -2.0, -2.0])
    ep = np.array([0, 0, 0, 1, 1])
    g = discounted_returns(r, ep, 0.5)
    assert np.allclose(g, [-1.75, -1.5, -1.0, -3.0, -2.0])
    m = complete_return_mask(np.repeat([0, 1], 100), 0.97)
    tail = int(np.ceil(np.log(0.05) / np.log(0.97)))
    assert m[:100].sum() == 100 - tail and not m[99] and m[0] and not m[-1]


def test_superset_variant(exp4_cfg):
    v = exp4_cfg.rl.state.variants
    sup = superset_variant(v)
    assert all(set(b) <= set(v[sup]) for b in v.values())
    with pytest.raises(ValueError):
        superset_variant({"a": ["live"], "b": ["forecast"]})


def test_pretrain_learns_a_simple_rule(exp4_cfg):
    """Cloning recovers a rule 'switch when column 0 > 0.5' and fits the value head."""
    import gymnasium as gym
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env  # noqa: F401

    from src.agents.bc import pretrain

    class Dummy(gym.Env):
        observation_space = gym.spaces.Box(-5, 5, (6,), np.float32)
        action_space = gym.spaces.Discrete(4)

        def reset(self, *, seed=None, options=None):
            return np.zeros(6, np.float32), {}

        def step(self, a):
            return np.zeros(6, np.float32), 0.0, False, True, {}

    rng = np.random.default_rng(0)
    n = 6000
    X = np.zeros((n, 6), np.float32)
    X[:, 0] = rng.random(n)
    cur = rng.integers(0, 4, n)
    X[np.arange(n), 2 + cur] = 1.0                      # phase one-hot in columns 2..5
    y = np.where(X[:, 0] > 0.5, (cur + 1) % 4, cur)
    demos = {"X": X, "y": y, "ok": np.ones(n, bool), "r": -X[:, 0].astype(float), "episode": np.arange(n) // 600}
    bc = exp4_cfg.rl.agent.bc.model_copy(update={"epochs": 15, "batch_size": 256, "val_share": 0.2})
    model = PPO("MlpPolicy", Dummy(), policy_kwargs={"net_arch": [64, 64]}, seed=0, device="cpu")
    info = pretrain(model, demos, bc, gamma=0.5, seed=0, phase_cols=[2, 3, 4, 5])
    assert info["final"]["val_acc"] > 0.95
    assert info["final"]["val_switch_recall"] > 0.9
    assert info["switch_share"] == pytest.approx((y != cur).mean())


@pytest.mark.sumo
def test_collect_episode_matches_the_agent_state(exp4_cfg):
    from src.agents.demonstrations import collect_episode
    from src.env.gym_env import TrafficSignalEnv
    cfg = exp4_cfg
    variant = superset_variant(cfg.rl.state.variants)
    start = 16 * 3600
    ep = {"date": date(2026, 1, 5), "heavy": False, "start_s": start, "end_s": start + 900,
          "begin_s": start - 300, "seed": 11}
    d = collect_episode(cfg, variant, ep)
    n = 900 // cfg.rl.env.decision_interval_s
    assert d["X"].shape == (n, TrafficSignalEnv(cfg, variant).observation_space.shape[0])
    assert len(d["y"]) == len(d["r"]) == len(d["ok"]) == n
    names = d["names"]
    assert np.all(d["X"][:, names.index("fallback")] == 0.0)
    assert np.all(d["r"] <= 0)
    lab = d["y"] >= 0
    assert lab.mean() > 0.6                              # most decisions are during a green
    cur = np.argmax(d["X"][:, [names.index(f"phase.{p}") for p in range(4)]], axis=1)
    switch = lab & (d["y"] != cur)
    assert 0 < switch.sum() < lab.sum() * 0.3            # actuated mostly keeps, sometimes switches
    # a switch always goes to the next phase in actuated's fixed cycle
    assert np.all(d["y"][switch] == (cur[switch] + 1) % 4)
    # keep labels only while green (stage.green = 1)
    g = d["X"][:, names.index("stage.green")]
    assert np.all(g[lab] == 1.0)
