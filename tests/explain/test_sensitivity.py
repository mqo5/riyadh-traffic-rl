"""Sensitivity test: groups, typical values, and the re-run policy matches the logged probabilities."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.explain.sensitivity import Sensitivity, input_groups, p_next_batch, reference_values, sensitivity
from tests.explain.factory import state_names

A = ["N", "E", "S", "W"]


def test_groups_cover_inputs_but_not_phase_onehots():
    names = state_names()
    g = input_groups(names, A)
    assert list(g) == ["Road N camera", "Road E camera", "Road S camera", "Road W camera", "Forecast", "Trust",
                       "Signal timers", "Calendar"]
    assert len(g["Road S camera"]) == 27 and len(g["Forecast"]) == 13 and len(g["Signal timers"]) == 5
    covered = {names[i] for idx in g.values() for i in idx}
    left = set(names) - covered
    assert left == {*(f"phase.{p}" for p in range(4)), "stage.green", "stage.flash", "stage.yellow",
                    "stage.all_red", "fallback"}


class _Linear:
    """Stand-in policy: P(next) = sigmoid(w . x)."""
    device = "cpu"

    def __init__(self, w):
        self.w = torch.as_tensor(w, dtype=torch.float32)
        self.policy = self

    def get_distribution(self, obs):
        p = torch.sigmoid(obs @ self.w)

        class D:
            pass
        d = D()
        d.distribution = D()
        d.distribution.probs = torch.stack([1 - p, p], dim=1)
        return d


def test_only_the_tested_group_changes():
    names = ["in_N_1.queue", "in_E_1.queue", "time_in_phase", "phase.0"]
    states = np.array([[1.0, 0.0, 2.0, 1.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
    ref = reference_values(states)
    assert list(ref) == [0.0, 0.0, 0.0, 1.0]
    m = _Linear([3.0, 0.0, 1.0, 0.0])            # road E and the phase one-hot do not matter
    s = sensitivity(m, states, names, A, ref)
    assert set(s.p_next_without) == {"Road N camera", "Road E camera", "Signal timers"}
    d = s.deltas()
    assert np.allclose(d["Road E camera"], 0.0)
    assert d["Road N camera"][0] < -0.01 and d["Signal timers"][0] < -0.01
    top = s.top(0, k=3, min_abs=0.01)
    assert [t[0] for t in top][:1] == ["Road N camera"]   # weight 3 on N's queue > weight 1 on the timer
    assert all(t[0] != "Road E camera" for t in top)


def test_top_filters_small_changes():
    s = Sensitivity(np.array([0.5]), {"A": np.array([0.52]), "B": np.array([0.1])})
    assert s.top(0, min_abs=0.05) == [("B", 0.1, pytest.approx(-0.4))]


LOG = Path("results/phase5/event/rl_hybrid_s1_rd600_best/2026-02-10/decisions.jsonl.gz")
MODEL = Path("results/phase4/models/hybrid_s1_rd600_best/model.zip")


@pytest.mark.skipif(not (LOG.exists() and MODEL.exists()), reason="Phase 5 results / Phase 4 model not present")
def test_rerun_policy_matches_logged_probabilities():
    from stable_baselines3 import PPO

    from src.common.config import load_experiment
    from src.explain.records import build_table, iter_records
    from src.explain.text import context_from_cfg
    recs = iter_records(LOG)[0][::20]
    tab = build_table(recs, context_from_cfg(load_experiment("configs/phase5_event.yaml")).layout)
    m = PPO.load(MODEL, device="cpu")
    p = p_next_batch(m, tab.states)
    ok = tab.df["p_next"].notna().to_numpy()
    # the log rounds the state to 4 decimals; the policy output must still agree closely
    assert np.abs(p[ok] - tab.df["p_next"].to_numpy()[ok]).max() < 0.01
