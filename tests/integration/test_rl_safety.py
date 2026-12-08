"""Hard rule 1 end-to-end: whatever the agent asks, SUMO's actual signal never breaks a safety rule.

A random agent (worst case: keep/next at random every 5 s) and an adversarial agent (always
"keep", trying to starve the other roads) drive the env; every second of the real signal is
checked: flashing green 1 s per step, yellow and all-red as configured, green within [min, max],
the fixed road order, and no movement red longer than max_red.
"""
from __future__ import annotations

from itertools import groupby

import numpy as np
import pytest

from src.env.gym_env import TrafficSignalEnv

pytestmark = pytest.mark.sumo


class RecordingEnv(TrafficSignalEnv):
    def _advance(self, on_second=None):
        for _ in range(self.rl.env.decision_interval_s):
            # the state set before a step is what SUMO displays during that second
            self.states.append(self.tc.trafficlight.getRedYellowGreenState(self.net.tls_id))
            self.idx.append(self.tc.trafficlight.getPhase(self.net.tls_id))
            self.tc.simulationStep()
            self.t = self.tc.simulation.getTime()
            self.injector.step(self.t)
            self.harness.sim_step(self.t)
        return self.harness.observe(self.t)


def make_env(seed):
    env = RecordingEnv("configs/phase4.yaml", "live", seed=seed)
    env.states, env.idx = [], []
    env.reset()
    env.states, env.idx = [], []           # check only the period the agent was in control
    return env


def run(policy, seed=5, steps=1400):
    env = make_env(seed)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        *_, trunc, info = env.step(policy(rng))
        if trunc:
            break
    out = (env.states, env.idx, env.cfg.intersection, env.net, env.harness.counts)
    env.close()
    return out


def check(states, idx, cfg, net):
    t = cfg.timing
    expected = {"flash": 1, "yellow": t.yellow_s, "all_red": t.all_red_s}
    runs = [(i, len(list(g))) for i, g in groupby(idx)][1:-1]   # drop partial first/last runs
    greens = []
    for i, n in runs:
        phase, stage = net.stage_of(i)
        if stage == "green":
            ph = cfg.phases[phase]
            assert cfg.min_green_for(ph) <= n <= cfg.max_green_for(ph), f"{ph.name} green {n}s"
            greens.append(phase)
        else:
            assert n == expected[stage], f"{stage} {n}s"
    assert all(b == (a + 1) % len(cfg.phases) for a, b in zip(greens, greens[1:])), "fixed order broken"
    # max red per movement (link): longest stretch without green (flashing green counts as green)
    for link in range(len(states[0])):
        green = [s[link] in "Gg" for s in states]
        longest = max((len(list(g)) for v, g in groupby(green) if not v), default=0)
        assert longest <= t.max_red_s, f"link {link} red {longest}s"


@pytest.mark.parametrize("name,policy", [
    ("random", lambda rng: int(rng.integers(2))),
    ("starve", lambda rng: 0),             # always keep: max green must end every green
])
def test_signal_always_safe(name, policy):
    states, idx, icfg, net, counts = run(policy)
    assert len(states) > 3000
    check(states, idx, icfg, net)
    assert counts["agent_decisions"] > 0


def test_fallback_on_camera_outage_and_back():
    """A 10-min outage on one camera: actuated takes over (hard rule 2), the agent gets control back
    afterwards, and every safety rule holds across both handovers."""
    from src.observation.noise import CameraCondition

    env = make_env(11)
    t0 = env.t
    env.harness.camera.noise.conditions.append(CameraCondition("outage", ("N",), t0 + 120, t0 + 720, 0.0))
    modes = []
    rng = np.random.default_rng(1)
    for _ in range(400):                   # about 33 min
        *_, info = env.step(int(rng.integers(2)))
        modes.append((env.t - t0, info["mode"], info["agent_in_control"]))
    states, idx, icfg, net = env.states, env.idx, env.cfg.intersection, env.net
    env.close()
    during = [m for t, m, _ in modes if 150 <= t <= 700]
    assert during and all(m == "fallback" for m in during)        # entered within 15 s + handover
    assert not any(c for t, _, c in modes if 150 <= t <= 700)     # agent not in control
    assert any(c for t, _, c in modes if t > 720 + 30 + 120)       # agent back after the exit delay
    check(states, idx, icfg, net)
