"""Demonstrations from SUMO actuated control, in the RL agent's own state and action format.

Each demonstration episode is a normal training episode (same sampler: train days, peak share,
heavy days, incidents, camera conditions), but SUMO's actuated program stays in control.
At every decision time t the harness builds the state exactly as for the agent, and the label is
what actuated did next, mapped to the action space (which phase should be green):
  - green p at t and still green p over (t, t+dt]      -> p   (keep)
  - actuated starts yellow within (t, t+dt]            -> the next phase actuated turns green
  - not green at t (clearance: the agent's action is ignored there)  -> -1, not used for cloning
Decisions where the camera would have triggered the fallback are also not used for cloning.
The state is recorded once for the variant with the most blocks; other variants are column subsets.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from src.common.config import ExperimentCfg
from src.env.reward import reward as compute_reward
from src.env.safety_layer import STAGES

GREEN = STAGES.index("green")


def superset_variant(variants: dict[str, list[str]]) -> str:
    """The variant whose blocks contain every other variant's blocks."""
    for name, blocks in variants.items():
        if all(set(b) <= set(blocks) for b in variants.values()):
            return name
    raise ValueError("no state variant contains all others; record demonstrations per variant")


def actuated_labels(phase: np.ndarray, stage: np.ndarray, dec_idx: np.ndarray, dt: int) -> np.ndarray:
    """Action labels from the per-second signal record (see module docstring).
    phase/stage: per-second arrays (stage index into STAGES); dec_idx: index of each decision time."""
    n = len(phase)
    out = np.full(len(dec_idx), -1, dtype=np.int64)
    for k, i in enumerate(dec_idx):
        if stage[i] != GREEN:
            continue
        p = phase[i]
        w = slice(i + 1, min(i + dt, n - 1) + 1)
        if not np.any((stage[w] != GREEN) | (phase[w] != p)):
            out[k] = p
            continue
        j = i + 1
        while j < n and (stage[j] != GREEN or phase[j] == p):
            j += 1
        if j < n:
            out[k] = phase[j]
    return out


def discounted_returns(r: np.ndarray, episode: np.ndarray, gamma: float) -> np.ndarray:
    """Discounted return per decision, restarted at every episode boundary."""
    g = np.zeros(len(r))
    acc = 0.0
    for i in range(len(r) - 1, -1, -1):
        if i == len(r) - 1 or episode[i + 1] != episode[i]:
            acc = 0.0
        acc = r[i] + gamma * acc
        g[i] = acc
    return g


def complete_return_mask(episode: np.ndarray, gamma: float, tol: float = 0.05) -> np.ndarray:
    """False for the last decisions of each episode, whose return misses more than `tol` of its
    weight because the episode was cut off (gamma**remaining > tol)."""
    tail = int(math.ceil(math.log(tol) / math.log(gamma)))
    m = np.ones(len(episode), bool)
    ends = np.flatnonzero(np.r_[episode[1:] != episode[:-1], True])
    for e in ends:
        m[max(0, e - tail + 1): e + 1] = False
    return m


def collect_episode(cfg: ExperimentCfg, variant: str, ep: dict) -> dict:
    """Run one episode under SUMO actuated and return states, labels and rewards."""
    from src.env.gym_env import TrafficSignalEnv
    env = TrafficSignalEnv(cfg, variant, seed=0)
    try:
        env.start_episode(ep, agent_from=math.inf)
        h = env.harness
        fb_col = h.builder.names.index("fallback")
        dt = cfg.rl.env.decision_interval_s
        sec_t: list[float] = []
        sec_ph: list[int] = []
        sec_st: list[int] = []

        def on_second(t: float) -> None:
            sec_t.append(t)
            sec_ph.append(h.tracker.phase)
            sec_st.append(STAGES.index(h.tracker.stage))

        X, ok, dec_t, rew = [], [], [], []
        while env.t < ep["end_s"]:
            ctx = env._advance(on_second)
            if dec_t:   # reward of the previous decision = reward observed now (as in env.step)
                rew.append(compute_reward(env.tc, env.net, cfg.rl.reward).total)
            if env.t >= ep["start_s"] and env.t < ep["end_s"]:
                v = ctx.vector.copy()
                v[fb_col] = 0.0                      # as seen by the agent when it is in control
                X.append(v)
                ok.append(h.fallback.assess(ctx.obs)[0])
                dec_t.append(env.t)
            h.act(env.t, None)
        rew = rew[: len(dec_t)]
        t_arr = np.asarray(sec_t)
        dec_idx = np.searchsorted(t_arr, np.asarray(dec_t))
        y = actuated_labels(np.asarray(sec_ph), np.asarray(sec_st), dec_idx, dt)
        return {"X": np.asarray(X, np.float32), "y": y, "ok": np.asarray(ok, bool),
                "r": np.asarray(rew, np.float64), "t": np.asarray(dec_t), "names": h.builder.names,
                "lanes": h.camera.lane_ids()}
    finally:
        env.close()


def save_demos(path: Path, parts: list[dict], episodes: list[dict]) -> None:
    ep_id = np.concatenate([np.full(len(p["y"]), k) for k, p in enumerate(parts)])
    np.savez_compressed(
        path, X=np.concatenate([p["X"] for p in parts]), y=np.concatenate([p["y"] for p in parts]),
        ok=np.concatenate([p["ok"] for p in parts]), r=np.concatenate([p["r"] for p in parts]),
        t=np.concatenate([p["t"] for p in parts]), episode=ep_id, names=np.array(parts[0]["names"]),
        lanes=np.array(parts[0]["lanes"]),
        meta=np.array([f"{e['date']}|{int(e['heavy'])}|{e['start_s']}|{e['seed']}" for e in episodes]))


def load_demos(path: Path, cfg: ExperimentCfg, variant: str, approaches: list[str]) -> dict:
    """Demonstrations with the state columns of `variant`."""
    from src.env.gym_env import state_names
    z = np.load(path)
    names = list(z["names"])
    cols = [names.index(n) for n in state_names(cfg, variant, list(z["lanes"]), approaches)]
    return {"X": z["X"][:, cols], "y": z["y"], "ok": z["ok"], "r": z["r"], "episode": z["episode"]}
