"""Behaviour cloning of SUMO actuated into an SB3 PPO policy (warm start before PPO fine-tuning).

Policy head: cross-entropy on actuated's action at decisions where the agent would be in control
and a phase is green. Value head: MSE to the discounted return under actuated (episodes cut off
at the end are left out where the missing tail matters), so PPO does not start from a random critic.
Held-out demonstration episodes give the cloning accuracy, also on the rare 'switch' decisions.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from src.agents.demonstrations import complete_return_mask, discounted_returns
from src.common.config import BCCfg


def pretrain(model, demos: dict, cfg: BCCfg, gamma: float, seed: int, phase_cols: list[int],
             keep_next: bool = False) -> dict:
    """Clone the demonstrations into model.policy in place. phase_cols: state columns of the
    current-phase one-hot (to tell 'keep' from 'switch' labels). keep_next: the action space is
    keep (0) / next phase in the fixed order (1) instead of 'which phase'; the phase labels are
    mapped to it. Returns accuracy metrics."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    X, y, ok, ep = demos["X"], demos["y"], demos["ok"], demos["episode"]
    G = discounted_returns(demos["r"], ep, gamma)
    v_ok = complete_return_mask(ep, gamma)
    episodes = np.unique(ep)
    val_eps = rng.choice(episodes, size=int(round(len(episodes) * cfg.val_share)), replace=False)
    is_val = np.isin(ep, val_eps)
    pi_ok = ok & (y >= 0)
    cur = np.argmax(X[:, phase_cols], axis=1)
    switch = y != cur
    if keep_next:                         # fixed order: any change of phase is "next"
        y = np.where(y >= 0, switch.astype(np.int64), -1)

    pol = model.policy
    dev = pol.device
    opt = torch.optim.Adam(pol.parameters(), lr=cfg.learning_rate)
    tX = torch.as_tensor(X, dtype=torch.float32, device=dev)
    ty = torch.as_tensor(np.maximum(y, 0), dtype=torch.long, device=dev)
    tG = torch.as_tensor(G, dtype=torch.float32, device=dev)
    tpi = torch.as_tensor(pi_ok, device=dev)
    tv = torch.as_tensor(v_ok, device=dev)
    train_idx = np.flatnonzero(~is_val & (pi_ok | v_ok))
    history = []
    for epoch in range(cfg.epochs):
        pol.train()
        rng.shuffle(train_idx)
        for s in range(0, len(train_idx), cfg.batch_size):
            b = torch.as_tensor(train_idx[s: s + cfg.batch_size], device=dev)
            values, logp, _ = pol.evaluate_actions(tX[b], ty[b])
            mpi, mv = tpi[b], tv[b]
            loss_pi = -(logp * mpi).sum() / mpi.sum().clamp(min=1)
            loss_v = (F.mse_loss(values.flatten(), tG[b], reduction="none") * mv).sum() / mv.sum().clamp(min=1)
            loss = loss_pi + cfg.value_weight * loss_v
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
            opt.step()
        history.append(_metrics(pol, tX, y, G, pi_ok, v_ok, switch, is_val))
        history[-1]["epoch"] = epoch + 1
    pol.set_training_mode(False)
    return {"final": history[-1], "history": history,
            "n_decisions": int(len(y)), "n_cloned": int(pi_ok.sum()), "switch_share": float(switch[pi_ok].mean()),
            "n_val_episodes": int(len(val_eps))}


@torch.no_grad()
def _metrics(pol, tX, y, G, pi_ok, v_ok, switch, is_val) -> dict:
    pol.set_training_mode(False)
    pred, val = [], []
    for s in range(0, len(tX), 8192):
        obs = tX[s: s + 8192]
        dist = pol.get_distribution(obs)
        pred.append(dist.distribution.probs.argmax(1).cpu().numpy())
        val.append(pol.predict_values(obs).flatten().cpu().numpy())
    pred, val = np.concatenate(pred), np.concatenate(val)
    out = {}
    for split, m in (("train", ~is_val), ("val", is_val)):
        c = m & pi_ok
        s = c & switch
        k = c & ~switch
        vm = m & v_ok
        out[f"{split}_acc"] = float((pred[c] == y[c]).mean()) if c.any() else float("nan")
        out[f"{split}_switch_recall"] = float((pred[s] == y[s]).mean()) if s.any() else float("nan")
        out[f"{split}_keep_acc"] = float((pred[k] == y[k]).mean()) if k.any() else float("nan")
        if vm.any():
            out[f"{split}_value_r2"] = float(1 - np.mean((val[vm] - G[vm]) ** 2) / max(np.var(G[vm]), 1e-9))
    return out
