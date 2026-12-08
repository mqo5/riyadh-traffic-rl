"""Sensitivity test of the saved policy ("what mattered"), clearly a MODEL TEST, not a reason.

For a logged state, each input group (one road's camera inputs, the forecast, the trust inputs,
the signal timers, the calendar) is replaced by its typical value (per-input median over a fixed
reference set of logged states), the saved policy is re-run, and the change in P(next) is reported.
Groups are tested one at a time; effects are not additive. Phase/stage one-hots and the fallback
flag are never changed (they define the situation, not a preference).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


def input_groups(names: list[str], approaches: list[str]) -> dict[str, list[int]]:
    """Group name -> indices in the state vector. Only groups present in this variant."""
    g: dict[str, list[int]] = {}

    def add(key: str, i: int) -> None:
        g.setdefault(key, []).append(i)

    for i, n in enumerate(names):
        if n.startswith("in_"):
            add(f"Road {n.split('_')[1]} camera", i)
        elif n.startswith("forecast.") or n == "forecast_available":
            add("Forecast", i)
        elif n.startswith(("trust.", "anomaly.")):
            add("Trust", i)
        elif n == "time_in_phase" or n.startswith("red."):
            add("Signal timers", i)
        elif n in ("tod_sin", "tod_cos", "is_weekend", "is_ramadan", "is_friday"):
            add("Calendar", i)
    order = [f"Road {a} camera" for a in approaches] + ["Forecast", "Trust", "Signal timers", "Calendar"]
    return {k: g[k] for k in order if k in g}


def reference_values(states: np.ndarray) -> np.ndarray:
    """Typical value per input: the median over the reference states."""
    return np.median(states, axis=0).astype(np.float32)


def p_next_batch(model, states: np.ndarray, batch: int = 8192) -> np.ndarray:
    """P(action 1 = next) of a PPO policy for each row."""
    if not hasattr(model, "policy") or hasattr(model, "q_net"):
        raise ValueError("sensitivity needs a policy with action probabilities (PPO)")
    out = []
    with torch.no_grad():
        for k in range(0, len(states), batch):
            obs = torch.as_tensor(states[k:k + batch], dtype=torch.float32, device=model.device)
            p = model.policy.get_distribution(obs).distribution.probs[:, 1]
            out.append(p.cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


@dataclass
class Sensitivity:
    p_next: np.ndarray                        # (n,) policy re-run on the logged state
    p_next_without: dict[str, np.ndarray]     # group -> (n,) P(next) with that group at its typical value

    def deltas(self) -> dict[str, np.ndarray]:
        return {g: v - self.p_next for g, v in self.p_next_without.items()}

    def top(self, i: int, k: int = 3, min_abs: float = 0.05) -> list[tuple[str, float, float]]:
        """Largest |change| for row i: [(group, p_without, delta)], only changes >= min_abs."""
        rows = [(g, float(v[i]), float(v[i] - self.p_next[i])) for g, v in self.p_next_without.items()]
        rows = [r for r in rows if abs(r[2]) >= min_abs]
        return sorted(rows, key=lambda r: -abs(r[2]))[:k]


def sensitivity(model, states: np.ndarray, names: list[str], approaches: list[str],
                reference: np.ndarray) -> Sensitivity:
    base = p_next_batch(model, states)
    out = {}
    for g, idx in input_groups(names, approaches).items():
        x = states.copy()
        x[:, idx] = reference[idx]
        out[g] = p_next_batch(model, x)
    return Sensitivity(base, out)


def save_reference(path: Path, names: list[str], ref: np.ndarray, n_states: int, source: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, names=np.asarray(names), ref=ref, n_states=n_states, source=np.asarray(source))


def load_reference(path: Path) -> tuple[list[str], np.ndarray, str] | None:
    if not path.exists():
        return None
    z = np.load(path)
    return [str(x) for x in z["names"]], z["ref"], str(z["source"])
