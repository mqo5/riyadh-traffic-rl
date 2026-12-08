"""Reward (owner's choice, hard rule 3 -- do not change without asking):

  r = - queue_weight * queue_scale * (stopped vehicles on all incoming lanes)
      - fairness_weight * sum over approaches of max(0, longest wait - limit) / limit

Computed from the simulator's TRUE state (training signal only; the agent never sees it).
'Longest wait' = largest accumulated waiting time of any vehicle on the approach's incoming lanes.
Incident blocker vehicles are excluded (the agent cannot clear them).
"""
from __future__ import annotations

from dataclasses import dataclass

from src.common.config import RewardCfg
from src.env.network import NetworkInfo

HALT = 0.1


@dataclass(frozen=True)
class RewardParts:
    queue: int
    max_wait: dict[str, float]
    queue_term: float
    fairness_term: float

    @property
    def total(self) -> float:
        return self.queue_term + self.fairness_term

    def to_dict(self) -> dict:
        return {"reward": round(self.total, 5), "queue": self.queue, "max_wait": self.max_wait,
                "queue_term": round(self.queue_term, 5), "fairness_term": round(self.fairness_term, 5)}


def measure(traci, net: NetworkInfo) -> tuple[int, dict[str, float]]:
    queue = 0
    max_wait = {}
    for a, lanes in net.approach_lanes.items():
        mw = 0.0
        for lane in lanes:
            for vid in traci.lane.getLastStepVehicleIDs(lane):
                if vid.startswith("blk_"):
                    continue
                if traci.vehicle.getSpeed(vid) < HALT:
                    queue += 1
                mw = max(mw, traci.vehicle.getAccumulatedWaitingTime(vid))
        max_wait[a] = round(mw, 1)
    return queue, max_wait


def reward(traci, net: NetworkInfo, cfg: RewardCfg) -> RewardParts:
    queue, max_wait = measure(traci, net)
    q_term = -cfg.queue_weight * cfg.queue_scale * queue
    f_term = -cfg.fairness_weight * sum(max(0.0, w - cfg.fairness_limit_s) / cfg.fairness_limit_s
                                        for w in max_wait.values())
    return RewardParts(queue, max_wait, q_term, f_term)
