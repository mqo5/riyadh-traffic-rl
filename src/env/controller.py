"""Controller interface shared by baselines and (later) RL agents."""
from __future__ import annotations

from typing import Protocol

from src.demand.calendar import DayInfo
from src.env.network import NetworkInfo


class Controller(Protocol):
    name: str

    def on_start(self, traci, t: float, info: DayInfo, net: NetworkInfo) -> None:
        """Called once after SUMO starts."""

    def on_step(self, t: float) -> None:
        """Called every simulation second, before simulationStep()."""
