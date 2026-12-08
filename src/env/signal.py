"""Python-side signal timer: green -> flashing green -> yellow -> all-red -> next green.

Drives the "python" TLS program (entries per phase: green, one per flashing-green second, yellow,
all-red; see src/env/network.py). Flashing green, yellow and all-red durations come from config
and cannot be shortened by any controller. Fixed-time and the RL safety layer both use this timer.
"""
from __future__ import annotations

from typing import Literal

from src.common.config import IntersectionCfg
from src.env.network import PYTHON_PROGRAM, NetworkInfo

Stage = Literal["green", "flash", "yellow", "all_red"]


class SignalTimer:
    def __init__(self, cfg: IntersectionCfg, net: NetworkInfo, traci, start_phase: int = 0):
        self.cfg = cfg
        self.net = net
        self.traci = traci
        self.phase = start_phase
        self.stage: Stage = "green"
        self.k = 0                       # second within the flashing green
        self.stage_start = 0.0
        self.next_phase: int | None = None

    def start(self, t: float) -> None:
        self.traci.trafficlight.setProgram(self.net.tls_id, PYTHON_PROGRAM)
        self._apply(t)

    def _apply(self, t: float, restart: bool = True) -> None:
        if restart:
            self.stage_start = t
        idx = self.net.python_phase_index(self.phase, self.stage, self.k if self.stage == "flash" else 0)
        self.traci.trafficlight.setPhase(self.net.tls_id, idx)

    def elapsed(self, t: float) -> float:
        return t - self.stage_start

    @property
    def in_green(self) -> bool:
        return self.stage == "green"

    def request_switch(self, t: float, next_phase: int) -> None:
        """Begin the clearance sequence towards next_phase (only valid during green)."""
        if self.stage != "green":
            raise RuntimeError("switch requested outside green")
        self.next_phase = next_phase
        self.k = 0
        self.stage = "flash" if self.cfg.timing.flash_green_s > 0 else "yellow"
        self._apply(t)

    def take_over(self, t: float, phase: int, green_started_at: float) -> None:
        """Python takes control at a green that SUMO's actuated program just started."""
        self.traci.trafficlight.setProgram(self.net.tls_id, PYTHON_PROGRAM)
        self.phase, self.stage, self.next_phase, self.k = phase, "green", None, 0
        self.traci.trafficlight.setPhase(self.net.tls_id, self.net.python_phase_index(phase, "green"))
        self.stage_start = green_started_at

    def tick(self, t: float) -> bool:
        """Advance clearance stages (call every second). Returns True when a new green just started."""
        tm = self.cfg.timing
        if self.stage == "flash":
            if self.elapsed(t) >= self.k + 1:
                self.k += 1
                if self.k >= tm.flash_green_s:
                    self.stage, self.k = "yellow", 0
                    self._apply(t)
                else:
                    self._apply(t, restart=False)
        elif self.stage == "yellow" and self.elapsed(t) >= tm.yellow_s:
            self.stage = "all_red"
            self._apply(t)
        elif self.stage == "all_red" and self.elapsed(t) >= tm.all_red_s:
            assert self.next_phase is not None
            self.phase, self.next_phase = self.next_phase, None
            self.stage = "green"
            self._apply(t)
            return True
        return False
