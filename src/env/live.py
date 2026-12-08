"""Live runs for the dashboard: pace the simulation to N x real time, report progress, stop on request.

A LivePacer is a SimulationRunner hook. Every simulated second it sleeps until the wall clock has
caught up with (sim time / speed), writes status.json every `status_every_s` simulated seconds, and
ends the run when a file named STOP appears in the live folder (the dashboard's Stop button).
It never changes the control: the same RLController, safety layer and fallback as in Phase 5.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

STATUS = "status.json"
STOP = "STOP"


class LiveStopped(Exception):
    """Raised inside the run loop when the dashboard asked the live run to stop."""


def write_status(folder: Path, **fields) -> None:
    tmp = folder / (STATUS + ".tmp")
    tmp.write_text(json.dumps(fields), encoding="utf-8")
    tmp.replace(folder / STATUS)                # atomic: the dashboard never reads half a file


def read_status(folder: Path) -> dict | None:
    p = folder / STATUS
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


class LivePacer:
    def __init__(self, folder: Path, speed: float, begin_s: float, end_s: float, status_every_s: int = 5,
                 clock=time.perf_counter, sleep=time.sleep):
        if speed <= 0:
            raise ValueError("speed must be > 0")
        self.folder = folder
        self.speed = speed
        self.begin_s, self.end_s = begin_s, end_s
        self.every = status_every_s
        self.clock, self.sleep = clock, sleep
        self._t0: float | None = None
        self._w0 = 0.0

    def on_start(self, traci, t: float, info, net, injector) -> None:
        self._t0, self._w0 = t, self.clock()
        write_status(self.folder, state="running", t=t, begin_s=self.begin_s, end_s=self.end_s, speed=self.speed)

    def on_step(self, t: float) -> None:
        due = self._w0 + (t - self._t0) / self.speed
        wait = due - self.clock()
        if wait > 0:
            self.sleep(wait)
        if int(t) % self.every == 0:
            if (self.folder / STOP).exists():
                write_status(self.folder, state="stopped", t=t, begin_s=self.begin_s, end_s=self.end_s,
                             speed=self.speed)
                raise LiveStopped(f"stopped at t={t}")
            write_status(self.folder, state="running", t=t, begin_s=self.begin_s, end_s=self.end_s,
                         speed=self.speed)

    def on_end(self, out_dir: Path) -> dict:
        write_status(self.folder, state="finished", t=self.end_s, begin_s=self.begin_s, end_s=self.end_s,
                     speed=self.speed, out_dir=str(out_dir))
        return {}
