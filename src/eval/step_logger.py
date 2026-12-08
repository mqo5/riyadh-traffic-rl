"""Per-step logging of per-approach traffic state to a (gzipped) CSV.

Columns (one row per log time and approach):
  time_s, approach, phase, stage,
  queue_veh            vehicles on the approach's incoming lanes with speed < 0.1 m/s
  vehicle_count        vehicles on the incoming lanes
  waiting_time_sum_s   sum of accumulated waiting time of those vehicles
  max_wait_s           max accumulated waiting time among them (fairness)
  arrivals             vehicles crossing the upstream loops since the previous row (inflow)
  departures           vehicles crossing the stop-line loops since the previous row (throughput)
  backlog_veh          vehicles waiting to be inserted (queue spilled back past the edge start)
  incident_active, incident_type, incident_lane, incident_id
  teleports_cum        cumulative SUMO teleports (should stay ~0)
Incident blocker vehicles are excluded from every count.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.demand.incidents import IncidentInjector
from src.env.network import NetworkInfo

HALT_SPEED = 0.1
COLUMNS = [
    "time_s", "approach", "phase", "stage", "queue_veh", "vehicle_count", "waiting_time_sum_s",
    "max_wait_s", "arrivals", "departures", "backlog_veh", "incident_active", "incident_type",
    "incident_lane", "incident_id", "teleports_cum",
]
STAGES = ("green", "flash", "yellow", "all_red")


def entry_of_vehicle(vid: str) -> tuple[str, str]:
    """(junction, approach) where a generated vehicle enters. Single intersection: '<A><turn>_<k>' or
    'srg_<inc>_<A><turn>_<k>' -> ('', A). Multi-junction: '<j>.<A>_<k>' or 'srg_<j>.<inc>_<j>.<A>_<k>'."""
    if vid.startswith("srg_"):
        vid = vid.split("_", 2)[2]
    head = vid.split("_", 1)[0]
    if "." in head:
        j, a = head.split(".", 1)
        return j, a[0]
    return "", vid[0]


def approach_of_vehicle(vid: str) -> str:
    return entry_of_vehicle(vid)[1]


def _is_blocker(vid: str) -> bool:
    return vid.startswith("blk_")


class StepLogger:
    def __init__(self, net: NetworkInfo, traci, interval_s: int, injector: IncidentInjector | None):
        self.net = net
        self.traci = traci
        self.interval_s = interval_s
        self.injector = injector
        self.rows: list[tuple] = []
        self._stop_loops = {a: [net.det("e1s", a, i) for i in range(len(l))] for a, l in net.in_lanes.items()}
        self._up_loops = {a: [net.det("e1u", a, i) for i in range(len(l))] for a, l in net.arrival_lanes.items()}
        self._prev_ids: dict[str, set[str]] = {}
        self._arr = {a: 0 for a in net.approaches}
        self._dep = {a: 0 for a in net.approaches}
        self.teleports = 0

    def _count_new(self, det: str) -> int:
        ids = set(self.traci.inductionloop.getLastStepVehicleIDs(det))
        prev = self._prev_ids.get(det, set())
        self._prev_ids[det] = ids
        return sum(1 for v in ids - prev if not _is_blocker(v))

    def on_step(self, t: float) -> None:
        """Call after every simulationStep."""
        tc = self.traci
        self.teleports += tc.simulation.getStartingTeleportNumber()
        for a in self.net.approaches:
            self._arr[a] += sum(self._count_new(d) for d in self._up_loops[a])
            self._dep[a] += sum(self._count_new(d) for d in self._stop_loops[a])
        if int(round(t)) % self.interval_s == 0:
            self._snapshot(t)

    def _snapshot(self, t: float) -> None:
        tc = self.traci
        p, stage = self.net.stage_of(tc.trafficlight.getPhase(self.net.tls_id))
        phase = self.net.phase_names[p]
        backlog = {a: 0 for a in self.net.approaches}
        for vid in tc.simulation.getPendingVehicles():
            if not _is_blocker(vid):
                j, a = entry_of_vehicle(vid)
                if j == self.net.prefix:            # multi-junction: count at the junction where it enters
                    backlog[a] += 1
        active = self.injector.active(t) if self.injector else []
        for a in self.net.approaches:
            q = n = 0
            wsum = wmax = 0.0
            for lane in self.net.approach_lanes[a]:
                for vid in tc.lane.getLastStepVehicleIDs(lane):
                    if _is_blocker(vid):
                        continue
                    n += 1
                    if tc.vehicle.getSpeed(vid) < HALT_SPEED:
                        q += 1
                    w = tc.vehicle.getAccumulatedWaitingTime(vid)
                    wsum += w
                    wmax = max(wmax, w)
            incs = [c for c in active if c.approach == a]
            self.rows.append((
                int(round(t)), a, phase, stage, q, n, round(wsum, 1), round(wmax, 1),
                self._arr[a], self._dep[a], backlog[a], int(bool(incs)),
                "+".join(c.type for c in incs), "+".join("" if c.lane is None else str(c.lane) for c in incs),
                "+".join(c.id for c in incs), self.teleports,
            ))
            self._arr[a] = 0
            self._dep[a] = 0

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=COLUMNS)

    def save(self, path: Path) -> pd.DataFrame:
        df = self.frame()
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        return df
