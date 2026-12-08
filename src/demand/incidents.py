"""Incident generator: a seeded schedule per day, replayed through TraCI.

The schedule is sampled once per day (own RNG stream) and saved as incidents.json, so
every controller faces the exact same incidents.

Types
- stalled_vehicle: a stopped blocker vehicle mid-lane for a few minutes.
- lane_closure:    a blocker at the stop line + the lane closed to normal traffic.
- demand_surge:    extra vehicles on one approach (pre-sampled, added via TraCI).

When a lane is blocked at the stop line, turns that ONLY that lane serves (left from the
left-only lane) cannot be made; those drivers go straight instead (their destination is
changed), like real drivers who continue and U-turn later. Right turns and U-turns have
their own lanes and are not affected by lane incidents.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Literal

import numpy as np

from src.common.config import DemandCfg, IncidentsCfg, IntersectionCfg
from src.common.movements import (bay_edge, destination, first_in_edge, in_edge, lane_turns,
                                  last_out_edge, route_edges)
from src.common.seeding import rng_for
from src.demand.calendar import day_info
from src.demand.generator import BLOCKER_LENGTH_M, BLOCKER_TYPE, sample_vehicles
from src.demand.profiles import expected_rates

INCIDENTS_FILE = "incidents.json"
IncidentType = Literal["stalled_vehicle", "lane_closure", "demand_surge"]


@dataclass
class SurgeVehicle:
    id: str
    depart: float
    route: str
    vtype: str


@dataclass
class Incident:
    id: str
    type: IncidentType
    approach: str
    start_s: int
    end_s: int
    lane: int | None = None                 # lane index (None for surges)
    distance_from_stopline_m: float | None = None
    multiplier: float | None = None
    vehicles: list[SurgeVehicle] = field(default_factory=list)
    junction: str | None = None             # multi-junction networks: the junction; None = single intersection

    def active(self, t: float) -> bool:
        return self.start_s <= t < self.end_s


# ---------------------------------------------------------------- schedule
def _overlaps(c: Incident, placed: list[Incident], gap_s: float) -> bool:
    return any(
        p.approach == c.approach and c.start_s < p.end_s + gap_s and p.start_s < c.end_s + gap_s
        for p in placed
    )


def sample_schedule(
    d: date,
    inc: IncidentsCfg,
    demand: DemandCfg,
    inter: IntersectionCfg,
    seed: int,
    max_tries: int = 50,
    stream: str = "incidents",
    surge_sampler=None,
) -> list[Incident]:
    """Sample all incidents of one day. Deterministic for (seed, date, configs).
    stream: RNG stream name (one per junction in a multi-junction network). surge_sampler(c, rng) -> vehicles of a demand
    surge (default: single-intersection routes)."""
    if not inc.enabled:
        return []
    rng = rng_for(seed, d, stream)
    lo_s, hi_s = inc.active_window_h[0] * 3600, inc.active_window_h[1] * 3600
    gap_s = inc.min_gap_same_approach_min * 60
    approaches = list(inter.approaches)
    specs: list[tuple[IncidentType, Any]] = [
        ("stalled_vehicle", inc.stalled_vehicle),
        ("lane_closure", inc.lane_closure),
        ("demand_surge", inc.demand_surge),
    ]
    placed: list[Incident] = []
    for kind, spec in specs:
        for _ in range(int(rng.poisson(spec.rate_per_day))):
            dur = int(round(rng.uniform(*spec.duration_min) * 60))
            for _try in range(max_tries):
                start = int(rng.uniform(lo_s, hi_s))
                c = Incident(
                    id="",
                    type=kind,
                    approach=str(rng.choice(approaches)),
                    start_s=start,
                    end_s=start + dur,
                )
                if kind == "stalled_vehicle":
                    c.lane = int(rng.choice(spec.lanes))
                    c.distance_from_stopline_m = round(float(rng.uniform(*spec.position_from_stopline_m)), 1)
                elif kind == "lane_closure":
                    c.lane = int(rng.choice(spec.lanes))
                else:
                    c.multiplier = round(float(rng.uniform(*spec.multiplier)), 3)
                if not _overlaps(c, placed, gap_s):
                    placed.append(c)
                    break
    placed.sort(key=lambda x: (x.start_s, x.approach))
    for i, c in enumerate(placed):
        c.id = f"inc{i:02d}"
    if surge_sampler is None:
        _add_surge_vehicles(placed, d, demand, rng)
    else:
        for c in placed:
            if c.type == "demand_surge":
                c.vehicles = surge_sampler(c, rng)
    return placed


def _add_surge_vehicles(incidents: list[Incident], d: date, demand: DemandCfg, rng: np.random.Generator) -> None:
    exp = expected_rates(day_info(d, demand), demand)
    interval_s = demand.noise.interval_min * 60
    starts = exp["interval_start_s"].to_numpy()
    for c in incidents:
        if c.type != "demand_surge":
            continue
        extra = exp[c.approach].to_numpy() * (c.multiplier - 1.0)
        vs = sample_vehicles(extra, starts, interval_s, c.approach, demand, rng,
                             f"srg_{c.id}_", window_s=(c.start_s, c.end_s))
        vs.sort(key=lambda v: (v.depart, v.id))
        c.vehicles = [SurgeVehicle(v.id, v.depart, v.route, v.vtype) for v in vs]


def save_schedule(incidents: list[Incident], path: Path) -> None:
    path.write_text(json.dumps([asdict(c) for c in incidents], indent=2), encoding="utf-8")


def load_schedule(path: Path) -> list[Incident]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for r in raw:
        r["vehicles"] = [SurgeVehicle(**v) for v in r["vehicles"]]
        out.append(Incident(**r))
    return out


# ---------------------------------------------------------------- runtime injection
class SingleRoads:
    """Edge naming the injector needs, for the single intersection (a multi-junction network can
    supply its own object with the same interface)."""

    def __init__(self, inter: IntersectionCfg):
        self.aps = list(inter.approaches)

    def first(self, a: str) -> str:
        return first_in_edge(a)

    def bay(self, a: str) -> str:
        return bay_edge(a)

    def stop(self, a: str) -> str:
        return in_edge(a)

    def blocker_route(self, a: str, turn: str) -> list[str]:
        return route_edges(self.aps, a, turn)

    def dest_key(self, route: list[str], a: str) -> str:
        """Identifies where a vehicle on approach a leaves this junction (compared with dest_key_for)."""
        return route[-1]

    def dest_key_for(self, b: str) -> str:
        return last_out_edge(b)

    def exit_edge(self, b: str) -> str:
        """Target edge for a driver re-routed to leave on leg b."""
        return last_out_edge(b)


def exclusive_turns(in_lanes: int, lane: int) -> set[str]:
    """Turns that no other incoming lane can make."""
    others = {t for k in range(in_lanes) if k != lane for t in lane_turns(in_lanes, k)}
    return set(lane_turns(in_lanes, lane)) - others


class IncidentInjector:
    """Applies an incident schedule to a running simulation (traci or libsumo module).
    Lane incidents are on the signal-controlled lanes (index 0 = kerb-side through lane, last =
    left lane); positions are measured back from the stop line along the lane's chain of road
    sections (NetworkInfo.full_chains / lane_offsets)."""

    def __init__(self, incidents: list[Incident], inter: IntersectionCfg, net, traci, roads=None):
        self.incidents = incidents
        self.inter = inter
        self.net = net
        self.traci = traci
        self.roads = roads or SingleRoads(inter)
        self._started: set[str] = set()
        self._ended: set[str] = set()
        self.effective_start: dict[str, float] = {}   # when the blockage actually took effect
        self.rerouted = 0
        self._spot: dict[str, tuple[str, int, float]] = {}   # incident -> (edge, lane index, pos)

    def blocker_id(self, c: Incident) -> str:
        return f"blk_{c.id}"

    def setup(self) -> None:
        """Queue all surge vehicles (they carry their own depart times)."""
        tc = self.traci
        for c in self.incidents:
            for v in c.vehicles:
                tc.vehicle.add(v.id, v.route, typeID=v.vtype, depart=f"{v.depart:.2f}",
                               departLane="best", departSpeed="max")

    def active(self, t: float) -> list[Incident]:
        """Incidents whose effect is present right now. A blocker can only be inserted once its
        spot is free (e.g. after the standing queue clears), so lane incidents count as active
        from that moment, not from the scheduled start."""
        return [c for c in self.incidents
                if c.id in self.effective_start and c.id not in self._ended]

    def step(self, t: float) -> None:
        """Call once per simulation second (after simulationStep)."""
        tc = self.traci
        for c in self.incidents:
            if c.id not in self._started and t >= c.start_s:
                self._start(c)
                self._started.add(c.id)
            if c.id in self._started and c.id not in self.effective_start and c.id not in self._ended:
                if c.type == "demand_surge" or self.blocker_id(c) in tc.vehicle.getIDList():
                    self.effective_start[c.id] = t
            if c.id in self._started and c.id not in self._ended and t >= c.end_s:
                self._end(c)
                self._ended.add(c.id)
        for c in self.active(t):
            if c.type != "demand_surge":
                self._handle_blocked_lane(c)

    # -- internals
    def locate(self, approach: str, lane: int, dist: float) -> tuple[str, int, float]:
        """(edge, lane index on that edge, position) `dist` metres before the stop line on the
        signal-controlled lane `lane`, walking upstream through the lane's road sections.
        The blocker's whole body stays on that section: its tail must not reach back into the
        junction before it (where e.g. the free right lane splits off), so the spot moves up to
        one body length towards the stop line."""
        chain = self.net.full_chains[self.net.in_lanes[approach][lane]]
        min_pos = BLOCKER_LENGTH_M + 1.5
        for ln in chain:
            off, length = self.net.lane_offsets[ln], self.net.lane_lengths[ln]
            if dist <= off + length:
                edge, idx = ln.rsplit("_", 1)
                return edge, int(idx), min(max(min_pos, off + length - dist), length - 1.0)
        edge, idx = chain[-1].rsplit("_", 1)
        return edge, int(idx), min_pos

    def _start(self, c: Incident) -> None:
        if c.type == "demand_surge":
            return
        tc = self.traci
        dist = c.distance_from_stopline_m if c.type == "stalled_vehicle" else 1.0
        edge, idx, pos = self.locate(c.approach, c.lane, dist)
        self._spot[c.id] = (edge, idx, pos)
        turn = "L" if c.lane == self.inter.in_lanes - 1 else "T"
        full = self.roads.blocker_route(c.approach, turn)
        rid = f"blkr_{c.id}"
        if rid not in tc.route.getIDList():
            tc.route.add(rid, full[full.index(edge):])
        vid = self.blocker_id(c)
        tc.vehicle.add(vid, rid, typeID=BLOCKER_TYPE, depart="now",
                       departLane=str(idx), departPos=f"{pos:.1f}", departSpeed="0")
        tc.vehicle.setLaneChangeMode(vid, 0)
        # A real stop (not just speed 0): stopped vehicles are never teleported as "jammed".
        tc.vehicle.setStop(vid, edge, pos=pos + 0.5, laneIndex=idx,
                           duration=float(c.end_s - c.start_s + 3600))

    def _end(self, c: Incident) -> None:
        if c.type == "demand_surge":
            return
        tc = self.traci
        vid = self.blocker_id(c)
        if vid in tc.vehicle.getIDList() or vid in tc.simulation.getPendingVehicles():
            tc.vehicle.remove(vid)

    def _merge_lane(self, lane: int) -> int:
        """Adjacent controlled lane drivers merge into (never the left-only lane)."""
        return 1 if lane == 0 else lane - 1

    def _dist(self, vid: str) -> float | None:
        ln = self.traci.vehicle.getLaneID(vid)
        if ln not in self.net.lane_offsets:
            return None
        return self.net.dist_to_stop(ln, self.traci.vehicle.getLanePosition(vid))

    def _handle_blocked_lane(self, c: Incident) -> None:
        """Drivers behind the blocker merge into the adjacent lane. If their turn is only possible
        from the blocked lane (a closure at the stop line, or a stall in the left-only lane), they
        go straight instead."""
        tc = self.traci
        bid = self.blocker_id(c)
        if bid not in tc.vehicle.getIDList():
            return  # blocker not inserted yet (spot occupied); retry next step
        bdist = self._dist(bid) or 0.0
        reroute = c.type == "lane_closure" or c.lane == self.inter.in_lanes - 1
        aps = self.inter.approaches
        rd = self.roads
        blocked_dest = {rd.dest_key_for(destination(aps, c.approach, t))
                        for t in exclusive_turns(self.inter.in_lanes, c.lane)} if reroute else set()
        through = rd.exit_edge(destination(aps, c.approach, "T"))
        if blocked_dest:  # whole approach: drivers in other lanes would otherwise wait to merge in
            for e in (rd.first(c.approach), rd.bay(c.approach), rd.stop(c.approach)):
                for vid in tc.edge.getLastStepVehicleIDs(e):
                    if vid.startswith("blk_") or rd.dest_key(tc.vehicle.getRoute(vid), c.approach) not in blocked_dest:
                        continue
                    d = self._dist(vid)
                    if d is None or d > bdist + 1.0:
                        tc.vehicle.changeTarget(vid, through)
                        self.rerouted += 1
        # every road section of the blocked lane behind the blocker (the stop-line section is short,
        # so drivers must already move over on the sections before it)
        merge = self._merge_lane(c.lane)
        stop_edge = rd.stop(c.approach)
        # Right-turners share the kerb lane's upstream sections and leave it for the free right lane
        # at the start of the stop-line section. If the blocker sits on that section, they never
        # pass it: they stay in the kerb lane (pushed out, they could not cross the blocked lane
        # back) and move into the right lane once on the stop-line section.
        right_out = rd.dest_key_for(destination(aps, c.approach, "R"))
        spare_right = (self.inter.free_right_lane and c.lane == 0
                       and self._spot[c.id][0] == stop_edge)
        for ln in self.net.full_chains[self.net.in_lanes[c.approach][c.lane]]:
            edge, e_idx = ln.rsplit("_", 1)
            e_idx = int(e_idx)
            target = e_idx - c.lane + merge                    # same offset in that edge's lane numbering
            for vid in tc.lane.getLastStepVehicleIDs(ln):
                route = tc.vehicle.getRoute(vid)
                if vid.startswith("blk_") or stop_edge not in route:
                    continue                                   # U-turners never reach the blocked lane
                d = self.net.dist_to_stop(ln, tc.vehicle.getLanePosition(vid))
                if d <= bdist + 1.0:
                    continue
                if spare_right and rd.dest_key(route, c.approach) == right_out:
                    if edge == stop_edge:
                        tc.vehicle.changeLane(vid, e_idx - 1, 3.0)
                    continue
                tc.vehicle.changeLane(vid, target, 3.0)
        if self._spot[c.id][0] == stop_edge:
            self._unstick_far_side(c)

    def _unstick_far_side(self, c: Incident) -> None:
        """A driver on the stop-line section, on the far side of the blocked lane (seen from the
        lanes its route needs), cannot cross it any more: it takes a turn its own lane allows,
        as a real driver would, instead of waiting there until it is teleported."""
        tc = self.traci
        stop_edge = self.roads.stop(c.approach)
        lanes = self.net.in_lanes[c.approach]
        for j in range(c.lane + 1, len(lanes)):
            for vid in tc.lane.getLastStepVehicleIDs(lanes[j]):
                if vid.startswith("blk_"):
                    continue
                route = tc.vehicle.getRoute(vid)
                i = route.index(stop_edge) if stop_edge in route else -1
                if i < 0 or i + 1 >= len(route):
                    continue
                reachable = {lk[0].rsplit("_", 1)[0] for lk in tc.lane.getLinks(lanes[j])}
                if route[i + 1] in reachable:
                    continue
                turn = lane_turns(self.inter.in_lanes, j)[0]
                tc.vehicle.changeTarget(vid, self.roads.exit_edge(destination(self.inter.approaches,
                                                                              c.approach, turn)))
                self.rerouted += 1
