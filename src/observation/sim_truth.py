"""Ground truth of what a perfect camera would see, read from SUMO.

Per second (cheap, detector-level calls only):
  - lane signal state -> cumulative green seconds per lane
  - E2 zone detector ids -> vehicles entering the zone (flow_in)
  - E1 stop-line loop ids -> stop-line crossings (flow_out) and time of the last crossing
At capture time (every camera interval) the vehicles in each zone are read in detail.

Incident flags use the camera rules from configs/observation.yaml (same as Phase 6 CV).
Times are GREEN seconds accumulated across cycles, so short actuated greens add up:
  stopped_vehicle: a vehicle has stayed stationary through >= N s of green and has >= G m of
                   free road ahead (a normal queued car has its leader right in front of it)
  lane_blocked:    vehicles were waiting in the zone through >= W s of green with no stop-line
                   crossing (counter resets on any crossing or when the zone queue empties)
Incident blocker vehicles are physical cars, so the camera sees them like any other vehicle.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from src.common.config import IntersectionCfg, RulesCfg
from src.common.movements import lane_turns, movement_id
from src.env.network import NetworkInfo
from src.observation.base import LaneObservation


@dataclass(frozen=True)
class TruthVehicle:
    id: str
    dist_m: float          # distance of the vehicle front to the stop line
    length_m: float
    speed: float
    halted_s: float        # time stationary, tracked across camera frames (like a CV tracker)
    vtype: str


@dataclass(frozen=True)
class LaneTruth:
    lane_id: str
    approach: str
    lane_index: int
    time_s: float
    green: bool
    green_for_s: float
    vehicles: tuple[TruthVehicle, ...]   # ordered front (stop line) to back
    flow_in: int
    flow_out: int
    stopped_vehicle: bool
    lane_blocked: bool
    halt_speed: float
    vd_crossings: tuple[float, ...] = ()   # seconds with a vehicle on the virtual-detector line (gap_detector)
    vd_dist_m: float = 0.0                 # distance of that line to the stop line

    @property
    def queue(self) -> int:
        return sum(v.speed < self.halt_speed for v in self.vehicles)

    def perfect(self) -> LaneObservation:
        """What an error-free camera would report."""
        n = len(self.vehicles)
        return LaneObservation(
            lane_id=self.lane_id, approach=self.approach, lane_index=self.lane_index, valid=True,
            vehicle_count=n, queue_length=self.queue,
            mean_speed=(sum(v.speed for v in self.vehicles) / n) if n else None,
            flow_in=self.flow_in, flow_out=self.flow_out, lane_blocked=self.lane_blocked,
            stopped_vehicle=self.stopped_vehicle, confidence=1.0,
        )


def free_gap_ahead(vehicles: tuple[TruthVehicle, ...], k: int) -> float:
    """Free road in front of vehicle k (to its leader's rear, or to the stop line)."""
    v = vehicles[k]
    if k == 0:
        return v.dist_m
    lead = vehicles[k - 1]
    return v.dist_m - lead.dist_m - lead.length_m


class TruthTracker:
    def __init__(self, rules: RulesCfg, inter: IntersectionCfg, net: NetworkInfo, traci, gap_detector: bool = False):
        self.rules = rules
        self.net = net
        self.traci = traci
        self.lanes: list[tuple[str, str, int]] = [
            (lane, a, i) for a in net.approaches for i, lane in enumerate(net.in_lanes[a])
        ]
        # TLS link indices whose green means "this lane may go"
        self._links: dict[str, list[int]] = {}
        for lane, a, i in self.lanes:
            moves = {movement_id(a, t) for t in lane_turns(inter.in_lanes, i)}
            self._links[lane] = [k for k, m in enumerate(net.link_movements) if m in moves]
        self._t0: float | None = None
        self._green_cum: dict[str, list[int]] = {lane: [] for lane, _, _ in self.lanes}  # per second
        self._green_since: dict[str, float | None] = {lane: None for lane, _, _ in self.lanes}
        self._last_cross: dict[str, float] = {lane: -math.inf for lane, _, _ in self.lanes}
        self._blocked_green: dict[str, int] = {lane: 0 for lane, _, _ in self.lanes}
        self._zone_ids: dict[str, set[str]] = {lane: set() for lane, _, _ in self.lanes}
        self._loop_ids: dict[str, set[str]] = {lane: set() for lane, _, _ in self.lanes}
        self._flow_in: dict[str, int] = {lane: 0 for lane, _, _ in self.lanes}
        self._flow_out: dict[str, int] = {lane: 0 for lane, _, _ in self.lanes}
        # first capture time each vehicle was seen stationary (SUMO's waiting time ignores planned
        # stops, so a stalled blocker would never look stationary; a camera tracker sees it)
        self._halt_since: dict[str, float] = {}
        # virtual detector (optional): the line of SUMO's actuated detector on the lane's bay section
        self._vd: dict[str, tuple[str, float]] = {}            # lane -> (detector id, distance to stop line)
        self._vd_ids: dict[str, set[str]] = {}
        self._vd_cross: dict[str, list[float]] = {}
        if gap_detector:
            self._vd = self._find_virtual_detectors()
            self._vd_ids = {lane: set() for lane in self._vd}
            self._vd_cross = {lane: [] for lane in self._vd}

    def _find_virtual_detectors(self) -> dict[str, tuple[str, float]]:
        from src.common.movements import bay_edge
        from src.env.network import ACTUATED_PROGRAM, pid
        tc = self.traci
        head = f"{self.net.tls_id}_{ACTUATED_PROGRAM}_D"
        by_lane = {tc.inductionloop.getLaneID(d): d for d in tc.inductionloop.getIDList() if d.startswith(head)}
        out = {}
        for lane, a, i in self.lanes:
            bay = f"{pid(self.net.prefix, bay_edge(a))}_{i}"      # bay lane i feeds controlled lane i
            if bay not in by_lane:
                raise RuntimeError(f"no actuated detector on {bay} (needed by the camera gap detector)")
            d = by_lane[bay]
            dist = self.net.lane_offsets[bay] + self.net.lane_lengths[bay] - tc.inductionloop.getPosition(d)
            out[lane] = (d, dist)
        return out

    def _det(self, kind: str, approach: str, i: int) -> str:
        return self.net.det(kind, approach, i)

    def green_seconds(self, lane: str, since: float, until: float) -> int:
        """Green seconds of a lane in (since, until], from the per-second cumulative counter."""
        cum = self._green_cum[lane]
        if not cum or self._t0 is None:
            return 0

        def at(t: float) -> int:
            if t - self._t0 < 0:  # also handles -inf ("never crossed")
                return 0
            k = int(round(t - self._t0))
            return cum[min(k, len(cum) - 1)]

        return at(until) - at(since)

    def step(self, t: float) -> None:
        """Call after every simulation step (1 s)."""
        tc = self.traci
        if self._t0 is None:
            self._t0 = t
        state = tc.trafficlight.getRedYellowGreenState(self.net.tls_id)
        for lane, a, i in self.lanes:
            green = any(state[k] in "Gg" for k in self._links[lane])
            cum = self._green_cum[lane]
            cum.append((cum[-1] if cum else 0) + int(green))
            if green and self._green_since[lane] is None:
                self._green_since[lane] = t
            elif not green:
                self._green_since[lane] = None
            zone = set(tc.lanearea.getLastStepVehicleIDs(self._det("e2", a, i)))
            self._flow_in[lane] += len(zone - self._zone_ids[lane])
            self._zone_ids[lane] = zone
            loop = {v for v in tc.inductionloop.getLastStepVehicleIDs(self._det("e1s", a, i))
                    if not v.startswith("blk_")}
            crossed = loop - self._loop_ids[lane]
            if crossed:
                self._flow_out[lane] += len(crossed)
                self._last_cross[lane] = t
            self._loop_ids[lane] = loop
            if lane in self._vd:
                # presence, like a loop detector: a vehicle standing on the line (a queue reaching back
                # over it) counts every second, not only when it arrives
                ids = {v for v in tc.inductionloop.getLastStepVehicleIDs(self._vd[lane][0]) if not v.startswith("blk_")}
                if ids:
                    self._vd_cross[lane].append(t)
                self._vd_ids[lane] = ids
            # green seconds with vehicles waiting and nothing discharging
            waiting = tc.lanearea.getLastStepHaltingNumber(self._det("e2", a, i)) > 0
            if crossed or not waiting:
                self._blocked_green[lane] = 0
            elif green:
                self._blocked_green[lane] += 1

    def capture(self, t: float) -> dict[str, LaneTruth]:
        """Full truth for every lane at time t; resets the flow counters."""
        tc = self.traci
        r = self.rules
        out: dict[str, LaneTruth] = {}
        halt_since: dict[str, float] = {}
        for lane, a, i in self.lanes:
            vehicles = []
            for vid in self._zone_ids[lane]:
                speed = tc.vehicle.getSpeed(vid)
                if speed < r.halt_speed_mps:
                    halt_since[vid] = self._halt_since.get(vid, t)
                vlane = tc.vehicle.getLaneID(vid)   # the zone may span several road sections
                dist = (self.net.dist_to_stop(vlane, tc.vehicle.getLanePosition(vid))
                        if vlane in self.net.lane_offsets else 0.0)
                vehicles.append(TruthVehicle(
                    id=vid,
                    dist_m=max(0.0, dist),
                    length_m=tc.vehicle.getLength(vid),
                    speed=speed,
                    halted_s=t - halt_since[vid] if vid in halt_since else 0.0,
                    vtype=tc.vehicle.getTypeID(vid),
                ))
            vehicles.sort(key=lambda v: (v.dist_m, v.id))
            vehicles = tuple(vehicles)
            gs = self._green_since[lane]
            green = gs is not None
            queue = sum(v.speed < r.halt_speed_mps for v in vehicles)
            stopped = any(
                v.speed < r.halt_speed_mps
                and self.green_seconds(lane, t - v.halted_s, t) >= r.stopped_vehicle_min_s
                and free_gap_ahead(vehicles, k) >= r.stopped_min_clear_gap_m
                for k, v in enumerate(vehicles)
            )
            blocked = queue > 0 and self._blocked_green[lane] >= r.blocked_window_s
            vd = self._vd.get(lane)
            out[lane] = LaneTruth(lane, a, i, t, green, (t - gs) if green else 0.0, vehicles,
                                  self._flow_in[lane], self._flow_out[lane], stopped, blocked,
                                  r.halt_speed_mps, tuple(self._vd_cross.get(lane, ())), vd[1] if vd else 0.0)
            self._flow_in[lane] = 0
            self._flow_out[lane] = 0
            if vd:
                self._vd_cross[lane] = []
        self._halt_since = halt_since  # vehicles that moved or left the zone are forgotten
        return out
