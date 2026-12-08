"""The shared observation format. Simulated and real cameras both produce exactly this.

FROZEN FORMAT (hard rule 3): do not change fields without asking the project owner.

Per incoming lane (LaneObservation), describing the camera zone at the stop-line end of the lane:
  valid            False when the lane's camera frame is missing (dropout / outage)
  vehicle_count    vehicles seen in the zone
  queue_length     stopped vehicles (speed < halt threshold) seen in the zone
  mean_speed       mean speed of seen vehicles, m/s (None when no vehicle is seen)
  flow_in          vehicles that entered the zone since the previous observation
  flow_out         vehicles that crossed the stop line since the previous observation
  lane_blocked     no discharge during green while vehicles are queued
  stopped_vehicle  a vehicle stationary for a long time while its lane is green
  confidence       0..1, the camera's own reliability estimate (0 when invalid)
  gap_s            OPTIONAL (added 2026-12-04 with the owner's OK): seconds since the camera last saw a
                   vehicle on a virtual detector line ~2 s of travel before the stop line (where SUMO's
                   actuated detectors sit; 0 while one stands on it); None without a virtual detector
When valid is False all numeric fields are None, flags are False and confidence is 0.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class LaneObservation:
    lane_id: str
    approach: str
    lane_index: int
    valid: bool
    vehicle_count: int | None
    queue_length: int | None
    mean_speed: float | None
    flow_in: int | None
    flow_out: int | None
    lane_blocked: bool
    stopped_vehicle: bool
    confidence: float
    gap_s: float | None = None     # optional (camera virtual detector): s since a vehicle last crossed it

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"{self.lane_id}: confidence {self.confidence} outside [0, 1]")
        numeric = (self.vehicle_count, self.queue_length, self.flow_in, self.flow_out)
        if self.valid:
            if any(v is None or v < 0 for v in numeric):
                raise ValueError(f"{self.lane_id}: valid observation needs non-negative counts")
            if self.queue_length > self.vehicle_count:
                raise ValueError(f"{self.lane_id}: queue_length > vehicle_count")
            if self.mean_speed is not None and self.mean_speed < 0:
                raise ValueError(f"{self.lane_id}: negative mean_speed")
            if self.gap_s is not None and self.gap_s < 0:
                raise ValueError(f"{self.lane_id}: negative gap_s")
        else:
            if any(v is not None for v in numeric) or self.mean_speed is not None or self.gap_s is not None:
                raise ValueError(f"{self.lane_id}: invalid observation must not carry values")
            if self.lane_blocked or self.stopped_vehicle or self.confidence != 0.0:
                raise ValueError(f"{self.lane_id}: invalid observation must have no flags and confidence 0")

    @classmethod
    def missing(cls, lane_id: str, approach: str, lane_index: int) -> "LaneObservation":
        return cls(lane_id, approach, lane_index, False, None, None, None, None, None, False, False, 0.0)


@dataclass(frozen=True)
class IntersectionObservation:
    """All lanes at one moment. `time_s` = when the scene was captured, `received_s` = delivery."""

    time_s: float
    received_s: float
    source: str
    lanes: dict[str, LaneObservation] = field(default_factory=dict)

    @property
    def age_s(self) -> float:
        return self.received_s - self.time_s

    @property
    def valid(self) -> bool:
        """True when every lane has a valid observation."""
        return bool(self.lanes) and all(lo.valid for lo in self.lanes.values())

    @property
    def missing_lanes(self) -> list[str]:
        return [k for k, lo in self.lanes.items() if not lo.valid]

    def min_confidence(self) -> float:
        return min((lo.confidence for lo in self.lanes.values()), default=0.0)

    def by_approach(self, approach: str) -> list[LaneObservation]:
        return sorted((lo for lo in self.lanes.values() if lo.approach == approach), key=lambda x: x.lane_index)

    def to_dict(self) -> dict:
        """Plain dict for JSON decision logs."""
        return {"time_s": self.time_s, "received_s": self.received_s, "source": self.source,
                "lanes": {k: asdict(v) for k, v in self.lanes.items()}}


class ObservationSource(ABC):
    """Anything that delivers IntersectionObservations: simulated camera, real camera, replay."""

    name: str = "abstract"

    @abstractmethod
    def lane_ids(self) -> list[str]:
        """Incoming lanes this source reports, in a fixed order."""

    @abstractmethod
    def observe(self, t: float) -> IntersectionObservation:
        """Latest observation available at time t (it may describe an earlier moment)."""
