"""Contract of the shared observation format (frozen, hard rule 3)."""
import json
from dataclasses import fields

import pytest

from src.observation.base import IntersectionObservation, LaneObservation, ObservationSource

# gap_s (optional, default None) added 2026-12-04 with the owner's OK (decide-fast test, hard rule 3)
FROZEN_FIELDS = ["lane_id", "approach", "lane_index", "valid", "vehicle_count", "queue_length",
                 "mean_speed", "flow_in", "flow_out", "lane_blocked", "stopped_vehicle", "confidence", "gap_s"]


def lane(**kw) -> LaneObservation:
    base = dict(lane_id="N_in_0", approach="N", lane_index=0, valid=True, vehicle_count=5, queue_length=3,
                mean_speed=2.5, flow_in=1, flow_out=2, lane_blocked=False, stopped_vehicle=False, confidence=0.9)
    base.update(kw)
    return LaneObservation(**base)


def test_format_is_frozen():
    """Changing the observation fields needs the owner's approval (CLAUDE.md hard rule 3)."""
    assert [f.name for f in fields(LaneObservation)] == FROZEN_FIELDS


def test_valid_lane_ok():
    lo = lane()
    assert lo.valid and lo.queue_length <= lo.vehicle_count
    assert lane(vehicle_count=0, queue_length=0, mean_speed=None).mean_speed is None


@pytest.mark.parametrize("bad", [
    dict(confidence=1.2), dict(confidence=-0.1), dict(vehicle_count=-1), dict(queue_length=6),
    dict(flow_in=None), dict(mean_speed=-1.0),
])
def test_invalid_values_rejected(bad):
    with pytest.raises(ValueError):
        lane(**bad)


def test_missing_lane():
    m = LaneObservation.missing("E_in_2", "E", 2)
    assert not m.valid and m.confidence == 0.0
    assert m.vehicle_count is None and m.mean_speed is None and not m.lane_blocked
    with pytest.raises(ValueError):  # invalid lanes cannot carry values or flags
        lane(valid=False)
    with pytest.raises(ValueError):
        LaneObservation("x", "N", 0, False, None, None, None, None, None, True, False, 0.0)


def test_intersection_observation():
    lanes = {"N_in_0": lane(), "N_in_1": lane(lane_id="N_in_1", lane_index=1, confidence=0.6),
             "E_in_0": LaneObservation.missing("E_in_0", "E", 0)}
    obs = IntersectionObservation(100.0, 101.0, "sim", lanes)
    assert obs.age_s == 1.0
    assert not obs.valid and obs.missing_lanes == ["E_in_0"]
    assert obs.min_confidence() == 0.0
    assert [lo.lane_index for lo in obs.by_approach("N")] == [0, 1]
    json.dumps(obs.to_dict())  # JSON-serializable for the decision log
    full = IntersectionObservation(100.0, 101.0, "sim", {k: v for k, v in lanes.items() if k != "E_in_0"})
    assert full.valid


def test_source_is_abstract():
    with pytest.raises(TypeError):
        ObservationSource()

    class Replay(ObservationSource):
        name = "replay"

        def lane_ids(self):
            return ["N_in_0"]

        def observe(self, t):
            return IntersectionObservation(t, t, self.name, {"N_in_0": lane()})

    src = Replay()
    obs = src.observe(5.0)
    assert set(obs.lanes) == set(src.lane_ids())


def test_camera_zone_must_match_detectors(exp2_cfg):
    from tests.conftest import with_updates
    with pytest.raises(ValueError, match="zone_length_m"):
        with_updates(exp2_cfg, observation={"camera": {"zone_length_m": 150.0}})
