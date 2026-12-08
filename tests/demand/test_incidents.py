from datetime import date

import numpy as np
import pytest

from src.demand.calendar import all_dates
from src.demand.incidents import exclusive_turns, load_schedule, sample_schedule, save_schedule
from tests.conftest import with_updates

D = date(2026, 1, 5)


def test_deterministic(incidents_cfg, demand_cfg, inter_cfg):
    a = sample_schedule(D, incidents_cfg, demand_cfg, inter_cfg, seed=7)
    b = sample_schedule(D, incidents_cfg, demand_cfg, inter_cfg, seed=7)
    assert a == b
    days = all_dates(demand_cfg)[:10]
    s1 = [sample_schedule(d, incidents_cfg, demand_cfg, inter_cfg, seed=7) for d in days]
    s2 = [sample_schedule(d, incidents_cfg, demand_cfg, inter_cfg, seed=8) for d in days]
    assert s1 != s2


def test_disabled(incidents_cfg, demand_cfg, inter_cfg):
    off = with_updates(incidents_cfg, enabled=False)
    assert sample_schedule(D, off, demand_cfg, inter_cfg, seed=1) == []


@pytest.fixture(scope="module")
def many(incidents_cfg, demand_cfg, inter_cfg):
    """Schedules over all calendar days x 4 seeds."""
    return [sample_schedule(d, incidents_cfg, demand_cfg, inter_cfg, seed=s)
            for s in range(4) for d in all_dates(demand_cfg)]


def test_bounds(many, incidents_cfg, inter_cfg):
    lo, hi = (h * 3600 for h in incidents_cfg.active_window_h)
    for sched in many:
        for c in sched:
            spec = getattr(incidents_cfg, c.type)
            assert lo <= c.start_s <= hi
            dur_min = (c.end_s - c.start_s) / 60
            assert spec.duration_min[0] - 0.01 <= dur_min <= spec.duration_min[1] + 0.01
            assert c.approach in inter_cfg.approaches
            if c.type == "stalled_vehicle":
                assert c.lane in spec.lanes
                assert spec.position_from_stopline_m[0] <= c.distance_from_stopline_m <= spec.position_from_stopline_m[1]
            elif c.type == "lane_closure":
                assert c.lane in spec.lanes
            else:
                assert spec.multiplier[0] <= c.multiplier <= spec.multiplier[1]
                assert all(c.start_s <= v.depart < c.end_s for v in c.vehicles)
                assert all(v.route.startswith(f"r_{c.approach}_") for v in c.vehicles)


def test_no_overlap_on_same_approach(many, incidents_cfg):
    gap = incidents_cfg.min_gap_same_approach_min * 60
    for sched in many:
        for i, a in enumerate(sched):
            for b in sched[i + 1:]:
                if a.approach == b.approach:
                    assert b.start_s >= a.end_s + gap or a.start_s >= b.end_s + gap


def test_mean_rates(many, incidents_cfg):
    n = len(many)
    for kind in ("stalled_vehicle", "lane_closure", "demand_surge"):
        rate = getattr(incidents_cfg, kind).rate_per_day
        mean = sum(c.type == kind for s in many for c in s) / n
        # Poisson standard error, plus a little slack for rare overlap rejections
        assert abs(mean - rate) < 4 * np.sqrt(rate / n) + 0.05, kind


def test_surge_volume(many, demand_cfg):
    """Surge vehicle count is in the right ballpark of (multiplier - 1) x expected flow."""
    surges = [c for s in many for c in s if c.type == "demand_surge"]
    assert surges
    for c in surges:
        dur_h = (c.end_s - c.start_s) / 3600
        assert len(c.vehicles) <= (c.multiplier - 1) * demand_cfg.approaches[c.approach].peak_vph * 2.0 * dur_h + 10


def test_save_load_roundtrip(tmp_path, incidents_cfg, demand_cfg, inter_cfg):
    sched = sample_schedule(D, incidents_cfg, demand_cfg, inter_cfg, seed=3)
    save_schedule(sched, tmp_path / "inc.json")
    assert load_schedule(tmp_path / "inc.json") == sched


def test_exclusive_turns():
    # signal-controlled lanes: 2 through + left (right turns and U-turns have their own lanes)
    assert exclusive_turns(3, 0) == set()
    assert exclusive_turns(3, 1) == set()
    assert exclusive_turns(3, 2) == {"L"}
