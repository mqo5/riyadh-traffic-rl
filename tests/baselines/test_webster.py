import pytest

from src.baselines.webster import (
    compute_plans,
    design_plan,
    lost_time_per_phase,
    plan_for,
    webster_cycle,
)
from src.env.safety_config import check_cyclic_program


def test_textbook_cycle():
    # L = 16 s, Y = 0.6 -> C0 = (1.5*16 + 5) / 0.4 = 72.5 s
    assert webster_cycle(16, 0.6, 0, 1000) == pytest.approx(72.5)


def test_cycle_clamping():
    assert webster_cycle(20, 0.05, 60, 150) == 60
    assert webster_cycle(20, 0.9, 60, 150) == 150
    assert webster_cycle(20, 1.2, 60, 150) == 150  # oversaturated


def test_lost_time(inter_cfg):
    # startup 2 + flashing green 3 + yellow 3 + all-red 2 - extension 2
    assert lost_time_per_phase(inter_cfg) == pytest.approx(8.0)


def test_design_plan_properties(inter_cfg, demand_cfg):
    flows = {"N": 1200, "S": 1100, "E": 600, "W": 500}
    p = design_plan(inter_cfg, demand_cfg, flows, "weekday", 13, 19)
    n, e, s, w = p.greens_s             # one road at a time: busier roads get longer greens
    assert n > e and s > w and n >= s
    assert p.cycle_s == sum(p.greens_s) + 4 * inter_cfg.timing.clearance_s
    assert check_cyclic_program(list(p.greens_s), inter_cfg) == []


def test_low_demand_hits_minimums(inter_cfg, demand_cfg):
    p = design_plan(inter_cfg, demand_cfg, {a: 50 for a in "NESW"}, "weekday", 0, 6)
    for ph, g in zip(inter_cfg.phases, p.greens_s):
        assert g >= inter_cfg.min_green_for(ph)
    assert p.greens_s[0] >= inter_cfg.pedestrian_min_green_s


@pytest.fixture(scope="module")
def plans(inter_cfg, demand_cfg):
    return compute_plans(inter_cfg, demand_cfg)


def test_all_plans_safe_and_cover_day(plans, inter_cfg):
    assert set(plans) == {"weekday", "weekend", "ramadan"}
    for ps in plans.values():
        assert ps[0].start_h == 0 and ps[-1].end_h == 24
        for p in ps:
            assert check_cyclic_program(list(p.greens_s), inter_cfg) == []


def test_weekday_pm_plan_is_longest(plans):
    wd = plans["weekday"]
    assert max(wd, key=lambda p: p.cycle_s).start_h == 13


def test_plan_for(plans):
    wd = plans["weekday"]
    assert plan_for(wd, 7 * 3600).start_h == 6
    assert plan_for(wd, 23.99 * 3600).end_h == 24
    assert plan_for(wd, 0).start_h == 0
