import pytest

from src.env.safety_config import (
    check_actuated,
    check_clearance,
    check_conflicts,
    check_cyclic_program,
    check_greens,
    check_max_red,
    worst_case_red,
)
from tests.conftest import with_updates


def test_pedestrian_minimum(inter_cfg):
    # walk 7 s + one carriageway to the median refuge: (3 lanes + right-turn lane) * 3.5 m / 1.2 m/s
    assert inter_cfg.pedestrian_min_green_s == pytest.approx(7 + 14 / 1.2)
    for ph in inter_cfg.phases:      # one road at a time: every phase carries pedestrians
        assert inter_cfg.min_green_for(ph) == pytest.approx(inter_cfg.pedestrian_min_green_s)


def test_short_green_rejected(inter_cfg):
    errs = check_greens([15, 25, 25, 25], inter_cfg)  # N below the pedestrian minimum
    assert len(errs) == 1 and errs[0].startswith("N:")
    assert check_greens([19, 19, 19, 19], inter_cfg) == []


def test_worst_case_red(inter_cfg):
    # all greens 30: cycle = 4*30 + 4*8 = 152; red = 152 - 30 - flash 3 - amber 3
    assert worst_case_red([30, 30, 30, 30], inter_cfg) == [116] * 4


def test_max_red_rejected(inter_cfg):
    assert check_max_red([30, 30, 30, 30], inter_cfg) == []
    assert check_max_red([60, 60, 60, 60], inter_cfg)  # 272 cycle -> reds > 180


def test_cyclic_and_actuated_defaults_safe(inter_cfg):
    assert check_cyclic_program([40, 25, 45, 27], inter_cfg) == []
    assert check_actuated(inter_cfg) == []


def test_actuated_rejected_when_max_red_too_small(inter_cfg):
    tight = with_updates(inter_cfg, timing={"max_red_s": 100})
    assert check_actuated(tight)


def test_clearance():
    class Cfg:  # minimal stand-in exposing timing
        class timing:
            flash_green_s, yellow_s, all_red_s = 3, 3, 2
    good = [("gGGr", 30), ("ggGr", 1), ("gGGr", 1), ("ggGr", 1), ("gyyr", 3), ("grrr", 2)]
    assert check_clearance(good, Cfg) == []
    bad = [("gGGr", 30), ("ggGr", 2), ("gGGr", 1), ("ggGr", 1), ("gyyr", 2), ("gGrr", 2)]
    errs = check_clearance(bad, Cfg)
    assert len(errs) == 3            # flash step too long, short amber, all-red with a protected green


def test_conflicts():
    foes = [{1}, {0}, set()]
    assert check_conflicts(["GrG"], foes, ["ok"]) == []
    assert check_conflicts(["GGr"], foes, ["bad"])
