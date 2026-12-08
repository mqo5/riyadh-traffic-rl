"""Gap-out probe (src/baselines/gap_out.py): the rule, the camera gap, and a short run through the harness."""
from __future__ import annotations

import math
from datetime import date
from types import SimpleNamespace

import pytest

from src.baselines.gap_out import GapRule, ZoneGap

RULE = GapRule(min_green_s=19, max_green_s=50, max_gap_s=1.5)


def test_rule_keeps_until_min_green_even_with_a_gap():
    assert RULE.action(10, gap_s=99) == 0


def test_rule_gaps_out_after_min_green():
    assert RULE.action(20, gap_s=1.4) == 0
    assert RULE.action(20, gap_s=1.5) == 1


def test_rule_ends_at_max_green_without_a_gap():
    assert RULE.action(50, gap_s=0) == 1


def _obs(t, lanes):
    return SimpleNamespace(time_s=t, lanes={i: SimpleNamespace(approach=a, valid=v, vehicle_count=c)
                                            for i, (a, v, c) in enumerate(lanes)})


def test_zone_gap_counts_from_the_last_frame_with_a_vehicle_on_the_green_road():
    g = ZoneGap()
    g.update(_obs(100, [("N", True, 2), ("E", True, 0)]), "N")
    g.update(_obs(105, [("N", True, 0), ("E", True, 3)]), "N")     # E vehicles do not count for N
    assert g.gap(108, green_start=90) == 8
    assert g.gap(108, green_start=104) == 4                         # never before the green started


def test_zone_gap_treats_missing_data_as_a_vehicle():
    g = ZoneGap()
    g.update(_obs(100, [("N", False, None)]), "N")
    assert g.gap(101, green_start=0) == 1
    assert math.isinf(ZoneGap().gap(5, green_start=-math.inf))


@pytest.mark.sumo
@pytest.mark.parametrize("info,k", [("actdet", 1), ("zone", 2), ("camgap", 1)])
def test_probe_runs_through_the_harness_with_the_given_interval(info, k, tmp_path):
    import yaml

    from scripts.probe_decision_interval import probe_cfg
    from src.baselines.gap_out import GapOutController
    from src.common.config import REPO_ROOT, load_experiment
    from src.env.runner import SimulationRunner

    p = yaml.safe_load((REPO_ROOT / "configs/probe_decision_interval.yaml").read_text(encoding="utf-8"))
    p["results_dir"] = str(tmp_path)
    cfg = probe_cfg(load_experiment(p["base"]), p, k, gap_detector=info == "camgap")
    assert cfg.rl.env.decision_interval_s == k and cfg.observation.camera.interval_s == k
    assert cfg.rl.fallback.enter_after * k >= 15
    cfg = cfg.model_copy(update={"run": cfg.run.model_copy(update={"begin_s": 16 * 3600, "end_s": 16 * 3600 + 1800})})
    ctl = GapOutController(cfg, RULE, info, f"t_{info}")
    r = SimulationRunner(cfg, date(2026, 2, 2), ctl).run()
    s = ctl.summary()
    assert s["rl_decisions"] >= 1800 // k - 2                   # one decision every k seconds
    assert s["rl_agent_decisions"] > 0.5 * s["rl_decisions"]    # the rule is in control most of the time
    assert r.summary["avg_wait_s"] > 0
    if info == "camgap":                                       # the camera gap is in the observation
        obs = ctl.harness.camera.observe(16 * 3600 + 1800)
        gaps = [lo.gap_s for lo in obs.lanes.values() if lo.valid]
        assert gaps and all(0 <= g <= 600 for g in gaps)
