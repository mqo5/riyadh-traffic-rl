"""Phase 5 scenario configs: same experiment everywhere except the scenario itself (hard rule 5)."""
from __future__ import annotations

from datetime import date

import pytest

from src.baselines.webster import compute_plans
from src.common.config import generation_demand, load_experiment
from src.demand.calendar import day_info, select_dates

CONFIGS = ["configs/phase5.yaml", "configs/phase5_heavy.yaml", "configs/phase5_event.yaml"]


@pytest.fixture(scope="module")
def cfgs():
    return {p: load_experiment(p) for p in CONFIGS}


def test_same_experiment_across_scenarios(cfgs):
    ref = cfgs[CONFIGS[0]]
    for c in cfgs.values():
        assert c.seed == ref.seed
        assert c.run == ref.run
        assert c.run.days == "test"
        assert c.rl == ref.rl and c.forecast == ref.forecast and c.observation == ref.observation
        assert c.models_dir() == ref.models_dir()
        assert c.paths.baselines_dir == c.paths.results_dir    # baselines re-run on the scenario's days


def test_heavy_matches_training_boost(cfgs):
    c = cfgs["configs/phase5_heavy.yaml"]
    assert c.scenario.peak_boost == c.rl.heavy.peak_boost
    assert c.demand.peak_boost == c.rl.heavy.peak_boost      # known demand model -> Webster re-timed
    assert c.paths.days_dir == c.rl.heavy.days_dir


def test_events_are_unannounced(cfgs):
    c = cfgs["configs/phase5_event.yaml"]
    normal = cfgs["configs/phase5.yaml"]
    test_days = set(select_dates(c.demand, "test"))
    ev = {e.date for e in c.scenario.events}
    assert ev <= test_days and len(ev) == len(test_days) - 1             # 2026-02-07 keeps its real event
    assert c.demand == normal.demand                                     # controllers/planners don't know
    assert compute_plans(c.intersection, c.demand) == compute_plans(normal.intersection, normal.demand)
    gen = generation_demand(c)
    assert all(day_info(d, gen).event is not None for d in test_days)    # ... but the routes contain them
    assert day_info(date(2026, 2, 8), c.demand).event is None


def test_generation_demand_replaces_same_date(cfgs):
    c = cfgs["configs/phase5_event.yaml"]
    real = next(e for e in c.demand.calendar.event_days if e.date == date(2026, 2, 7))
    moved = c.scenario.events[0].model_copy(update={"date": date(2026, 2, 7)})
    c2 = c.model_copy(update={"scenario": c.scenario.model_copy(update={"events": [moved]})})
    got = [e for e in generation_demand(c2).calendar.event_days if e.date == date(2026, 2, 7)]
    assert got == [moved] and got[0] != real
    assert generation_demand(cfgs["configs/phase5.yaml"]) is cfgs["configs/phase5.yaml"].demand
