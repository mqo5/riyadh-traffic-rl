"""Explanations: right template per case, and every number comes from the log or the cited config (rule 6)."""
from __future__ import annotations

import re

import pytest

from src.common.config import load_experiment
from src.explain.text import Explanation, clock, context_from_cfg, describe_fallback_reason, explain
from tests.explain.factory import make_record


@pytest.fixture(scope="module")
def ctx():
    return context_from_cfg(load_experiment("configs/phase5.yaml"))


def numbers(text: str) -> list[str]:
    text = re.sub(r"in_[NESW]_\d", "", text)                # lane names
    text = re.sub(r"\d{2}:\d{2}:\d{2}", "", text)           # clock in the headline
    return re.findall(r"\d+(?:\.\d+)?", text)


def allowed(values: dict) -> set[str]:
    out = set()
    for v in values.values():
        if isinstance(v, (int, float)):
            out |= {f"{v:.0f}", f"{v:.1f}", f"{v:.2f}", str(v)}
        elif isinstance(v, str):
            out |= set(re.findall(r"\d+(?:\.\d+)?", re.sub(r"in_[NESW]_\d", "", v)))
    return out


def assert_traceable(exp: Explanation) -> None:
    for f in exp.facts:
        extra = set()
        for k in ("p_next", "p_keep"):
            if k in f.values:
                extra.add(f"{f.values[k]:.2f}")
        bad = [n for n in numbers(f.text) if n not in allowed(f.values) | extra]
        assert not bad, f"{f.kind}: numbers {bad} not in logged values {f.values} -- {f.text}"


def test_switch_accepted(ctx):
    e = explain(make_record(), ctx)
    d = e.facts[0]
    assert d.kind == "decision"
    assert "ended N green after 22 s; E is next" in d.text
    assert "P(next) 0.97" in d.text
    assert "forecast-driven" in e.headline
    assert_traceable(e)


def test_keep(ctx):
    rec = make_record(requested=0, requested_phase=0, scores=[0.8, 0.2],
                      safety={"requested": 0, "applied": 0, "switch": False, "override": False, "reason": None})
    e = explain(rec, ctx)
    assert e.facts[0].text.startswith("The agent kept N green (22 s so far)")
    assert_traceable(e)


def test_pedestrian_min_override_cites_config(ctx):
    rec = make_record(time_in_phase=12.0, safety={"requested": 1, "applied": 0, "switch": False, "override": True,
                                                  "reason": "pedestrian_min"})
    e = explain(rec, ctx)
    f = e.facts[0]
    assert f.kind == "safety"
    assert f"pedestrian minimum is {ctx.min_green[0]:.0f} s" in f.text
    assert f.values["limit_s"] == round(ctx.min_green[0])
    assert_traceable(e)


def test_max_red_override_names_longest_red(ctx):
    rec = make_record(requested=0, requested_phase=0, red={"0": 0.0, "1": 170.0, "2": 120.0, "3": 60.0},
                      safety={"requested": 0, "applied": 1, "switch": True, "override": True, "reason": "max_red"})
    e = explain(rec, ctx)
    assert "longest red now: E 170 s" in e.facts[0].text
    assert_traceable(e)


def test_fallback_reason_and_no_agent_decision(ctx):
    rec = make_record(agent_in_control=False, mode="fallback", requested=None, requested_phase=None, safety=None,
                      scores=None, score_kind=None, fallback_reason="missing: in_S_1,in_S_2,in_S_3")
    e = explain(rec, ctx)
    kinds = [f.kind for f in e.facts]
    assert "decision" not in kinds and "safety" not in kinds
    assert "no camera data for in_S_1, in_S_2, in_S_3" in e.facts[0].text
    assert "actuated fallback" in e.headline
    assert_traceable(e)


def test_reactive_names_lowest_trust_and_reason(ctx):
    rec = make_record(mode="reactive")
    rec["forecast"]["trust"]["overall"] = 0.55
    rec["forecast"]["trust"]["approaches"]["S"].update(trust=0.55, reason="zone_saturated")
    e = explain(rec, ctx)
    m = [f for f in e.facts if f.kind == "mode"][0]
    assert "0.55 is below 0.70" in m.text and "Lowest: S 0.55 (camera zone full" in m.text
    assert_traceable(e)


def test_incident_lists_flagged_lanes(ctx):
    rec = make_record(mode="incident")
    rec["state"]["in_S_2.blocked"] = 1.0
    e = explain(rec, ctx)
    m = [f for f in e.facts if f.kind == "mode"][0]
    assert "blocked lane on in_S_2" in m.text


def test_live_only_agent_has_no_trust(ctx):
    rec = make_record(mode="reactive", forecast=None, variant="live")
    e = explain(rec, ctx)
    m = [f for f in e.facts if f.kind == "mode"][0]
    assert "camera data only" in m.text
    assert_traceable(e)


def test_situation_marks_true_values_as_not_agent_input(ctx):
    e = explain(make_record(), ctx)
    s = [f for f in e.facts if f.kind == "situation"][0]
    assert "longest red E 89 s" in s.text
    assert "largest camera queue E 6 veh" in s.text           # (4 + 2) / 13 * 13
    assert "longest true wait E 65 s (simulator value, not an agent input)" in s.text
    assert [r["road"] for r in e.roads] == ["N", "E", "S", "W"]
    assert e.roads[0]["signal"] == "green 22 s" and e.roads[1]["signal"] == "red 89 s"


def test_clearance(ctx):
    rec = make_record(stage="yellow", safety={"requested": 1, "applied": None, "switch": False, "override": False,
                                              "reason": "in_clearance"})
    e = explain(rec, ctx)
    assert "N is ending (amber)" in e.facts[0].text


def test_helpers():
    assert clock(61205) == "17:00:05"
    assert describe_fallback_reason("low_confidence: in_E_2 (min 0.37)") == \
        "camera confidence too low on in_E_2 (lowest 0.37)"
    assert describe_fallback_reason(None) is None
