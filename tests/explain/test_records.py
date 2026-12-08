"""Decision log -> flat table, cache round trip, live (partial-line) reading."""
from __future__ import annotations

import json
import math

from src.env.decision_log import DecisionLogger, read_decisions
from src.explain.records import (LogLayout, build_table, flatten, iter_records, load_cache, save_cache)
from tests.explain.factory import make_record

LAY = LogLayout(["N", "E", "S", "W"], ["N", "E", "S", "W"], 13.0, 0.7)


def test_flatten_uses_logged_values():
    r = flatten(make_record(), LAY)
    assert r["phase"] == "N" and r["applied_phase"] == "E" and r["request"] == "next"
    assert r["p_next"] == 0.97
    assert r["red_E"] == 89.0 and r["max_wait_E"] == 65.0
    assert math.isclose(r["cam_queue_E"], 6.0)
    assert r["cam_lanes_N"] == 3
    assert r["trust_S"] == 1.0 and r["trust_reason_S"] == "normal"
    assert r["fc15_vph_W"] == 340.0


def test_flatten_missing_lanes_and_fallback():
    rec = make_record(agent_in_control=False, scores=None, score_kind=None, mode="fallback", safety=None)
    for k in (1, 2, 3):
        rec["state"][f"in_S_{k}.valid"] = 0.0
    r = flatten(rec, LAY)
    assert math.isnan(r["p_next"]) and math.isnan(r["cam_queue_S"]) and r["cam_lanes_S"] == 0
    assert r["applied_phase"] is None and r["override"] is False


def test_table_record_roundtrip_and_cache(tmp_path):
    recs = [make_record(t=61200.0 + 5 * k) for k in range(4)]
    tab = build_table(recs, LAY)
    assert tab.states.shape == (4, len(recs[0]["state"]))
    back = tab.record(2)
    assert back["t"] == 61210.0 and back["safety"] == recs[2]["safety"]
    assert back["state"]["in_E_1.queue"] == float(tab.states[2, tab.names.index("in_E_1.queue")])
    assert tab.record_index(61211.0) == 2 and tab.record_index(0) == 0
    save_cache(tab, tmp_path / "x" / "day")
    got = load_cache(tmp_path / "x" / "day")
    assert got is not None and got.names == tab.names and (got.states == tab.states).all()
    assert list(got.df["t"]) == list(tab.df["t"])


def test_live_log_is_readable_while_written(tmp_path):
    p = tmp_path / "decisions.jsonl"
    log = DecisionLogger(p)
    log.write(make_record(t=5.0))
    log.write(make_record(t=10.0))
    recs, off = iter_records(p)                 # file still open: flushed lines are visible
    assert [r["t"] for r in recs] == [5.0, 10.0]
    assert [r["t"] for r in read_decisions(p)] == [5.0, 10.0]
    log.write(make_record(t=15.0))
    recs, off = iter_records(p, off)            # only the new record
    assert [r["t"] for r in recs] == [15.0]
    log.close()
    with open(p, "a", encoding="utf-8") as f:   # a half-written line is left for the next read
        f.write(json.dumps({"t": 20.0})[:5])
    recs2, off2 = iter_records(p, off)
    assert recs2 == [] and off2 == off


def test_gzip_log_unchanged(tmp_path):
    p = tmp_path / "decisions.jsonl.gz"
    log = DecisionLogger(p)
    log.write(make_record(t=5.0))
    log.close()
    assert [r["t"] for r in read_decisions(p)] == [5.0]
    assert iter_records(p)[0][0]["t"] == 5.0
