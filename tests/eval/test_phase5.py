"""Phase 5 analysis helpers on small synthetic logs."""
from __future__ import annotations

import gzip
import json

import numpy as np
import pandas as pd
import pytest

from src.eval.phase5 import (add_common_recovery, decision_modes, green_share, incident_rows, paired_diff,
                             recovery_to)


def _steps(n: int = 240, interval: int = 5) -> pd.DataFrame:
    """N green for the first half of every 60 s cycle, E for the second half; queue on N."""
    rows = []
    for k in range(n):
        t = (k + 1) * interval
        phase = "N" if (t % 60) < 30 else "E"
        for a in "NESW":
            q = 10.0 if (a == "N" and 300 <= t < 900) else 2.0
            rows.append({"time_s": t, "approach": a, "phase": phase, "stage": "green", "queue_veh": q,
                         "max_wait_s": 0.0})
    return pd.DataFrame(rows)


def test_green_share():
    s = _steps()
    assert green_share(s, "N", 0, 1200) == pytest.approx(0.5, abs=0.03)
    assert green_share(s, "E", 0, 1200) == pytest.approx(0.5, abs=0.03)
    s.loc[s["phase"] == "N", "stage"] = "yellow"
    assert green_share(s, "N", 0, 1200) == 0.0


def test_green_share_riyadh_split_phases():
    """Split phasing: phases are named after their road; flashing green counts as green."""
    rows = []
    for k in range(240):
        t = (k + 1) * 5
        road = "NESW"[(t // 60) % 4]                    # each road 60 s in turn
        stage = "flash" if t % 60 >= 50 else "green"
        rows += [{"time_s": t, "approach": a, "phase": road, "stage": stage, "queue_veh": 0.0,
                  "max_wait_s": 0.0} for a in "NESW"]
    s = pd.DataFrame(rows)
    for a in "NESW":
        assert green_share(s, a, 0, 1200) == pytest.approx(0.25, abs=0.03)


def test_trip_approach_from_vehicle_id():
    from src.eval.step_logger import approach_of_vehicle
    assert approach_of_vehicle("WR_9") == "W"
    assert approach_of_vehicle("srg_inc03_ST_12") == "S"


def test_recovery_to():
    q = pd.Series([10.0] * 10 + [1.0] * 100, index=np.arange(110) * 5.0)
    r = recovery_to(q, 0.0, 3.0, 5)
    assert 0 < r < 400                          # once the 5-min smoothed queue falls below 3
    assert np.isnan(recovery_to(q, 0.0, 0.5, 5))


def test_incident_rows_and_common_recovery():
    s = _steps()
    trips = pd.DataFrame({"approach": ["N", "N", "E"], "depart": [400.0, 500.0, 400.0],
                          "arrival": [600.0, 700.0, 450.0], "waiting_time": [40.0, 60.0, 5.0]})
    inc = pd.DataFrame([{"incident_id": "inc00", "type": "lane_closure", "approach": "N", "start_s": 300,
                         "end_s": 600, "peak_queue_veh": 10, "recovery_s": 300.0}])
    rows = incident_rows(s, trips, inc, 5)
    r = rows[0]
    assert r["wait_inc_app_s"] == 50.0                     # only trips on the affected approach
    assert r["pre_queue"] == 2.0 and r["queue_inc_app"] > r["pre_queue"]
    assert r["green_share_inc"] == pytest.approx(0.5, abs=0.05)
    df = pd.DataFrame([{"scenario": "normal", "date": "d", "controller": c, **r} for c in ("actuated", "rl_live")])
    out = add_common_recovery(df)
    assert "_q" not in out.columns
    assert out["recovery_common_s"].nunique() == 1          # same queue, same common target


def test_paired_diff():
    per_day = pd.DataFrame({"day": list(range(10)) * 2, "controller": ["a"] * 10 + ["b"] * 10,
                            "m": list(np.arange(10.0)) + list(np.arange(10.0) + 2.0)})
    r = paired_diff(per_day, "a", "b", "m", n_boot=2000)
    assert r["diff"] == pytest.approx(-2.0) and r["ci_lo"] == pytest.approx(-2.0) and r["ci_hi"] == pytest.approx(-2.0)
    assert r["a_better_share"] == 1.0 and r["n_days"] == 10


def test_decision_modes(tmp_path):
    f = tmp_path / "decisions.jsonl.gz"
    with gzip.open(f, "wt", encoding="utf-8") as g:
        for t in range(0, 100, 5):
            mode = "incident" if 50 <= t < 70 else "forecast-driven"
            g.write(json.dumps({"t": float(t), "mode": mode, "safety": {"override": t == 10},
                                "forecast": {"trust": {"overall": 0.2 if mode == "incident" else 1.0}}}) + "\n")
    rows = {r["window"]: r for r in decision_modes(f, {"incident": [(50, 69)]})}
    assert rows["all"]["decisions"] == 20
    assert rows["incident"]["mode_incident"] == 1.0 and rows["incident"]["trust_below_05"] == 1.0
    assert rows["all"]["override_share"] == pytest.approx(0.05)
