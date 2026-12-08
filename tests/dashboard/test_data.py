"""Dashboard data layer on a synthetic results folder, plus a smoke test of every page on real results."""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import pandas as pd
import pytest

from src.dashboard.config import DashboardCfg, hhmm, load_dashboard
from src.dashboard.data import Store, fallback_episodes, mode_spans, parse_run, run_sort_key, steps_wide
from tests.explain.factory import make_record


def test_parse_run_and_order():
    i = parse_run("rl_hybrid_s2_rd600_best")
    assert (i.kind, i.seed, i.model) == ("hybrid", 2, "hybrid_s2_rd600_best")
    assert parse_run("actuated").model is None
    runs = ["rl_hybrid_s1_x", "actuated", "rl_live_s1_x", "fixed", "rl_forecast_s1_x"]
    assert sorted(runs, key=run_sort_key) == ["fixed", "actuated", "rl_live_s1_x", "rl_forecast_s1_x",
                                              "rl_hybrid_s1_x"]
    assert hhmm("17:30") == 63000


def test_config_file_loads():
    cfg = load_dashboard("configs/dashboard.yaml")
    assert cfg.live.scenario in cfg.scenarios and cfg.explain.reference_scenario in cfg.scenarios


def _cfg(tmp_path: Path) -> DashboardCfg:
    base = load_dashboard("configs/dashboard.yaml")
    return base.model_copy(update={"cache_dir": tmp_path / "cache"})


def test_store_reads_and_caches_a_run(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    store = Store(cfg)
    res = tmp_path / "res"
    monkeypatch.setattr(store, "results_dir", lambda sc: res)
    d = res / "rl_hybrid_s1_t" / "2026-02-10"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps({"avg_wait_s": 30.0}))
    with gzip.open(d / "decisions.jsonl.gz", "wt", encoding="utf-8") as f:
        for k in range(3):
            f.write(json.dumps(make_record(t=61200.0 + 5 * k)) + "\n")
    (res / "raw").mkdir()
    assert store.runs("event") == ["rl_hybrid_s1_t"]
    assert store.days("event", "rl_hybrid_s1_t") == ["2026-02-10"]
    tab = store.decisions("event", "rl_hybrid_s1_t", "2026-02-10")
    assert len(tab.df) == 3
    assert store.cache_base("event", "rl_hybrid_s1_t", "2026-02-10").with_suffix(".parquet").exists()
    tab2 = store.decisions("event", "rl_hybrid_s1_t", "2026-02-10")     # from the cache
    assert list(tab2.df.t) == list(tab.df.t)
    assert store.event_windows("event", "2026-02-10") == [(17.5 * 3600, 19.5 * 3600), (22.0 * 3600, 23.5 * 3600)]


def test_fallback_episodes_take_reason_from_before():
    df = pd.DataFrame({
        "t": [5, 10, 15, 20, 25, 30, 35, 40],
        "agent_in_control": [False, True, True, True, True, False, False, True],
        "fallback_reason": [None, None, "missing: in_S_1", "missing: in_S_1", "missing: in_S_1", None, None, None],
        "mode": ["fallback", "reactive", "reactive", "incident", "incident", "fallback", "fallback", "reactive"],
    })
    ep = fallback_episodes(df)
    assert list(ep.decisions) == [1, 2]
    assert bool(ep.at_start.iloc[0]) and pd.isna(ep.reason.iloc[0])
    assert ep.reason.iloc[1] == "missing: in_S_1" and ep.start_s.iloc[1] == 30
    spans = mode_spans(df)
    assert [s["mode"] for s in spans] == ["fallback", "reactive", "incident", "fallback", "reactive"]


def test_steps_wide():
    s = pd.DataFrame({"time_s": [5, 10, 65, 5, 10, 65], "approach": list("NNNEEE"),
                      "queue_veh": [1, 3, 5, 0, 0, 2]})
    w = steps_wide(s, "queue_veh", 60)
    assert w.loc[0, "N"] == 2 and w.loc[60, "E"] == 2


REAL = Path("results/phase5/normal/rl_hybrid_s1_rd600_best")


@pytest.mark.skipif(not REAL.exists(), reason="Phase 5 results not present")
@pytest.mark.parametrize("page", ["replay", "compare", "trust", "live", "overview"])
def test_pages_render_without_errors(page):
    from streamlit.testing.v1 import AppTest
    repo = Path(__file__).resolve().parents[2]
    code = (f"import sys; sys.path.insert(0, r'{repo}'); import src; "
            f"from src.dashboard.views import {page}; {page}.render()")
    at = AppTest.from_string(code, default_timeout=600)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
