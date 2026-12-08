"""Compare controllers on the same day (same demand, incidents and camera conditions)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.dashboard import charts
from src.dashboard.data import incident_spans, parse_run, steps_wide
from src.dashboard.views.common import get_steps, get_store, pick_scenario_day, run_label

COLS = {"avg_wait_s": "Avg wait (s)", "p95_wait_s": "p95 wait (s)", "max_wait_any_s": "Worst wait (s)",
        "avg_queue_veh": "Avg queue (veh)", "max_queue_veh": "Max queue (veh)", "throughput_veh": "Throughput",
        "teleports": "Teleports", "mean_recovery_s": "Mean incident recovery (s)",
        "onset_avg_wait_s": "Peak-onset wait (s)", "rl_fallback_decisions": "Fallback decisions",
        "rl_overrides": "Safety overrides"}


def render() -> None:
    store = get_store()
    A = store.ctx.layout.approaches
    sc, day, runs = pick_scenario_day("compare")
    default = [r for r in runs if r in ("actuated", "fixed") or r.endswith("_s1_rd600_best")]
    chosen = st.sidebar.multiselect("Controllers", runs, default=default or runs[:3], format_func=run_label,
                                    key="compare_runs")
    if not chosen:
        st.info("Pick at least one controller.")
        return
    st.markdown(f"### Same day, different controllers · {sc} · {day}")
    rows = []
    for r in chosen:
        s = store.summary(sc, r, day)
        rows.append({"controller": run_label(r), **{v: s.get(k) for k, v in COLS.items()}})
    tab = pd.DataFrame(rows).set_index("controller")
    st.dataframe(tab.style.format(precision=1, na_rep="–", thousands=","), width="stretch")
    st.caption("From each run's summary.json (simulator values over the whole day).")

    metric = st.radio("Per road", ["Queue (veh)", "Longest wait (s)"], horizontal=True, key="compare_metric")
    col = "queue_veh" if metric.startswith("Queue") else "max_wait_s"
    series = {run_label(r): (parse_run(r).kind, steps_wide(get_steps(sc, r, day), col, 300)) for r in chosen}
    inc = incident_spans(store.incidents(sc, chosen[0], day))
    st.plotly_chart(charts.road_panels(series, A, day, metric, inc, store.event_windows(sc, day), height=640),
                    width="stretch")
    st.caption("5-minute means. Red tint: incidents (same schedule for every controller); violet tint: "
               "unannounced event.")

    inc_rows = []
    for r in chosen:
        d = store.incidents(sc, r, day)
        if not d.empty:
            inc_rows.append(d.assign(controller=run_label(r)))
    if inc_rows:
        st.markdown("**Incidents** (peak queue and recovery per controller)")
        d = pd.concat(inc_rows)
        piv = d.pivot_table(index=["incident_id", "type", "approach"], columns="controller",
                            values=["peak_queue_veh", "recovery_s"])
        st.dataframe(piv.style.format(precision=0, na_rep="–"), width="stretch")
