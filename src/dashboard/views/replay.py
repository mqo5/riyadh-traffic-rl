"""Day replay: pick a run and a moment; see the traffic, the agent's decision and its explanation."""
from __future__ import annotations

import json
from datetime import time as dtime
from datetime import timedelta

import numpy as np
import streamlit as st

from src.dashboard import charts
from src.dashboard.data import incident_spans, parse_run, steps_wide
from src.dashboard.views.common import (explanation_card, get_cfg, get_decisions, get_sensitivity, get_steps,
                                        get_store, jump, pick_scenario_day, run_label, to_dtime, tsec)
from src.explain.text import explain

METRICS = [("avg_wait_s", "Avg wait (s)", "{:.1f}"), ("p95_wait_s", "p95 wait (s)", "{:.0f}"),
           ("max_wait_any_s", "Worst wait (s)", "{:.0f}"), ("avg_queue_veh", "Avg queue (veh)", "{:.1f}"),
           ("throughput_veh", "Throughput (veh)", "{:,.0f}")]


def _default(options: list[str], prefer: list[str]) -> int:
    for p in prefer:
        if p in options:
            return options.index(p)
    return 0


def render() -> None:
    store, cfg = get_store(), get_cfg()
    ctx = store.ctx
    A = ctx.layout.approaches
    sc, day, runs = pick_scenario_day("replay")
    rl_runs = [r for r in runs if parse_run(r).model and store.has_decisions(sc, r, day)]
    if not rl_runs:
        st.warning("No agent runs with a decision log for this day.")
        return
    run = st.sidebar.selectbox("Agent", rl_runs, format_func=run_label, key="replay_run",
                               index=_default(rl_runs, [r for r in rl_runs if r.startswith("rl_hybrid_s1")]))
    others = [r for r in runs if r != run]
    base = st.sidebar.selectbox("Compare with", others, format_func=run_label, key="replay_base",
                                index=_default(others, ["actuated"]))
    win = st.sidebar.slider("Time window", value=(dtime(0, 0), dtime(23, 59)), step=timedelta(minutes=15),
                            key="replay_window")
    w0, w1 = tsec(win[0]), tsec(win[1]) + 59

    tab = get_decisions(sc, run, day)
    df = tab.df
    sens = get_sensitivity(sc, run, day)

    st.markdown(f"### {run_label(run)} · {sc} · {day}")
    s_rl, s_b = store.summary(sc, run, day), store.summary(sc, base, day)
    cols = st.columns(len(METRICS) + 1)
    for c, (k, label, fmt) in zip(cols, METRICS):
        v, b = s_rl.get(k), s_b.get(k)
        c.metric(label, fmt.format(v), delta=None if b is None else f"{v - b:+.1f} vs {run_label(base)}",
                 delta_color="normal" if k == "throughput_veh" else "inverse")
    n = len(df)
    cols[-1].metric("Fallback decisions", f"{(~df.agent_in_control).sum():,}",
                    help=f"of {n:,} decisions; safety overrides: {int(df.override.sum()):,}")

    # ------------------------------------------------------------- time selection
    in_win = df.index[(df.t >= w0) & (df.t <= w1)]
    if len(in_win) == 0:
        st.info("No decisions in this window.")
        return
    lo, hi = int(in_win[0]), int(in_win[-1])
    key = "replay_t"
    cur = st.session_state.get(key)
    if cur is None or not (to_dtime(df.t[lo]) <= cur <= to_dtime(df.t[hi])):
        st.session_state[key] = to_dtime(df.t[lo])
    i = tab.record_index(tsec(st.session_state[key]))

    def go(j: int) -> None:
        st.session_state[key] = to_dtime(df.t[min(max(j, lo), hi)])

    masks = {
        "switch": df.switch.to_numpy() & df.agent_in_control.to_numpy(),
        "override": df.override.to_numpy(),
        "fallback": np.r_[False, (~df.agent_in_control.to_numpy()[1:]) & df.agent_in_control.to_numpy()[:-1]],
        "mode": np.r_[False, df["mode"].to_numpy()[1:] != df["mode"].to_numpy()[:-1]],
    }
    b = st.columns(8)
    b[0].button("◀ 5 s", on_click=go, args=(i - 1,), width="stretch")
    b[1].button("5 s ▶", on_click=go, args=(i + 1,), width="stretch")
    b[2].button("◀ switch", on_click=go, args=(jump(df, i, masks["switch"], False),), width="stretch")
    b[3].button("switch ▶", on_click=go, args=(jump(df, i, masks["switch"]),), width="stretch")
    b[4].button("override ▶", on_click=go, args=(jump(df, i, masks["override"]),), width="stretch",
                help="next decision the safety layer changed")
    b[5].button("fallback ▶", on_click=go, args=(jump(df, i, masks["fallback"]),), width="stretch",
                help="next hand-over to actuated control")
    b[6].button("mode change ▶", on_click=go, args=(jump(df, i, masks["mode"]),), width="stretch")
    if sens is not None:
        d = np.abs(np.stack(list(sens.deltas().values()))).max(axis=0)
        big = (d >= 0.5) & df.agent_in_control.to_numpy() & (df.stage == "green").to_numpy()
        b[7].button("big change ▶", on_click=go, args=(jump(df, i, big),), width="stretch",
                    help="next decision where one input group moves P(next) by 0.5 or more (model test)")
    st.slider("Decision time", min_value=to_dtime(df.t[lo]), max_value=to_dtime(df.t[hi]),
              step=timedelta(seconds=ctx.decision_interval_s), key=key)
    i = tab.record_index(tsec(st.session_state[key]))
    t = float(df.t[i])

    left, right = st.columns([3, 2], gap="large")
    with right:
        rec = tab.record(i)
        explanation_card(explain(rec, ctx), sens, i, cfg.explain.top_groups, cfg.explain.min_change,
                         bool(rec.get("agent_in_control")) and rec.get("stage") == "green")
        with st.expander("Logged record (raw)"):
            st.code(json.dumps(rec, indent=1)[:20000], language="json")
    with left:
        metric = st.radio("Show", ["Queue (veh)", "Longest wait (s)"], horizontal=True, key="replay_metric",
                          label_visibility="collapsed")
        col = "queue_veh" if metric.startswith("Queue") else "max_wait_s"
        bin_s = 60 if w1 - w0 <= 2 * 3600 else 300     # a signal cycle is ~2 min: longer windows need 5-min means
        series = {}
        for r in (base, run):
            series[run_label(r)] = (parse_run(r).kind, steps_wide(get_steps(sc, r, day), col, bin_s))
        inc = incident_spans(store.incidents(sc, run, day))
        st.plotly_chart(charts.road_panels(series, A, day, metric, inc, store.event_windows(sc, day), t, (w0, w1)),
                        width="stretch")
        st.caption(f"Simulator values per road ({bin_s // 60}-minute means; narrow the window to 2 h or less for "
                   "1-minute means). Red tint: incidents; violet tint: unannounced event (controllers were not "
                   "told). Dotted line: selected decision.")
        st.markdown("**Mode of the agent** (most frequent per minute)")
        st.plotly_chart(charts.mode_strip(df, day, t, (w0, w1)), width="stretch",
                        config={"displayModeBar": False})
