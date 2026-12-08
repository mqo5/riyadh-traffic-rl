"""Trust and fallback over one day: when the forecast was trusted, when the camera failed, and why."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.dashboard import charts
from src.dashboard.data import fallback_episodes, parse_run
from src.dashboard.views.common import get_decisions, get_store, pick_scenario_day, run_label, to_dtime
from src.explain.text import TRUST_REASON, describe_fallback_reason


def render() -> None:
    store = get_store()
    ctx = store.ctx
    A = ctx.layout.approaches
    sc, day, runs = pick_scenario_day("trust")
    rl = [r for r in runs if parse_run(r).model and store.has_decisions(sc, r, day)]
    rl_fc = [r for r in rl if parse_run(r).kind in ("hybrid", "forecast")] or rl
    pref = [k for k, r in enumerate(rl_fc) if r.startswith("rl_hybrid_s1")]
    run = st.sidebar.selectbox("Agent", rl_fc, format_func=run_label, key="trust_run", index=pref[0] if pref else 0)
    df = get_decisions(sc, run, day).df
    st.markdown(f"### Trust and fallback · {run_label(run)} · {sc} · {day}")

    c = st.columns(4)
    n = len(df)
    share = df["mode"].value_counts(normalize=True)
    for col, m in zip(c, charts.MODE_COLOR):
        col.metric(f"Mode {m}", f"{100 * share.get(m, 0):.1f}%")

    if df["trust_overall"].notna().any():
        st.markdown("**Forecast trust per road** (dashed: forecast-driven threshold "
                    f"{ctx.layout.forecast_trust_min:.2f}; hover shows the logged reason)")
        st.plotly_chart(charts.trust_panels(df, A, day, ctx.layout.forecast_trust_min), width="stretch")
        reasons = pd.DataFrame({a: df[f"trust_reason_{a}"].value_counts(normalize=True) * 100 for a in A}).fillna(0)
        reasons.index = [TRUST_REASON.get(i, i) for i in reasons.index]
        st.markdown("**Why trust was what it was** (% of decisions per road, logged reason)")
        st.dataframe(reasons.style.format("{:.1f}"), width="stretch")
    else:
        st.info("This agent has no forecast input, so there is no trust to show.")

    st.markdown("**Mode of the agent** (most frequent per minute)")
    st.plotly_chart(charts.mode_strip(df, day), width="stretch", config={"displayModeBar": False})

    ep = fallback_episodes(df)
    st.markdown(f"**Fallback to actuated control** ({len(ep)} periods, "
                f"{(~df.agent_in_control).sum():,} of {n:,} decisions)")
    if not ep.empty:
        why = [describe_fallback_reason(r) or ("start of run (agent starts under actuated control)" if s
                                               else "no camera reason logged")
               for r, s in zip(ep.reason, ep.at_start)]
        ep = ep.assign(start=ep.start_s.map(to_dtime), end=ep.end_s.map(to_dtime), why=why)
        st.dataframe(ep[["start", "end", "decisions", "why"]].rename(columns={"why": "logged reason"}),
                     width="stretch", hide_index=True)
        st.caption("Reason: the camera problem logged on the decisions just before actuated control took over.")

    ov = df.loc[df.override, "override_reason"].value_counts()
    st.markdown(f"**Safety layer overrides** ({int(df.override.sum()):,} of "
                f"{int(df.agent_in_control.sum()):,} agent decisions)")
    if not ov.empty:
        st.dataframe(ov.rename("decisions").to_frame(), width="stretch")
