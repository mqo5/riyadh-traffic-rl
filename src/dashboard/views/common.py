"""Shared Streamlit pieces: cached data access, selectors, the explanation card."""
from __future__ import annotations

import sys
from datetime import time as dtime

import numpy as np
import pandas as pd
import streamlit as st

from src.dashboard import charts
from src.dashboard.config import DashboardCfg, load_dashboard
from src.dashboard.data import Store, parse_run
from src.explain.records import DecisionTable
from src.explain.sensitivity import Sensitivity, sensitivity
from src.explain.text import Explanation, clock

KIND_LABEL = {"decision": "Decision", "safety": "Safety layer", "control": "Control", "mode": "Mode",
              "situation": "Situation"}


def config_path() -> str:
    args = sys.argv[1:]
    if "--config" in args:
        return args[args.index("--config") + 1]
    return "configs/dashboard.yaml"


@st.cache_resource
def get_cfg() -> DashboardCfg:
    return load_dashboard(config_path())


@st.cache_resource
def get_store() -> Store:
    return Store(get_cfg())


@st.cache_resource(max_entries=12, show_spinner="Reading the decision log ...")
def get_decisions(scenario: str, run: str, day: str) -> DecisionTable:
    return get_store().decisions(scenario, run, day)


@st.cache_data(max_entries=24, show_spinner=False)
def get_steps(scenario: str, run: str, day: str) -> pd.DataFrame:
    return get_store().steps(scenario, run, day)


@st.cache_resource(show_spinner="Loading the model ...")
def get_model(model: str):
    return get_store().load_model(model)


@st.cache_resource(show_spinner="Building the typical-value reference (once) ...")
def get_reference(variant: str, tag: str):
    return get_store().reference(variant, tag)


@st.cache_resource(max_entries=12, show_spinner="Running the sensitivity test ...")
def get_sensitivity(scenario: str, run: str, day: str) -> Sensitivity | None:
    info = parse_run(run)
    if info.model is None:
        return None
    model, meta = get_model(info.model)
    if meta.get("algo") != "ppo":
        return None
    tab = get_decisions(scenario, run, day)
    tag = info.run.split(f"_s{info.seed}_", 1)[1]
    names, ref, _ = get_reference(info.kind, tag)
    if names != tab.names:
        return None
    return sensitivity(model, tab.states, tab.names, get_store().ctx.layout.approaches, ref)


def tsec(t: dtime) -> int:
    return t.hour * 3600 + t.minute * 60 + t.second


def to_dtime(s: float) -> dtime:
    s = int(s) % 86400
    return dtime(s // 3600, s % 3600 // 60, s % 60)


def pick_scenario_day(key: str, rl_only: bool = False) -> tuple[str, str, list[str]]:
    """Sidebar selectors shared by the pages (kept in session_state across pages)."""
    store = get_store()
    cfg = get_cfg()
    scs = list(cfg.scenarios)
    sc = st.sidebar.selectbox("Scenario", scs, key="scenario",
                              help="normal = test days as generated; heavy = recurring peaks x1.15; "
                                   "event = unannounced events (controllers are not told)")
    runs = store.runs(sc)
    if rl_only:
        runs = [r for r in runs if parse_run(r).model]
    if not runs:
        st.warning(f"No runs found for scenario {sc}.")
        st.stop()
    days = store.days(sc, runs[0])
    day = st.sidebar.selectbox("Day", days, key="day")
    return sc, day, runs


def run_label(run: str) -> str:
    i = parse_run(run)
    name = charts.CTRL_NAME.get(i.kind, i.kind)
    return f"{name} (seed {i.seed})" if i.seed else name


def explanation_card(exp: Explanation, sens: Sensitivity | None, i: int, top_k: int, min_change: float,
                     agent_decided: bool, show_table: bool = True) -> None:
    st.markdown(f"#### {exp.headline}")
    for f in exp.facts:
        st.markdown(f"**{KIND_LABEL.get(f.kind, f.kind)}.** {f.text}")
    if show_table:
        roads = pd.DataFrame(exp.roads).set_index("road")
        st.dataframe(roads.style.format(precision=0, na_rep="–").format({"trust": "{:.2f}"}, na_rep="–"),
                     width="stretch")
    if not agent_decided:
        st.caption("No model test: the agent did not make this decision "
                   "(actuated fallback, or the signal is between greens).")
    elif sens is not None and i < len(sens.p_next):
        p_now = float(sens.p_next[i])
        rows = sens.top(i, k=top_k, min_abs=min_change)
        st.markdown("**Model test (sensitivity, not a reason).** The saved policy is re-run on this logged "
                    "state with one input group set to its typical value at a time.")
        if rows:
            st.plotly_chart(charts.sensitivity_bars(rows, p_now, height=80 + 45 * len(rows)),
                            width="stretch", config={"displayModeBar": False})
            g, pw, d = rows[0]
            st.caption(f"Largest change: with **{g}** at its typical value, P(next) would be {pw:.2f} "
                       f"instead of {p_now:.2f} ({d:+.2f}). Groups are tested one at a time; changes do not add up.")
        else:
            st.caption(f"No single input group changes P(next) by {min_change:.2f} or more "
                       f"(P(next) {p_now:.2f}).")


def jump(df: pd.DataFrame, i: int, mask: np.ndarray, forward: bool = True) -> int:
    """Index of the next (or previous) row where mask is True; i if none."""
    idx = np.flatnonzero(mask)
    if forward:
        j = idx[idx > i]
        return int(j[0]) if len(j) else i
    j = idx[idx < i]
    return int(j[-1]) if len(j) else i


__all__ = ["clock"]
