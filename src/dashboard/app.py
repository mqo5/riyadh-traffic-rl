"""Traffic RL dashboard (Phase 5b): explainable signal decisions, replayed or live.

Run:  streamlit run src/dashboard/app.py            (config: configs/dashboard.yaml)
      streamlit run src/dashboard/app.py -- --config <other.yaml>
Every explanation is built only from logged numbers (hard rule 6); the sensitivity test is a
model test on the logged state and is labelled as such.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import src  # noqa: E402,F401
import streamlit as st  # noqa: E402

from src.dashboard.views import compare, live, overview, replay, trust  # noqa: E402

st.set_page_config(page_title="Traffic RL – explainable signal control", layout="wide")

pages = [
    st.Page(replay.render, title="Day replay", url_path="replay", default=True),
    st.Page(compare.render, title="Compare controllers", url_path="compare"),
    st.Page(trust.render, title="Trust & fallback", url_path="trust"),
    st.Page(live.render, title="Live", url_path="live"),
    st.Page(overview.render, title="Phase 5 results", url_path="results"),
]
st.navigation(pages).run()
