"""Phase 5 results at a glance (tables and plots written by analyze_phase5 / plot_phase5)."""
from __future__ import annotations

import streamlit as st

from src.dashboard.views.common import get_cfg, get_store


def render() -> None:
    cfg, store = get_cfg(), get_store()
    st.markdown("### Phase 5 results (held-out test days)")
    st.caption("Built from results/phase5 (report_tables.md, CSV tables and plots). Nothing is recomputed here.")
    rep = cfg.abs(cfg.phase5_dir) / "report_tables.md"
    plots = store.plots()
    t1, t2 = st.tabs(["Plots", "Tables"])
    with t1:
        for p in plots:
            st.markdown(f"**{p.stem.replace('_', ' ')}**")
            st.image(str(p), width="stretch")
        if not plots:
            st.info("No plots yet: run scripts/plot_phase5.py.")
    with t2:
        if rep.exists():
            st.markdown(rep.read_text(encoding="utf-8"))
        for name in ("days", "paired", "onsets", "events", "incidents", "modes"):
            d = store.phase5_table(name)
            if d is not None:
                with st.expander(f"{name}.csv ({len(d):,} rows)"):
                    st.dataframe(d, width="stretch")
