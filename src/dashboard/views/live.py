"""Live mode: start a paced simulation (scripts/live_run.py) and watch every decision as it is made."""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from src.common.config import REPO_ROOT
from src.dashboard import charts
from src.dashboard.data import parse_run
from src.dashboard.views.common import (config_path, explanation_card, get_cfg, get_model, get_reference,
                                        get_store, to_dtime)
from src.env.live import STOP, read_status
from src.explain.records import flatten, iter_records
from src.explain.sensitivity import Sensitivity, p_next_batch, input_groups
from src.explain.text import clock, explain

SPEEDS = [1.0, 2.0, 5.0, 10.0, 30.0, 60.0]


def live_root() -> Path:
    cfg = get_cfg()
    return cfg.abs(cfg.live.out_dir)


def live_folders() -> list[Path]:
    root = live_root()
    if not root.exists():
        return []
    return sorted((p for p in root.iterdir() if (p / "meta.json").exists()), key=lambda p: p.name, reverse=True)


def models() -> list[str]:
    d = get_store().models_dir()
    out = []
    for p in sorted(d.iterdir()):
        m = p / "meta.json"
        if p.name.endswith("_best") and m.exists() and "rd600" in p.name:
            if json.loads(m.read_text(encoding="utf-8")).get("algo") == "ppo":
                out.append(p.name)
    return out


def start_form() -> None:
    cfg, store = get_cfg(), get_store()
    lv = cfg.live
    with st.expander("Start a live run", expanded=not live_folders()):
        c = st.columns(3)
        sc = c[0].selectbox("Scenario", list(cfg.scenarios), index=list(cfg.scenarios).index(lv.scenario))
        ms = models()
        model = c[1].selectbox("Agent", ms, index=ms.index(lv.model) if lv.model in ms else 0,
                               format_func=lambda m: f"{parse_run('rl_' + m).kind} seed {parse_run('rl_' + m).seed}")
        days = store.days(sc, "actuated") if "actuated" in store.runs(sc) else [lv.day]
        day = c[2].selectbox("Day", days, index=days.index(lv.day) if lv.day in days else 0)
        c = st.columns(4)
        begin = c[0].text_input("Begin (HH:MM)", lv.begin)
        end = c[1].text_input("End (HH:MM)", lv.end)
        speed = c[2].select_slider("Speed (sim s per real s)", SPEEDS, value=lv.speed if lv.speed in SPEEDS else 10.0)
        gui = c[3].checkbox("Also open sumo-gui", value=lv.gui)
        st.caption("Same day, incidents, camera seed, safety layer and fallback as Phase 5. "
                   "Output goes to a new folder under results/live/ (never over Phase 5 results).")
        if st.button("Start", type="primary"):
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            folder = live_root() / f"{stamp}_{model}_{day}"
            folder.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, str(REPO_ROOT / "scripts" / "live_run.py"), "--config", config_path(),
                   "--scenario", sc, "--model", model, "--day", day, "--begin", begin, "--end", end,
                   "--speed", str(speed), "--out", str(folder)] + (["--gui"] if gui else [])
            log = open(folder / "stdout.log", "w", encoding="utf-8")
            subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT)
            st.session_state["live_folder"] = folder.name
            st.rerun()


def read_new(folder: Path) -> dict:
    """Incrementally read the live decision log (state kept in session_state)."""
    cache = st.session_state.setdefault("live_cache", {})
    c = cache.setdefault(folder.name, {"offset": 0, "rows": [], "last": None})
    path = folder / "decisions.jsonl"
    if path.exists():
        recs, c["offset"] = iter_records(path, c["offset"])
        lay = get_store().ctx.layout
        c["rows"].extend(flatten(r, lay) for r in recs)
        if recs:
            c["last"] = recs[-1]
    return c


def live_sensitivity(meta: dict, rec: dict) -> Sensitivity | None:
    """Model test for the latest decision only (same method as the replay page)."""
    if not rec.get("agent_in_control"):
        return None
    info = parse_run("rl_" + meta["model"])
    model, mmeta = get_model(meta["model"])
    if mmeta.get("algo") != "ppo":
        return None
    tag = info.run.split(f"_s{info.seed}_", 1)[1]
    names, ref, _ = get_reference(info.kind, tag)
    if list(rec["state"].keys()) != names:
        return None
    x = np.asarray([[rec["state"][k] for k in names]], dtype=np.float32)
    base = p_next_batch(model, x)
    out = {}
    for g, idx in input_groups(names, get_store().ctx.layout.approaches).items():
        y = x.copy()
        y[:, idx] = ref[idx]
        out[g] = p_next_batch(model, y)
    return Sensitivity(base, out)


def view(folder: Path) -> None:
    cfg, store = get_cfg(), get_store()
    ctx = store.ctx
    A = ctx.layout.approaches
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    status = read_status(folder) or {"state": "starting"}
    c = read_new(folder)
    day = meta["day"]
    state = status.get("state")

    top = st.columns([3, 1, 1])
    span = max(meta["end_s"] - meta["begin_s"], 1)
    t_now = c["last"]["t"] if c["last"] else meta["begin_s"]
    top[0].progress(min(max((t_now - meta["begin_s"]) / span, 0.0), 1.0),
                    text=f"{state} · sim clock {clock(t_now)} · {meta['speed']:g}x real time · "
                         f"{len(c['rows']):,} decisions")
    if state in ("starting", "running"):
        if top[1].button("Stop", width="stretch"):
            (folder / STOP).write_text("stop", encoding="utf-8")
    if state == "error":
        st.error(f"The live run failed: {status.get('error')}. See {folder / 'stdout.log'}.")
    if c["last"] is None:
        st.info("Waiting for the first decision (SUMO is starting; the agent decides every "
                f"{ctx.decision_interval_s} s) ...")
        return

    df = pd.DataFrame(c["rows"])
    left, right = st.columns([3, 2], gap="large")
    with right:
        rec = c["last"]
        sens = live_sensitivity(meta, rec)
        explanation_card(explain(rec, ctx), sens, 0, cfg.explain.top_groups, cfg.explain.min_change,
                         bool(rec.get("agent_in_control")) and rec.get("stage") == "green")
    with left:
        recent = df[df.t >= df.t.iloc[-1] - 30 * 60]
        w = recent.set_index("t")[[f"cam_queue_{a}" for a in A]]
        w.columns = A
        kind = meta["variant"]
        st.plotly_chart(charts.road_panels({f"{charts.CTRL_NAME.get(kind, kind)}: camera queue": (kind, w)}, A, day,
                                           "camera queue (veh)", [],
                                           store.event_windows(meta["scenario"], day), float(rec["t"]),
                                           height=440),
                        width="stretch")
        st.caption("What the agent's camera reported, last 30 minutes (vehicles in the camera zone; "
                   "missing lanes are left out). Violet tint: unannounced event.")
        cols = {"p_next": ("P(next)", charts.CTRL_COLOR.get(kind, charts.TEXT))}
        if recent["trust_overall"].notna().any():
            cols["trust_overall"] = ("overall trust", charts.TEXT2)
        st.plotly_chart(charts.line(recent, "t", cols, day, "", float(rec["t"]), height=200, y_range=[0, 1.05]),
                        width="stretch")
        st.plotly_chart(charts.mode_strip(recent, day, float(rec["t"])), width="stretch",
                        config={"displayModeBar": False})
        n_over = int(df.override.sum())
        n_fb = int((~df.agent_in_control).sum())
        st.caption(f"So far: {n_over} safety overrides, {n_fb} fallback decisions, "
                   f"{int((df.switch & df.agent_in_control).sum())} switches by the agent. "
                   f"Run started {to_dtime(meta['begin_s'])}, ends {to_dtime(meta['end_s'])}.")


def render() -> None:
    cfg = get_cfg()
    st.markdown("### Live: watch the agent decide")
    start_form()
    folders = live_folders()
    if not folders:
        st.info("No live runs yet. Start one above.")
        return
    names = [p.name for p in folders]
    pre = st.session_state.get("live_folder")
    pick = st.selectbox("Live run", names, index=names.index(pre) if pre in names else 0)
    st.session_state["live_folder"] = pick
    folder = live_root() / pick
    status = read_status(folder) or {}
    running = status.get("state") in ("starting", "running") or not status
    st.fragment(run_every=cfg.live.refresh_s if running else None)(view)(folder)
