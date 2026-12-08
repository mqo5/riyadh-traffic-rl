"""Data access for the dashboard (no Streamlit here, so it is testable).

Reads Phase 5 run folders (<results>/<run>/<day>/{steps.csv.gz, trips.csv.gz, incidents.csv,
summary.json, decisions.jsonl.gz}) and live-run folders, and caches the flat decision tables in
cfg.cache_dir (re-creatable at any time; never written next to the results).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config import ExperimentCfg, load_experiment
from src.dashboard.config import DashboardCfg
from src.explain.records import DecisionTable, load_cache, load_table, save_cache
from src.explain.sensitivity import load_reference, reference_values, save_reference
from src.explain.text import ExplainContext, context_from_cfg

RL_RUN = re.compile(r"^rl_(?P<variant>live|forecast|hybrid)_s(?P<seed>\d+)_(?P<tag>.+)$")
BASELINES = ("fixed", "actuated")
DECISIONS = "decisions.jsonl.gz"


@dataclass(frozen=True)
class RunInfo:
    run: str                       # folder name, e.g. rl_hybrid_s1_rd600_best
    kind: str                      # fixed | actuated | live | forecast | hybrid
    seed: int | None
    model: str | None              # model folder name (RL only)


def parse_run(run: str) -> RunInfo:
    m = RL_RUN.match(run)
    if m:
        return RunInfo(run, m["variant"], int(m["seed"]), run.removeprefix("rl_"))
    return RunInfo(run, run, None, None)


def run_sort_key(run: str) -> tuple:
    i = parse_run(run)
    order = ["fixed", "actuated", "live", "forecast", "hybrid"]
    return (order.index(i.kind) if i.kind in order else 9, i.seed or 0, run)


class Store:
    def __init__(self, cfg: DashboardCfg):
        self.cfg = cfg
        self._exp: dict[str, ExperimentCfg] = {}

    # ------------------------------------------------------------- configs
    def experiment(self, scenario: str) -> ExperimentCfg:
        if scenario not in self._exp:
            self._exp[scenario] = load_experiment(self.cfg.abs(self.cfg.scenarios[scenario]))
        return self._exp[scenario]

    @cached_property
    def ctx(self) -> ExplainContext:
        """Intersection, safety and RL settings are shared by all scenarios."""
        return context_from_cfg(self.experiment(next(iter(self.cfg.scenarios))))

    def results_dir(self, scenario: str) -> Path:
        e = self.experiment(scenario)
        return e.abs_path(e.paths.results_dir)

    def models_dir(self) -> Path:
        return self.experiment(next(iter(self.cfg.scenarios))).models_dir()

    def event_windows(self, scenario: str, day: str) -> list[tuple[float, float]]:
        """Unannounced event windows of this day (seconds), from the scenario config."""
        sc = self.experiment(scenario).scenario
        if sc is None:
            return []
        return [(w.start_h * 3600, w.end_h * 3600) for e in sc.events if e.date.isoformat() == day
                for w in e.windows]

    # ------------------------------------------------------------- discovery
    def runs(self, scenario: str) -> list[str]:
        d = self.results_dir(scenario)
        if not d.exists():
            return []
        runs = [p.name for p in d.iterdir() if p.is_dir() and p.name != "raw" and any(p.glob("*/summary.json"))]
        return sorted(runs, key=run_sort_key)

    def days(self, scenario: str, run: str) -> list[str]:
        d = self.results_dir(scenario) / run
        return sorted(p.name for p in d.iterdir() if (p / "summary.json").exists())

    def day_dir(self, scenario: str, run: str, day: str) -> Path:
        return self.results_dir(scenario) / run / day

    # ------------------------------------------------------------- files
    def summary(self, scenario: str, run: str, day: str) -> dict:
        return json.loads((self.day_dir(scenario, run, day) / "summary.json").read_text(encoding="utf-8"))

    def steps(self, scenario: str, run: str, day: str) -> pd.DataFrame:
        return pd.read_csv(self.day_dir(scenario, run, day) / "steps.csv.gz",
                           dtype={"incident_type": str, "incident_lane": str, "incident_id": str})

    def incidents(self, scenario: str, run: str, day: str) -> pd.DataFrame:
        p = self.day_dir(scenario, run, day) / "incidents.csv"
        return pd.read_csv(p) if p.exists() else pd.DataFrame()

    def has_decisions(self, scenario: str, run: str, day: str) -> bool:
        return (self.day_dir(scenario, run, day) / DECISIONS).exists()

    def cache_base(self, scenario: str, run: str, day: str) -> Path:
        return self.cfg.abs(self.cfg.cache_dir) / scenario / run / day

    def decisions(self, scenario: str, run: str, day: str) -> DecisionTable:
        """Flat decision table of one run-day (cached after the first read)."""
        base = self.cache_base(scenario, run, day)
        src = self.day_dir(scenario, run, day) / DECISIONS
        tab = load_cache(base)
        if tab is not None and base.with_suffix(".parquet").stat().st_mtime >= src.stat().st_mtime:
            return tab
        tab = load_table(src, self.ctx.layout)
        save_cache(tab, base)
        return tab

    # ------------------------------------------------------------- tables
    def phase5_table(self, name: str) -> pd.DataFrame | None:
        p = self.cfg.abs(self.cfg.phase5_dir) / f"{name}.csv"
        return pd.read_csv(p) if p.exists() else None

    def plots(self) -> list[Path]:
        d = self.cfg.abs(self.cfg.phase5_dir) / "plots"
        return sorted(d.glob("*.png")) if d.exists() else []

    # ------------------------------------------------------------- sensitivity
    def reference_path(self, variant: str) -> Path:
        e = self.cfg.explain
        return self.cfg.abs(self.cfg.cache_dir) / f"reference_{variant}_{e.reference_scenario}_s{e.reference_seed}.npz"

    def reference(self, variant: str, tag: str) -> tuple[list[str], np.ndarray, str]:
        """Typical value per state input for `variant` (built once from logged states, then cached)."""
        got = load_reference(self.reference_path(variant))
        if got is not None:
            return got
        e = self.cfg.explain
        run = f"rl_{variant}_s{e.reference_seed}_{tag}"
        sc = e.reference_scenario
        parts, names = [], None
        for day in self.days(sc, run):
            tab = self.decisions(sc, run, day)
            keep = tab.df["agent_in_control"].to_numpy()
            parts.append(tab.states[keep][:: e.reference_every])
            names = tab.names
        if not parts:
            raise FileNotFoundError(f"no logged decisions for {run} in scenario {sc}")
        states = np.concatenate(parts)
        source = f"{sc} scenario, {run}, {len(parts)} days, every {e.reference_every}th agent decision"
        ref = reference_values(states)
        save_reference(self.reference_path(variant), names, ref, len(states), source)
        return names, ref, source

    def load_model(self, model: str):
        from stable_baselines3 import DQN, PPO
        mdir = self.models_dir() / model
        meta = json.loads((mdir / "meta.json").read_text(encoding="utf-8"))
        return {"dqn": DQN, "ppo": PPO}[meta.get("algo", "dqn")].load(mdir / "model.zip", device="cpu"), meta


def steps_wide(steps: pd.DataFrame, value: str, every_s: int = 60) -> pd.DataFrame:
    """steps -> one column per approach, averaged over `every_s` bins (index: seconds of day)."""
    s = steps.assign(bin=(steps["time_s"] // every_s) * every_s)
    return s.pivot_table(index="bin", columns="approach", values=value, aggfunc="mean")


def incident_spans(inc: pd.DataFrame) -> list[dict]:
    """Incident windows from incidents.csv (logged schedule)."""
    if inc.empty:
        return []
    out = []
    for r in inc.itertuples():
        start = r.effective_start_s if pd.notna(getattr(r, "effective_start_s", np.nan)) else r.start_s
        out.append({"id": r.incident_id, "type": r.type, "approach": r.approach,
                    "start_s": float(start), "end_s": float(r.end_s)})
    return out


def mode_spans(df: pd.DataFrame) -> list[dict]:
    """Consecutive runs of the same mode: [{mode, start_s, end_s}]."""
    if df.empty:
        return []
    m = df["mode"].to_numpy()
    t = df["t"].to_numpy()
    cut = np.flatnonzero(m[1:] != m[:-1]) + 1
    starts = np.r_[0, cut]
    ends = np.r_[cut, len(m)]
    step = float(np.median(np.diff(t))) if len(t) > 1 else 5.0
    return [{"mode": m[a], "start_s": float(t[a]), "end_s": float(t[b - 1] + step)} for a, b in zip(starts, ends)]


def fallback_episodes(df: pd.DataFrame, lookback: int = 5) -> pd.DataFrame:
    """Periods where the agent was not in control, with the logged camera reason that started them.

    The bad decisions that trigger a fallback are logged while the agent is still in control, so
    the reason is taken from the last `lookback` decisions before the period (else from inside it).
    `at_start` marks the period at the start of a run (the agent always starts under actuated control)."""
    rows = []
    out = ~df["agent_in_control"].to_numpy()
    t = df["t"].to_numpy()
    reason = df["fallback_reason"]
    i, n = 0, len(df)
    while i < n:
        if not out[i]:
            i += 1
            continue
        j = i
        while j < n and out[j]:
            j += 1
        before = reason.iloc[max(0, i - lookback):i].dropna()
        inside = reason.iloc[i:j].dropna()
        why = before.iloc[-1] if len(before) else (inside.iloc[0] if len(inside) else None)
        rows.append({"start_s": t[i], "end_s": t[j - 1], "decisions": j - i, "reason": why, "at_start": i == 0})
        i = j
    return pd.DataFrame(rows)
