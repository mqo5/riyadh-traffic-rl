"""How much does each input group move the agent's decisions? (Phase 5b, model test on logged states)

  python scripts/analyze_sensitivity.py --config configs/dashboard.yaml [--variant hybrid] [--tag rd600_best]
For every Phase 5 run-day of the variant (all seeds, all scenarios), the saved policy is re-run on
each logged state with one input group at a time set to its typical value (same test as the
dashboard). Only decisions the agent made during a green are used.
Per group: mean |change of P(next)|, share of decisions changed by >= 0.05, and share whose greedy
choice (keep/next) flips. "event" rows use only decisions inside unannounced event windows.
Output: results/phase5b/sensitivity_by_day.csv, sensitivity_summary.csv
Deterministic (no sampling): the same logs and models give the same numbers.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import src  # noqa: E402,F401
from src.dashboard.config import load_dashboard  # noqa: E402
from src.dashboard.data import Store, parse_run  # noqa: E402
from src.explain.sensitivity import sensitivity  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/dashboard.yaml")
    ap.add_argument("--variant", default="hybrid")
    ap.add_argument("--tag", default="rd600_best")
    ap.add_argument("--out", default="results/phase5b")
    a = ap.parse_args()
    cfg = load_dashboard(a.config)
    store = Store(cfg)
    A = store.ctx.layout.approaches
    names, ref, source = store.reference(a.variant, a.tag)
    print(f"typical values: {source}")
    rows = []
    for sc in cfg.scenarios:
        for run in store.runs(sc):
            info = parse_run(run)
            if info.kind != a.variant or not run.endswith(a.tag):
                continue
            model, _ = store.load_model(info.model)
            for day in store.days(sc, run):
                tab = store.decisions(sc, run, day)
                df = tab.df
                s = sensitivity(model, tab.states, tab.names, A, ref)
                ok = (df.agent_in_control & (df.stage == "green")).to_numpy()
                ev = np.zeros(len(df), bool)
                for lo, hi in store.event_windows(sc, day):
                    ev |= (df.t >= lo).to_numpy() & (df.t < hi).to_numpy()
                base_next = s.p_next > 0.5
                for g, v in s.p_next_without.items():
                    d = np.abs(v - s.p_next)
                    flip = (v > 0.5) != base_next
                    for win, m in (("all", ok), ("event", ok & ev)):
                        if m.sum():
                            rows.append(dict(scenario=sc, run=run, seed=info.seed, day=day, window=win, group=g,
                                             decisions=int(m.sum()), mean_abs_change=float(d[m].mean()),
                                             share_change_005=float((d[m] >= 0.05).mean()),
                                             share_flip=float(flip[m].mean())))
            print(f"{sc} {run} done", flush=True)
    r = pd.DataFrame(rows)
    out = cfg.abs(Path(a.out))
    out.mkdir(parents=True, exist_ok=True)
    r.to_csv(out / "sensitivity_by_day.csv", index=False)
    cols = ["mean_abs_change", "share_change_005", "share_flip"]
    summ = r.groupby(["window", "scenario", "group"])[cols].mean().reset_index()
    summ.to_csv(out / "sensitivity_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(r.groupby(["window", "group"])[cols].mean().round(3).to_string())


if __name__ == "__main__":
    main()
