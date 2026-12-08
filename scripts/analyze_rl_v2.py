"""RL v2 report: the v2 agents (cloned TUNED actuated, trained with the calibrated camera) on the 42 Phase 5
test days, next to the tuned and default actuated baselines and the v1 (Phase 4) agents.

  python scripts/analyze_rl_v2.py [--workers 12]
Every controller is analysed with the Phase 5 code (day, peak-onset and event-window metrics from the
step logs); seeds are averaged per day and CIs are paired bootstraps over days (hard rule 5: same days,
seeds and incidents everywhere). Camera: v2 and "v1 (calibrated camera)" use configs/observation_cv.yaml,
"v1 (Phase 5)" the placeholder camera; the actuated baselines use loop detectors (no camera).
Output: results/rl_v2/v2_days.csv, v2_events.csv, v2_paired.csv, v2_report.md
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from scripts.analyze_phase5 import fmt_table, row, seed_mean  # noqa: E402
from src.common.config import REPO_ROOT, generation_demand, load_experiment  # noqa: E402
from src.demand.calendar import day_info, select_dates  # noqa: E402
from src.demand.profiles import peak_onsets  # noqa: E402
from src.eval.phase5 import analyze_run_day, paired_diff  # noqa: E402

SCENARIOS = {"normal": "configs/phase5.yaml", "heavy": "configs/phase5_heavy.yaml", "event": "configs/phase5_event.yaml"}
VARIANTS = ["live", "hybrid"]
SEEDS = [1, 2, 3]
METRICS = ["avg_wait_s", "max_wait_any_s", "onset_avg_wait_s", "avg_queue_veh", "throughput_veh"]
NAMES = {"actuated": "Actuated (default)", "actuated_tuned": "Actuated (tuned)",
         "rl_v1_live": "v1 live (Phase 5 camera)", "rl_v1_hybrid": "v1 hybrid (Phase 5 camera)",
         "rl_v1cal_live": "v1 live (calibrated camera)", "rl_v1cal_hybrid": "v1 hybrid (calibrated camera)",
         "rl_v2_live": "v2 live", "rl_v2_hybrid": "v2 hybrid"}
BOOT = {"n_boot": 10000, "seed": 20260104}


def sources(sc: str) -> list[tuple[str, str | None, int | None, Path]]:
    """(controller, variant, seed, run folder) of every run to analyse in scenario sc."""
    r = REPO_ROOT / "results"
    v1cal = r / "phase6" / "rl_cv_noise" if sc == "normal" else r / "rl_v2" / "v1_calibrated" / sc
    out = [("actuated", None, None, r / "phase5" / sc / "actuated"),
           ("actuated_tuned", None, None, r / "phase5b" / "tuned_actuated" / sc / "actuated_tuned")]
    for v in VARIANTS:
        for s in SEEDS:
            out += [(f"rl_v1_{v}", v, s, r / "phase5" / sc / f"rl_{v}_s{s}_rd600_best"),
                    (f"rl_v1cal_{v}", v, s, v1cal / f"rl_{v}_s{s}_rd600_best"),
                    (f"rl_v2_{v}", v, s, r / "rl_v2" / "test" / sc / f"rl_{v}_s{s}_v2_best")]
    return out


def _analyze(job: dict) -> dict:
    r = analyze_run_day(job["day_dir"], job["onsets_h"], job["events"], job["interval"])
    return {"key": job["key"], "summary": r["summary"], "events": r["events"]}


def analyze(sources_fn, names: dict, pairs: list[tuple[str, str]], out: Path, prefix: str,
            header: list[str], workers: int = 12) -> str:
    """Analyse every run of sources_fn(scenario) on the 42 test days; write <prefix>_days/events/paired.csv
    and <prefix>_report.md in out; return the report text."""
    out.mkdir(parents=True, exist_ok=True)
    normal = load_experiment(SCENARIOS["normal"])
    jobs, missing = [], []
    for sc, path in SCENARIOS.items():
        cfg = load_experiment(path)
        gen = generation_demand(cfg)
        for d in select_dates(cfg.demand, cfg.run.days):
            info_n = day_info(d, normal.demand)
            ev = day_info(d, gen).event
            events = [(("inbound", "outbound")[i] if i < 2 else f"w{i}", w.start_h, w.end_h)
                      for i, w in enumerate(ev.windows)] if ev is not None else []
            for ctrl, v, s, folder in sources_fn(sc):
                day_dir = folder / d.isoformat()
                if not (day_dir / "summary.json").exists():
                    missing.append(str(day_dir.relative_to(REPO_ROOT)))
                    continue
                key = {"scenario": sc, "date": d.isoformat(), "label": info_n.label, "controller": ctrl,
                       "variant": v, "seed": s}
                jobs.append({"key": key, "day_dir": day_dir, "onsets_h": peak_onsets(info_n, normal.demand),
                             "events": events, "interval": cfg.run.log_interval_s})
    if missing:
        print(f"WARNING: {len(missing)} runs missing (left out), e.g. {missing[:3]}", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_analyze, jobs, chunksize=2))
    days = pd.DataFrame([row(r["key"], r["summary"]) for r in results])
    events = pd.DataFrame([row(r["key"], e) for r in results for e in r["events"]])
    days.to_csv(out / f"{prefix}_days.csv", index=False)
    events.to_csv(out / f"{prefix}_events.csv", index=False)

    order = [c for c in names if c in set(days.controller)]
    scen = list(SCENARIOS)
    md = list(header)
    for m, lab in [("avg_wait_s", "Average wait (s)"), ("max_wait_any_s", "Worst wait (s)"),
                   ("onset_avg_wait_s", "Peak-onset wait (s)")]:
        mean = days.groupby(["scenario", "controller"])[m].mean().unstack("scenario")
        tab = pd.DataFrame(index=pd.Index([names[c] for c in order], name="controller"))
        for s in scen:
            tab[s] = [mean.loc[c, s] if s in mean.columns else float("nan") for c in order]
        tab["all"] = [days[days.controller == c].groupby(["scenario", "date"])[m].mean().mean() for c in order]
        md += [f"\n## {lab}: mean over the test days\n", fmt_table(tab)]
    sm = seed_mean(days, ["scenario", "date"], METRICS)
    sm["day"] = sm["scenario"] + "|" + sm["date"]
    em = seed_mean(events, ["scenario", "date", "window"], ["onset_avg_wait_s"])
    em["day"] = em["scenario"] + "|" + em["date"] + "|" + em["window"]
    have = set(days.controller)
    pairs = [(x, y) for x, y in pairs if x in have and y in have]
    rows = []
    for s in scen + ["all"]:
        sub = sm if s == "all" else sm[sm.scenario == s]
        for x, y in pairs:
            if not {x, y} <= set(sub.controller):
                continue
            for m in METRICS:
                rows.append({"scenario": s, **paired_diff(sub, x, y, m, **BOOT)})
    for x, y in pairs:
        rows.append({"scenario": "event windows", **paired_diff(em, x, y, "onset_avg_wait_s", **BOOT)})
    paired = pd.DataFrame(rows)
    if paired.empty:
        raise SystemExit("nothing to compare yet")
    paired = paired[paired.n_days > 0]
    paired.to_csv(out / f"{prefix}_paired.csv", index=False)
    x = paired[paired.metric.isin(["avg_wait_s", "max_wait_any_s", "onset_avg_wait_s"])].copy()
    x["pair"] = x.a.map(names) + " − " + x.b.map(names)
    x["diff [95% CI]"] = x.apply(lambda r: f"{r['diff']:+.2f} [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}]", axis=1)
    x["A better on"] = x.apply(lambda r: f"{round(r['a_better_share'] * r['n_days'])}/{int(r['n_days'])}", axis=1)
    for m in ["avg_wait_s", "max_wait_any_s", "onset_avg_wait_s"]:
        y = x[x.metric == m].set_index(["scenario", "pair"])[["diff [95% CI]", "A better on"]]
        y.index = [f"{s} · {p}" for s, p in y.index]
        y.index.name = "scenario · A − B"
        md += [f"\n## Paired differences, {m} (negative = A better)\n", fmt_table(y)]
    rl = days[days.controller.str.startswith("rl_")]
    if "rl_fallback_decisions" in rl.columns:
        sh = rl.assign(fallback=rl.rl_fallback_decisions / rl.rl_decisions, overrides=rl.rl_overrides / rl.rl_decisions)
        t = sh.groupby("controller")[["fallback", "overrides"]].mean().reindex([c for c in order if c.startswith("rl_")])
        t.index = [names[c] for c in t.index]
        t.index.name = "agent"
        md += ["\n## Fallback and safety-override shares (all scenarios)\n", fmt_table(t * 100, "{:.1f}%")]
    text = "\n".join(md) + "\n"
    (out / f"{prefix}_report.md").write_text(text, encoding="utf-8")
    return text


PAIRS = [("rl_v2_hybrid", "actuated_tuned"), ("rl_v2_live", "actuated_tuned"),
         ("rl_v2_hybrid", "rl_v1cal_hybrid"), ("rl_v2_live", "rl_v1cal_live"),
         ("rl_v2_hybrid", "rl_v2_live"), ("rl_v2_hybrid", "actuated"),
         ("rl_v1cal_hybrid", "actuated_tuned"), ("actuated_tuned", "actuated")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default="results/rl_v2")
    a = ap.parse_args()
    header = ["# RL v2 (generated by scripts/analyze_rl_v2.py)\n",
              "v2 = cloned TUNED actuated, fine-tuned 600k PPO steps with the calibrated camera, tuned-actuated fallback.",
              "RL rows: mean of 3 seeds. 14 test days per scenario.\n"]
    text = analyze(sources, NAMES, PAIRS, REPO_ROOT / a.out, "v2", header, a.workers)
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
