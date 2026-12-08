"""Tuned actuated baseline (Phase 5b): grid search on val days, then the best setting on the test days.

  python scripts/tune_actuated.py --config configs/tuned_actuated.yaml [--workers 12] [--stage all|val|test|report]
1. val:    every grid setting (min green x max green x max gap; unsafe ones are rejected by the
           safety validator) on the val days of val_config -> <results>/val/<setting>/<date>/
           -> val_grid.csv, best setting by the lowest mean select_metric
2. test:   the best setting on the test days of every Phase 5 scenario -> <results>/<scenario>/actuated_tuned/
3. report: day, onset and event-window metrics with the Phase 5 code; paired comparisons (bootstrap CIs
           over days) against actuated, RL live-only and RL hybrid from results/phase5
           -> tuned_days.csv, tuned_paired.csv, tuned_report.md
Resumable: runs whose summary.json exists are skipped.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from scripts.analyze_phase5 import fmt_table, row, seed_mean  # noqa: E402
from scripts.run_ablation import load  # noqa: E402
from src.baselines.actuated import ActuatedController, ActuatedTiming, check_timing  # noqa: E402
from src.common.config import REPO_ROOT, generation_demand, load_experiment  # noqa: E402
from src.demand.calendar import day_info, select_dates  # noqa: E402
from src.demand.profiles import peak_onsets  # noqa: E402
from src.env.runner import SimulationRunner  # noqa: E402
from src.eval.phase5 import analyze_run_day, paired_diff  # noqa: E402

REF = ["actuated", "rl_live", "rl_hybrid"]
NAMES = {"actuated": "Actuated (default)", "actuated_tuned": "Actuated (tuned)", "rl_live": "RL live-only",
         "rl_hybrid": "RL hybrid"}
METRICS = ["avg_wait_s", "max_wait_any_s", "onset_avg_wait_s", "avg_queue_veh", "throughput_veh"]


def run_job(config: str, timing: tuple[float, float, float], d: date, out_root: str, name: str) -> dict:
    import src  # noqa: F401
    cfg = load_experiment(config)
    ctl = ActuatedController(cfg.intersection, ActuatedTiming(*timing), name=name)
    r = SimulationRunner(cfg, d, ctl, out_root=Path(out_root)).run()
    return {**r.summary, "timing": list(timing)}


def run_all(jobs: list[tuple], workers: int, label: str) -> None:
    print(f"{label}: {len(jobs)} runs to do", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(run_job, *j): j for j in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            s = f.result()
            print(f"[{i}/{len(jobs)}] {s['controller']:34s} {s['date']} wait={s['avg_wait_s']:6.1f}s", flush=True)


def grid(ab: dict, cfg) -> list[ActuatedTiming]:
    g = ab["grid"]
    out = []
    for mn, mx, gap in itertools.product(g["min_green_s"], g["max_green_s"], g["max_gap_s"]):
        t = ActuatedTiming(float(mn), float(mx), float(gap))
        errs = check_timing(t, cfg.intersection)
        if errs:
            print(f"skip {t.name}: {errs}")
            continue
        out.append(t)
    return out


def stage_val(ab: dict, res: Path, workers: int) -> ActuatedTiming:
    cfg = load_experiment(ab["val_config"])
    if cfg.run.days != "val":
        raise SystemExit("val_config must use run.days: val")
    dates = select_dates(cfg.demand, "val")
    settings = grid(ab, cfg)
    jobs = [(ab["val_config"], (t.min_green_s, t.max_green_s, t.max_gap_s), d, str(res / "val"), t.name)
            for t in settings for d in dates
            if not (res / "val" / t.name / d.isoformat() / "summary.json").exists()]
    run_all(jobs, workers, "val grid")
    rows = []
    for t in settings:
        for d in dates:
            s = json.loads((res / "val" / t.name / d.isoformat() / "summary.json").read_text(encoding="utf-8"))
            rows.append({"setting": t.name, "min_green_s": t.min_green_s, "max_green_s": t.max_green_s,
                         "max_gap_s": t.max_gap_s, "date": d.isoformat(),
                         **{m: s.get(m) for m in ["avg_wait_s", "max_wait_any_s", "avg_queue_veh", "throughput_veh"]}})
    df = pd.DataFrame(rows)
    df.to_csv(res / "val_grid_days.csv", index=False)
    m = ab["select_metric"]
    summ = df.groupby(["setting", "min_green_s", "max_green_s", "max_gap_s"])[
        ["avg_wait_s", "max_wait_any_s", "avg_queue_veh", "throughput_veh"]].mean().reset_index().sort_values(m)
    summ.to_csv(res / "val_grid.csv", index=False)
    best = summ.iloc[0]
    print("\nval grid, best 8 by", m, "\n" + summ.head(8).round(2).to_string(index=False))
    timing = ActuatedTiming(float(best.min_green_s), float(best.max_green_s), float(best.max_gap_s))
    (res / "best.json").write_text(json.dumps({**timing.__dict__, "name": timing.name, m: float(best[m]),
                                               "val_days": [d.isoformat() for d in dates]}, indent=2),
                                   encoding="utf-8")
    return timing


def best_timing(res: Path) -> ActuatedTiming:
    b = json.loads((res / "best.json").read_text(encoding="utf-8"))
    return ActuatedTiming(b["min_green_s"], b["max_green_s"], b["max_gap_s"])


def guard_test_dir(folder: Path, t: ActuatedTiming) -> None:
    """Test runs of a different setting are moved aside (never deleted, never silently reused)."""
    marker = folder / "setting.json"
    if folder.exists() and marker.exists():
        old = json.loads(marker.read_text(encoding="utf-8"))["name"]
        if old != t.name:
            dest = folder.with_name(f"{folder.name}__{old}")
            folder.rename(dest)
            print(f"best setting changed: moved {folder} -> {dest.name}")
    folder.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({**t.__dict__, "name": t.name}, indent=2), encoding="utf-8")


def stage_test(ab: dict, res: Path, workers: int) -> None:
    t = best_timing(res)
    jobs = []
    for path in ab["test_configs"]:
        cfg = load_experiment(path)
        sc = cfg.scenario.name
        guard_test_dir(res / sc / "actuated_tuned", t)
        for d in select_dates(cfg.demand, cfg.run.days):
            if not (res / sc / "actuated_tuned" / d.isoformat() / "summary.json").exists():
                jobs.append((path, (t.min_green_s, t.max_green_s, t.max_gap_s), d, str(res / sc), "actuated_tuned"))
    run_all(jobs, workers, f"test ({t.name})")


def _analyze(job: dict) -> dict:
    r = analyze_run_day(job["day_dir"], job["onsets_h"], job["events"], job["interval"])
    return {"key": job["key"], "summary": r["summary"], "events": r["events"]}


def stage_report(ab: dict, res: Path, workers: int) -> None:
    t = best_timing(res)
    normal = load_experiment(ab["test_configs"][0])
    jobs = []
    for path in ab["test_configs"]:
        cfg = load_experiment(path)
        sc = cfg.scenario.name
        gen = generation_demand(cfg)
        for d in select_dates(cfg.demand, cfg.run.days):
            info_n = day_info(d, normal.demand)
            ev = day_info(d, gen).event
            events = [(("inbound", "outbound")[i] if i < 2 else f"w{i}", w.start_h, w.end_h)
                      for i, w in enumerate(ev.windows)] if ev is not None else []
            key = {"scenario": sc, "date": d.isoformat(), "label": info_n.label, "controller": "actuated_tuned",
                   "variant": None, "seed": None}
            jobs.append({"key": key, "day_dir": res / sc / "actuated_tuned" / d.isoformat(),
                         "onsets_h": peak_onsets(info_n, normal.demand), "events": events,
                         "interval": cfg.run.log_interval_s})
    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_analyze, jobs, chunksize=2))
    p5 = normal.abs_path(Path("results/phase5"))
    days5, ev5 = pd.read_csv(p5 / "days.csv"), pd.read_csv(p5 / "events.csv")
    days = pd.concat([days5[days5.controller.isin(REF)],
                      pd.DataFrame([row(r["key"], r["summary"]) for r in results])], ignore_index=True)
    events = pd.concat([ev5[ev5.controller.isin(REF)],
                        pd.DataFrame([row(r["key"], e) for r in results for e in r["events"]])], ignore_index=True)
    days.to_csv(res / "tuned_days.csv", index=False)

    order = ["actuated", "actuated_tuned", "rl_live", "rl_hybrid"]
    scen = list(dict.fromkeys(days.scenario))
    md = ["# Tuned actuated baseline (generated by scripts/tune_actuated.py)\n",
          f"Best setting on the val days: min green {t.min_green_s:g} s, max green {t.max_green_s:g} s, "
          f"max gap {t.max_gap_s:g} s (default: min 19, max 50, gap 3). RL rows: mean of 3 seeds.\n"]
    for m, lab in [("avg_wait_s", "Average wait (s)"), ("max_wait_any_s", "Worst wait (s)"),
                   ("onset_avg_wait_s", "Peak-onset wait (s)")]:
        mean = days.groupby(["scenario", "controller"])[m].mean().unstack("scenario")
        tab = pd.DataFrame(index=pd.Index([NAMES[c] for c in order], name="controller"))
        for s in scen:
            tab[s] = [mean.loc[c, s] for c in order]
        md += [f"\n## {lab}: mean over the 14 test days\n", fmt_table(tab)]
    sm = seed_mean(days, ["scenario", "date"], METRICS)
    sm["day"] = sm["scenario"] + "|" + sm["date"]
    em = seed_mean(events, ["scenario", "date", "window"], ["onset_avg_wait_s"])
    em["day"] = em["scenario"] + "|" + em["date"] + "|" + em["window"]
    pairs = [("actuated_tuned", "actuated"), ("rl_hybrid", "actuated_tuned"), ("rl_live", "actuated_tuned")]
    bs = ab["bootstrap"]
    rows = []
    for s in scen + ["all"]:
        sub = sm if s == "all" else sm[sm.scenario == s]
        for a, b in pairs:
            for m in METRICS:
                rows.append({"scenario": s, **paired_diff(sub, a, b, m, n_boot=bs["samples"], seed=bs["seed"])})
    for a, b in pairs:
        rows.append({"scenario": "event windows",
                     **paired_diff(em, a, b, "onset_avg_wait_s", n_boot=bs["samples"], seed=bs["seed"])})
    paired = pd.DataFrame(rows)
    paired.to_csv(res / "tuned_paired.csv", index=False)
    x = paired[paired.metric.isin(["avg_wait_s", "max_wait_any_s", "onset_avg_wait_s"])].copy()
    x["pair"] = x.a.map(NAMES) + " − " + x.b.map(NAMES)
    x["diff [95% CI]"] = x.apply(lambda r: f"{r['diff']:+.2f} [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}]", axis=1)
    x["A better on"] = x.apply(lambda r: f"{round(r['a_better_share'] * r['n_days'])}/{r['n_days']}", axis=1)
    for m in ["avg_wait_s", "max_wait_any_s", "onset_avg_wait_s"]:
        y = x[x.metric == m].set_index(["scenario", "pair"])[["diff [95% CI]", "A better on"]]
        y.index = [f"{s} · {p}" for s, p in y.index]
        y.index.name = "scenario · A − B"
        md += [f"\n## Paired differences, {m} (negative = A better)\n", fmt_table(y)]
    (res / "tuned_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"report: {res / 'tuned_report.md'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/tuned_actuated.yaml")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--stage", default="all", choices=["all", "val", "test", "report"])
    a = ap.parse_args()
    ab = load(a.config)
    for p in [ab["val_config"], *ab["test_configs"]]:
        if load_experiment(p).seed != ab["seed"]:
            raise SystemExit(f"{p}: seed differs from {ab['seed']}")
    res = REPO_ROOT / ab["results_dir"]
    res.mkdir(parents=True, exist_ok=True)
    w = a.workers or ab["workers"]
    if a.stage in ("all", "val"):
        stage_val(ab, res, w)
    if a.stage in ("all", "test"):
        stage_test(ab, res, w)
    if a.stage in ("all", "report"):
        stage_report(ab, res, w)


if __name__ == "__main__":
    main()
