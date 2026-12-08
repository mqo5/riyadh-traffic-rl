"""Phase 5 analysis of the test-day runs (scripts/run_phase5.py) of every scenario.

Usage:
  python scripts/analyze_phase5.py [--configs configs/phase5.yaml configs/phase5_heavy.yaml
      configs/phase5_event.yaml] [--tag rd600_best] [--workers 14]
Writes to results/phase5/:
  days.csv        one row per scenario x day x run (summary metrics; onset metrics on the
                  recurring NORMAL-profile onset windows, identical for every scenario)
  onsets.csv      one row per recurring onset window and run
  events.csv      one row per event window and run
  incidents.csv   one row per incident and run (logged recovery + common-target recovery,
                  green share and wait on the affected approach)
  modes.csv       agent modes and forecast trust per decision log, overall and per window kind
  paired.csv      paired day-by-day comparisons with bootstrap 95% CIs
  report_tables.md  the tables used in report.md
See src/eval/phase5.py for the definitions.
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src.common.config import generation_demand, load_experiment  # noqa: E402
from src.demand.calendar import day_info, select_dates  # noqa: E402
from src.demand.profiles import peak_onsets  # noqa: E402
from src.eval.peaks import AFTER_MIN, BEFORE_MIN  # noqa: E402
from src.eval.phase5 import (AFTER_INCIDENT_S, EVENT_TAIL_S, add_common_recovery, analyze_run_day,  # noqa: E402
                             decision_modes, paired_diff)
from src.eval.summary import RECOVERY_HORIZON_S as RECOVERY_CAP  # noqa: E402

CONFIGS = ["configs/phase5.yaml", "configs/phase5_heavy.yaml", "configs/phase5_event.yaml"]
ORDER = ["fixed", "actuated", "rl_live", "rl_forecast", "rl_hybrid"]
NAMES = {"fixed": "Fixed-time", "actuated": "Actuated", "rl_live": "RL live-only",
         "rl_forecast": "RL forecast-only", "rl_hybrid": "RL hybrid"}
PAIRS = [("rl_hybrid", "rl_live"), ("rl_hybrid", "actuated"), ("rl_live", "actuated"),
         ("rl_forecast", "actuated"), ("actuated", "fixed")]
DAY_METRICS = ["avg_wait_s", "onset_avg_wait_s", "max_wait_any_s", "avg_queue_veh"]


def runs_of(cfg, tag: str) -> list[dict]:
    res = cfg.abs_path(cfg.paths.results_dir)
    out = [{"controller": c, "variant": None, "seed": None, "dir": res / c} for c in cfg.run.controllers]
    out += [{"controller": f"rl_{v}", "variant": v, "seed": s, "dir": res / f"rl_{v}_s{s}_{tag}"}
            for v in cfg.rl.state.variants for s in cfg.rl.agent.seeds]
    return out


def _analyze(job: dict) -> dict:
    r = analyze_run_day(job["day_dir"], job["onsets_h"], job["events"], job["interval"])
    modes = []
    dl = job["day_dir"] / "decisions.jsonl.gz"
    if job["controller"].startswith("rl_") and dl.exists():
        modes = decision_modes(dl, job["mode_windows"])
    return {"key": job["key"], **r, "modes": modes}


def row(key: dict, values: dict) -> dict:
    """Key columns first; the analysis key wins over same-named fields of a run (e.g. summary.json's
    'controller' is the run name like rl_live_s1_rd600_best, the key's is the variant rl_live)."""
    return {**key, **{k: v for k, v in values.items() if k not in key}}


def fmt_table(df: pd.DataFrame, floatfmt: str = "{:.1f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join([df.index.name or ""] + [str(c) for c in cols]) + " |",
             "|" + "---|" * (len(cols) + 1)]
    for i, r in df.iterrows():
        cells = [r[c] if isinstance(r[c], str) else ("" if pd.isna(r[c]) else floatfmt.format(r[c])) for c in cols]
        lines.append("| " + " | ".join([str(i)] + cells) + " |")
    return "\n".join(lines)


def seed_mean(df: pd.DataFrame, keys: list[str], metrics: list[str]) -> pd.DataFrame:
    """Average RL rows over seeds (baselines have one row per key already)."""
    return df.groupby(keys + ["controller"], dropna=False)[metrics].mean().reset_index()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--configs", nargs="+", default=CONFIGS)
    ap.add_argument("--tag", default="rd600_best")
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args()
    normal = load_experiment(CONFIGS[0])       # recurring onsets + day labels come from the normal model
    out = normal.abs_path(Path("results/phase5"))

    jobs = []
    for path in args.configs:
        cfg = load_experiment(path)
        sc = cfg.scenario.name
        gen = generation_demand(cfg)
        for d in select_dates(cfg.demand, cfg.run.days):
            info_n = day_info(d, normal.demand)
            onsets_h = peak_onsets(info_n, normal.demand)
            ev = day_info(d, gen).event
            events = [(("inbound", "outbound")[i] if i < 2 else f"w{i}", w.start_h, w.end_h)
                      for i, w in enumerate(ev.windows)] if ev is not None else []
            for run in runs_of(cfg, args.tag):
                day_dir = run["dir"] / d.isoformat()
                if not (day_dir / "summary.json").exists():
                    raise SystemExit(f"missing run {day_dir} (run scripts/run_phase5.py first)")
                key = {"scenario": sc, "date": d.isoformat(), "label": info_n.label,
                       "controller": run["controller"], "variant": run["variant"], "seed": run["seed"]}
                jobs.append({"key": key, "day_dir": day_dir, "onsets_h": onsets_h, "events": events,
                             "interval": cfg.run.log_interval_s, "controller": run["controller"],
                             "mode_windows": {
                                 "onset": [(h * 3600 - BEFORE_MIN * 60, h * 3600 + AFTER_MIN * 60) for h in onsets_h],
                                 "event": [(a * 3600, b * 3600 + EVENT_TAIL_S) for _, a, b in events]}})
    # incident windows for the mode analysis come from the day's incident schedule (same for all runs)
    for j in jobs:
        f = j["day_dir"] / "incidents.csv"
        inc = pd.read_csv(f) if f.exists() and f.stat().st_size > 0 else pd.DataFrame()
        j["mode_windows"]["incident"] = [(r.start_s, r.end_s + AFTER_INCIDENT_S) for r in inc.itertuples()] \
            if len(inc) else []
    print(f"analysing {len(jobs)} run-days", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(_analyze, jobs, chunksize=4))

    days = pd.DataFrame([row(r["key"], r["summary"]) for r in results])
    onsets = pd.DataFrame([row(r["key"], o) for r in results for o in r["onsets"]])
    events = pd.DataFrame([row(r["key"], e) for r in results for e in r["events"]])
    incs = add_common_recovery(pd.DataFrame([row(r["key"], i) for r in results for i in r["incidents"]]))
    modes = pd.DataFrame([row(r["key"], m) for r in results for m in r["modes"]])
    for name, df in [("days", days), ("onsets", onsets), ("events", events), ("incidents", incs), ("modes", modes)]:
        df.to_csv(out / f"{name}.csv", index=False)

    md: list[str] = ["# Phase 5 tables (generated by scripts/analyze_phase5.py)\n"]
    scen = [load_experiment(p).scenario.name for p in args.configs]

    # 1. main table: mean over days of the seed-mean; seed sd = sd of the per-seed means over days
    for m, lab in [("avg_wait_s", "Average wait (s)"), ("onset_avg_wait_s", "Wait around recurring peak onsets (s)"),
                   ("max_wait_any_s", "Worst single wait (s)"), ("avg_queue_veh", "Average queue (veh)"),
                   ("throughput_veh", "Throughput (veh/day)")]:
        per_seed = days.groupby(["scenario", "controller", "seed"], dropna=False)[m].mean().reset_index()
        mean = per_seed.groupby(["scenario", "controller"])[m].mean().unstack("scenario")
        sd = per_seed.groupby(["scenario", "controller"])[m].std().unstack("scenario")
        t = pd.DataFrame(index=pd.Index([NAMES[c] for c in ORDER], name="controller"))
        for s in scen:
            t[s] = [(f"{mean.loc[c, s]:.1f}" + (f" ({sd.loc[c, s]:.2f})" if pd.notna(sd.loc[c, s]) else ""))
                    if m != "throughput_veh" else f"{mean.loc[c, s]:.0f}" for c in ORDER]
        md += [f"\n## {lab}: mean over the 14 test days (sd over 3 seeds)\n", fmt_table(t)]

    # 2. by day type, normal scenario
    sm = seed_mean(days, ["scenario", "date", "label"], ["avg_wait_s", "onset_avg_wait_s"])
    for m in ["avg_wait_s", "onset_avg_wait_s"]:
        for s in scen:
            t = sm[sm["scenario"] == s].groupby(["label", "controller"])[m].mean().unstack("controller")[ORDER]
            t.columns = [NAMES[c] for c in ORDER]
            n = days[(days["scenario"] == s) & (days["controller"] == "actuated")].groupby("label").size()
            t.index = [f"{i} (n={n[i]})" for i in t.index]
            t.index.name = "day type"
            md += [f"\n## {m} by day type, scenario {s}\n", fmt_table(t)]

    # 3. paired comparisons (per day, seed-averaged), per scenario and pooled
    sm = seed_mean(days, ["scenario", "date"], DAY_METRICS)
    sm["day"] = sm["scenario"] + "|" + sm["date"]
    rows = []
    for s in scen + ["all"]:
        sub = sm if s == "all" else sm[sm["scenario"] == s]
        for a, b in PAIRS:
            for m in DAY_METRICS:
                rows.append({"scenario": s, **paired_diff(sub, a, b, m, seed=normal.seed)})
    # per-seed check: seed s of A vs seed s of B (same training episode sequence)
    seeds = sorted(days["seed"].dropna().unique())
    for s in scen + ["all"]:
        sub = days if s == "all" else days[days["scenario"] == s]
        for a, b in [("rl_hybrid", "rl_live")]:
            for m in DAY_METRICS:
                n_better = 0
                for k in seeds:
                    da = sub[(sub["controller"] == a) & (sub["seed"] == k)].set_index(["scenario", "date"])[m]
                    db = sub[(sub["controller"] == b) & (sub["seed"] == k)].set_index(["scenario", "date"])[m]
                    n_better += int((da - db).mean() < 0)
                r = next(x for x in rows if x["scenario"] == s and x["a"] == a and x["b"] == b and x["metric"] == m)
                r["seeds_a_better"] = f"{n_better}/{len(seeds)}"
    paired = pd.DataFrame(rows)
    paired.to_csv(out / "paired.csv", index=False)
    for m in DAY_METRICS:
        t = paired[paired["metric"] == m].copy()
        t["pair"] = t["a"].map(NAMES) + " - " + t["b"].map(NAMES)
        t["diff [95% CI]"] = t.apply(lambda r: f"{r['diff']:+.2f} [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}]", axis=1)
        t["rel"] = t["rel_pct"].map(lambda v: f"{v:+.1f}%")
        t["A better on"] = t.apply(lambda r: f"{r['a_better_share'] * r['n_days']:.0f}/{r['n_days']} days", axis=1)
        t["seeds"] = t.get("seeds_a_better", pd.Series(index=t.index, dtype=object)).fillna("")
        t = t.set_index(["pair", "scenario"])[["diff [95% CI]", "rel", "A better on", "seeds"]]
        t.index = [f"{p} | {s}" for p, s in t.index]
        t.index.name = "A - B | scenario"
        md += [f"\n## Paired day-by-day differences: {m} (negative = A better)\n", fmt_table(t)]

    # 4. recurring onsets per onset time
    if len(onsets):
        o = seed_mean(onsets, ["scenario", "date", "onset_h"], ["onset_avg_wait_s", "onset_avg_queue_veh"])
        o["onset"] = o["onset_h"].map(lambda h: f"{int(h):02d}:{round(h % 1 * 60):02d}")
        for s in scen:
            t = o[o["scenario"] == s].groupby(["onset", "controller"])["onset_avg_wait_s"].mean().unstack()[ORDER]
            t.columns = [NAMES[c] for c in ORDER]
            n = o[(o["scenario"] == s) & (o["controller"] == "actuated")].groupby("onset").size()
            t.index = [f"{i} (n={n[i]})" for i in t.index]
            t.index.name = "onset"
            md += [f"\n## Wait around each recurring onset (+-30 min), scenario {s} (s)\n", fmt_table(t)]

    # 5. events
    if len(events):
        e = seed_mean(events, ["scenario", "date", "window"], ["onset_avg_wait_s", "onset_avg_queue_veh",
                                                                "onset_max_wait_s"])
        for s in scen:
            sub = e[e["scenario"] == s]
            if sub.empty or s != "event":
                continue
            t = sub.groupby(["window", "controller"])["onset_avg_wait_s"].mean().unstack()[ORDER]
            t.columns = [NAMES[c] for c in ORDER]
            t.index.name = "event window"
            md += [f"\n## Event windows (start to end + 30 min), mean wait (s), scenario {s}\n", fmt_table(t)]
            sub = sub.assign(day=sub["date"] + "|" + sub["window"])
            prs = [paired_diff(sub, a, b, "onset_avg_wait_s", seed=normal.seed) for a, b in PAIRS]
            t = pd.DataFrame(prs)
            t.index = (t["a"].map(NAMES) + " - " + t["b"].map(NAMES))
            t.index.name = "A - B (event windows)"
            t["diff [95% CI]"] = t.apply(lambda r: f"{r['diff']:+.2f} [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}]", axis=1)
            t["A better on"] = t.apply(lambda r: f"{r['a_better_share'] * r['n_days']:.0f}/{r['n_days']}", axis=1)
            md += ["\n", fmt_table(t[["diff [95% CI]", "A better on"]])]

    # 6. incidents
    if len(incs):
        cols = ["recovery_s", "recovery_common_s", "wait_inc_app_s", "green_share_inc", "green_share_after",
                "pre_queue", "queue_inc_app", "queue_other"]
        im = seed_mean(incs, ["scenario", "date", "incident_id", "type"], cols)
        for c in ("recovery_s", "recovery_common_s"):   # not recovered within 1 h -> 1 h (censored)
            im[c + "_cens"] = im[c].fillna(RECOVERY_CAP)
        t = im.groupby(["type", "controller"])[[c + "_cens" for c in ("recovery_s", "recovery_common_s")]
                                                + cols[2:]].mean()
        n = im[im["controller"] == "actuated"].groupby("type").size()
        for typ in t.index.get_level_values(0).unique():
            tt = t.loc[typ].reindex(ORDER)
            tt.index = [NAMES[c] for c in ORDER]
            tt.index.name = "controller"
            tt.columns = ["recovery (s)", "recovery, common target (s)", "wait on affected approach (s)",
                          "green share during", "green share 15 min after", "queue before",
                          "queue affected", "queue others"]
            md += [f"\n## Incidents: {typ} (n={n.get(typ, 0)} over all scenarios; seed-averaged)\n",
                   fmt_table(tt, "{:.2f}")]
        im["day"] = im["scenario"] + "|" + im["date"] + "|" + im["incident_id"]
        prs = []
        for m in ["recovery_s_cens", "recovery_common_s_cens", "wait_inc_app_s"]:
            for a, b in [("rl_hybrid", "actuated"), ("rl_live", "actuated"), ("rl_hybrid", "rl_live")]:
                prs.append(paired_diff(im, a, b, m, seed=normal.seed))
        t = pd.DataFrame(prs)
        t.index = t["metric"] + ": " + t["a"].map(NAMES) + " - " + t["b"].map(NAMES)
        t.index.name = "per incident, A - B"
        t["diff [95% CI]"] = t.apply(lambda r: f"{r['diff']:+.1f} [{r['ci_lo']:+.1f}, {r['ci_hi']:+.1f}]", axis=1)
        t["A better on"] = t.apply(lambda r: f"{r['a_better_share'] * r['n_days']:.0f}/{r['n_days']}", axis=1)
        md += ["\n## Incidents, paired per incident (all scenarios)\n", fmt_table(t[["diff [95% CI]", "A better on"]])]

    # 7. agent modes and trust
    if len(modes):
        g = modes.groupby(["scenario", "variant", "window"])[
            ["mode_forecast-driven", "mode_reactive", "mode_incident", "mode_fallback", "override_share",
             "trust_mean", "trust_below_05"]].mean()
        g.index = [f"{s} / {v} / {w}" for s, v, w in g.index]
        g.index.name = "scenario / variant / window"
        g.columns = ["forecast-driven", "reactive", "incident", "fallback", "safety override", "trust mean",
                     "trust < 0.5"]
        md += ["\n## Agent modes and forecast trust (share of decisions)\n", fmt_table(g, "{:.3f}")]

    (out / "report_tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"wrote {out / 'report_tables.md'}")


if __name__ == "__main__":
    main()
