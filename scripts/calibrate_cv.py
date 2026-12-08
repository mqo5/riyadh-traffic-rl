"""Phase 6: turn the CV-vs-truth measurements (eval sequences) into camera-noise parameters.

  python scripts/calibrate_cv.py --config configs/phase6.yaml
Reads <results>/selection.json (model, CV halt speed chosen on dev) and <results>/eval/<model>/, fits on the
DAY sequences (night and rain are reported as detection factors, like the dust / glare factors), and writes
  configs/observation_cv.yaml          configs/observation.yaml with the measured noise values
  <results>/calibration.json, calibration.md, by_condition.csv
Parameters UA-DETRAC cannot measure (frame dropouts, outages, dust, glare, incident-flag errors) keep their
placeholder values; the report lists which is which.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from src.vision.calibrate import fit_detection, occlusion_hidden, robust_sd  # noqa: E402


def md_table(df: pd.DataFrame) -> str:
    rows = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    rows += ["| " + " | ".join(f"{v:g}" if isinstance(v, float) else str(v) for v in r) + " |"
             for r in df.itertuples(index=False)]
    return "\n".join(rows)


def rates(stats: pd.DataFrame, events: pd.DataFrame, interval_s: float) -> dict:
    lane_obs = (events.lane_hours * 3600 / interval_s)
    ex, en = events[events.kind == "exit"], events[events.kind == "entry"]
    return {
        "fp_per_lane_obs": float(stats.n_fp.sum() / (stats.frames * stats.lanes).sum()),
        "fp_halted_share": float(np.average(stats.fp_halted_share.fillna(0), weights=stats.n_fp.clip(lower=1e-9))),
        "exit_recall": float(ex.matched.sum() / ex.n_true.sum()),
        "entry_recall": float(en.matched.sum() / en.n_true.sum()),
        "exit_phantom_per_lane_obs": float(ex.phantom.sum() / lane_obs[ex.index].sum()),
        "exit_phantom_per_true": float(ex.phantom.sum() / ex.n_true.sum()),
        "entry_phantom_per_true": float(en.phantom.sum() / en.n_true.sum()),
        "entry_phantom_per_lane_obs": float(en.phantom.sum() / lane_obs[en.index].sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase6.yaml")
    ap.add_argument("--base", default="configs/observation.yaml")
    ap.add_argument("--out", default="configs/observation_cv.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load((REPO / a.config).read_text(encoding="utf-8"))
    res = REPO / cfg["results_dir"]
    sel = json.loads((res / "selection.json").read_text(encoding="utf-8"))
    ev_dir = res / "eval" / sel["model"]
    det = pd.read_parquet(ev_dir / "detections.parquet")
    spd = pd.read_parquet(ev_dir / "speed.parquet")
    obs = pd.read_parquet(ev_dir / "obs_err.parquet")
    obs = obs[np.isclose(obs.halt, sel["halt_speed_mps"])]
    stats = pd.read_csv(ev_dir / "seq_stats.csv")
    events = pd.read_csv(ev_dir / "events.csv")
    base = yaml.safe_load((REPO / a.base).read_text(encoding="utf-8"))
    zone_len = float(base["camera"]["zone_length_m"])
    interval = float(cfg["observer"]["interval_s"])

    day = det[det.cond == "day"]
    fit = fit_detection(day, zone_len)
    fit_frac = fit_detection(day.assign(dist_m=day.frac), 1.0)
    # The noise model's p_far is "detection at the far end of the camera zone". Fitting on the zone fraction
    # matches that meaning without extrapolating: UA-DETRAC zones reach 30-60 m, the SIM zone is 100 m, and a
    # straight line in metres extrapolated to 100 m (kept as detection_fit_m) is not credible.
    occ = occlusion_hidden(day.assign(dist_m=day.frac), fit_frac, 1.0)
    r_day = rates(stats[stats.cond == "day"], events[events.cond == "day"], interval)
    sp_day = spd[spd.cond == "day"].rel_err
    measured = {
        "detection.p_near": fit_frac["p_near"], "detection.p_far": fit_frac["p_far"],
        "occlusion.p_hidden_behind_large": occ["p_hidden"],
        "false_positives_per_obs": r_day["fp_per_lane_obs"],
        "false_positive_halted_share": r_day["fp_halted_share"],
        "speed_rel_sd": robust_sd(sp_day.to_numpy()),
        "flow_false_per_obs": 0.0,
        "flow_in_recall": r_day["entry_recall"], "flow_out_recall": r_day["exit_recall"],
        "flow_in_phantom_per_vehicle": r_day["entry_phantom_per_true"],
        "flow_out_phantom_per_vehicle": r_day["exit_phantom_per_true"],
    }
    # per condition: detection factor vs day (same distance mix not enforced: crude ratio) and errors
    rows = []
    for c, g in det.groupby("cond"):
        o = obs[obs.cond == c]
        r = rates(stats[stats.cond == c], events[events.cond == c], interval)
        near, day_near = g[(g.dist_m < 30) & ~g.behind_large], day[(day.dist_m < 30) & ~day.behind_large]
        rows.append({"condition": c, "true_boxes": len(g), "recall": g.detected.mean(),
                     "recall_0_30m": near.detected.mean(),
                     "detection_factor_vs_day_0_30m": near.detected.mean() / day_near.detected.mean(),
                     "count_mae": o.vehicle_count_err.abs().mean(), "queue_mae": o.queue_length_err.abs().mean(),
                     "speed_mae_mps": o.mean_speed_err.abs().mean(),
                     "rel_speed_sd": robust_sd(spd[spd.cond == c].rel_err.to_numpy()), **r})
    by_cond = pd.DataFrame(rows)
    by_cond.to_csv(res / "by_condition.csv", index=False)

    new = json.loads(json.dumps(base))
    n = new["noise"]
    n["detection"]["p_near"] = round(measured["detection.p_near"], 3)
    n["detection"]["p_far"] = round(measured["detection.p_far"], 3)
    n["occlusion"]["p_hidden_behind_large"] = round(measured["occlusion.p_hidden_behind_large"], 3)
    n["false_positives_per_obs"] = round(measured["false_positives_per_obs"], 4)
    n["false_positive_halted_share"] = round(measured["false_positive_halted_share"], 3)
    n["speed_rel_sd"] = round(measured["speed_rel_sd"], 3)
    n["flow_false_per_obs"] = round(measured["flow_false_per_obs"], 4)
    for k in ["flow_in_recall", "flow_out_recall", "flow_in_phantom_per_vehicle", "flow_out_phantom_per_vehicle"]:
        n[k] = round(measured[k], 3)
    header = ("# GENERATED by scripts/calibrate_cv.py (Phase 6) from configs/observation.yaml: the camera noise\n"
              f"# values measured for {sel['model']} + ByteTrack on the UA-DETRAC day eval sequences.\n"
              "# Not measurable on UA-DETRAC (kept from the placeholder file): frame dropouts, outages, dust,\n"
              "# glare, incident-flag misses / false alarms, confidence noise. See results/phase6/calibration.md.\n")
    (REPO / a.out).write_text(header + yaml.safe_dump(new, sort_keys=False), encoding="utf-8")

    old = base["noise"]
    placeholder = {"detection.p_near": old["detection"]["p_near"], "detection.p_far": old["detection"]["p_far"],
                   "occlusion.p_hidden_behind_large": old["occlusion"]["p_hidden_behind_large"],
                   "false_positives_per_obs": old["false_positives_per_obs"],
                   "false_positive_halted_share": old["false_positive_halted_share"],
                   "speed_rel_sd": old["speed_rel_sd"], "flow_false_per_obs": old["flow_false_per_obs"],
                   "flow_in_recall": float("nan"), "flow_out_recall": float("nan"),
                   "flow_in_phantom_per_vehicle": 0.0, "flow_out_phantom_per_vehicle": 0.0}
    out = {"model": sel["model"], "cv_halt_speed_mps": sel["halt_speed_mps"], "measured": measured,
           "placeholder": placeholder, "detection_fit_m": fit, "detection_fit_zone_fraction": fit_frac,
           "occlusion": occ, "day_rates": r_day,
           "speed": {"median_rel_err": float(sp_day.median()), "sd": float(sp_day.std()), "n": int(len(sp_day))}}
    (res / "calibration.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    md = ["# Phase 6 camera-noise calibration (generated by scripts/calibrate_cv.py)\n",
          f"Detector: {sel['model']} + ByteTrack (COCO weights, no fine-tuning); CV halt speed "
          f"{sel['halt_speed_mps']} m/s; fitted on the UA-DETRAC day eval sequences.\n",
          "| parameter | placeholder | measured | note |", "|---|---|---|---|"]
    notes = {"detection.p_near": "linear fit on the zone fraction (0 = stop line)",
             "detection.p_far": f"same fit at the zone's far end (zones 30-60 m; a fit in metres extrapolated to "
                                f"{zone_len:.0f} m would give {fit['p_far']:.2f})",
             "false_positives_per_obs": "upper bound: unannotated real vehicles inside a zone count as false",
             "flow_false_per_obs": "phantom flows are modelled per true vehicle instead (they come from tracking real cars)",
             "flow_in_recall": "zone entries found (placeholder: detection probability at the zone end)",
             "flow_out_recall": "stop-line crossings found (placeholder: detection probability at the stop line)",
             "flow_in_phantom_per_vehicle": "extra entries per true entry (id switches near the far edge, duplicates)",
             "flow_out_phantom_per_vehicle": "extra stop-line crossings per true crossing",
             "speed_rel_sd": "robust SD (1.4826 x MAD) of pred/true - 1, moving vehicles"}
    for k in measured:
        md.append(f"| {k} | {placeholder[k]:g} | {measured[k]:.3f} | {notes.get(k, '')} |")
    md += ["", "## By condition (detection factor = recall within 30 m of the stop line / day; night and rain zones",
           "are shorter, so the all-distance recall is not comparable)", "",
           md_table(by_cond.round(3))]
    (res / "calibration.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
