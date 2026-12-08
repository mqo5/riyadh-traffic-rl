"""Phase 6 evaluation: CV tracks vs UA-DETRAC ground truth, inside the camera zones (main venv).

  python scripts/eval_cv.py --config configs/phase6.yaml --split dev            # all detector candidates
  python scripts/eval_cv.py --config configs/phase6.yaml --split eval --model <m> --halt <v>
Per model: <results>/<split>/<model>/ with
  detections.parquet (every true in-zone box: distance, behind a large vehicle, detected?, condition)
  speed.parquet (relative speed errors), obs_err.parquet (LaneObservation errors, per CV halt speed),
  events.csv (zone entries / stop-line crossings), seq_stats.csv (false positives, id switches, frames)
and <results>/<split>/models.csv (one summary row per model). On dev the selection (detector, then CV
halt speed) is written to <results>/selection.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from src.vision.calibrate import (detection_table, false_positives, match_events, match_frames,  # noqa: E402
                                  observation_errors, speed_errors)
from src.vision.geometry import load_zones  # noqa: E402
from src.vision.observer import ObserverCfg, observe_zone, zone_events  # noqa: E402
from src.vision.tracks import add_road, add_speed, link_tracks, load_tracks, read_yolo_labels  # noqa: E402


def load_cfg(path: str) -> dict:
    return yaml.safe_load((REPO / path).read_text(encoding="utf-8"))


def ground_truth(cfg: dict, seq: str) -> pd.DataFrame:
    """GT tracks rebuilt from the per-frame boxes (cached next to the data)."""
    d, g = cfg["data"], cfg["ground_truth"]
    cache = REPO / d["root"] / seq / "gt_tracks.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    boxes = read_yolo_labels(REPO / d["root"] / seq / "labels", d["width"], d["height"],
                             {int(k): v for k, v in g["classes"].items()})
    gt = link_tracks(boxes, g["link_iou_min"], g["link_max_gap"])
    gt.to_parquet(cache, index=False)
    return gt


def analyze(job: dict) -> dict:
    cfg, seq, model = job["cfg"], job["seq"], job["model"]
    d, ob, mt = cfg["data"], cfg["observer"], cfg["matching"]
    fps = d["fps"]
    zones = load_zones(REPO / cfg["zones"])[seq]
    gt_all = ground_truth(cfg, seq)
    pred_all = load_tracks(REPO / cfg["results_dir"] / "tracks" / model / f"{seq}.parquet")
    cond = cfg["conditions"][seq]
    large = set(cfg["ground_truth"]["large"])
    out = {k: [] for k in ["det", "speed", "obs", "events", "stats"]}
    n_frames = int(gt_all.frame.max() - gt_all.frame.min() + 1)
    for z in zones:
        g = add_speed(add_road(gt_all, z), fps, ob["speed_window_s"])
        p = add_speed(add_road(pred_all, z), fps, ob["speed_window_s"])
        p = p[(p.frame >= g.frame.min()) & (p.frame <= g.frame.max())]
        gm, pm = match_frames(g, p, mt["iou_min"])
        tag = {"seq": seq, "zone": z.name, "cond": cond}
        det = detection_table(gm, large, mt["occluder_cover"]).assign(**tag)
        det["frac"] = det.dist_m / z.length_m
        out["det"].append(det)
        out["speed"].append(speed_errors(gm, pm, mt["min_true_speed_mps"]).assign(**tag))
        fp = false_positives(pm, n_frames, z.lanes, job["halt"])
        # id switches: distinct CV ids matched to one true track (true tracks seen >= 1 s in the zone)
        gz = gm[gm.in_zone & (gm.match >= 0)]
        long_ids = gm[gm.in_zone].groupby("track_id").size()
        long_ids = long_ids[long_ids >= fps].index
        ids = gz[gz.track_id.isin(long_ids)].assign(pid=lambda x: pm.track_id.to_numpy()[x.match.to_numpy()])
        per = ids.groupby("track_id").pid.nunique()
        in_pred = pm[pm.in_zone]
        out["stats"].append({**tag, "frames": n_frames, "lanes": z.lanes, "lane_hours": n_frames / fps / 3600 * z.lanes,
                             "true_boxes": int(gm.in_zone.sum()), "pred_boxes": int(len(in_pred)),
                             "pred_matched": int((in_pred.match >= 0).sum()), **fp,
                             "true_tracks": int(len(long_ids)), "id_switches": int((per - 1).clip(lower=0).sum())})
        tol = int(round(mt["event_tol_s"] * fps))
        te, tx = zone_events(g, z, 1.0, ob["entry_band_m"])
        pe, px = zone_events(p, z, 1.0, ob["entry_band_m"])
        for kind, a, b in [("entry", te, pe), ("exit", tx, px)]:
            out["events"].append({**tag, "kind": kind, "lane_hours": n_frames / fps / 3600 * z.lanes,
                                  **match_events(a, b, tol)})
        o_true = observe_zone(g, z, ObserverCfg(fps=fps, interval_s=ob["interval_s"], entry_band_m=ob["entry_band_m"],
                                                halt_speed_mps=ob["truth_halt_speed_mps"]), ob["stride_s"])
        for h in job["halts"]:
            o_pred = observe_zone(p, z, ObserverCfg(fps=fps, interval_s=ob["interval_s"], entry_band_m=ob["entry_band_m"], halt_speed_mps=h), ob["stride_s"])
            out["obs"].append(observation_errors(o_true, o_pred).assign(halt=h, **tag))
    res = {k: pd.concat(v, ignore_index=True) if k in ("det", "speed", "obs") else pd.DataFrame(v)
           for k, v in out.items()}
    return res


def summarize(r: dict, halt: float, fps_table: pd.DataFrame) -> dict:
    st, ev, det = r["stats"], r["events"], r["det"]
    o = r["obs"][r["obs"].halt == halt]
    exits, entries = ev[ev.kind == "exit"], ev[ev.kind == "entry"]
    return {
        "recall": float(det.detected.mean()),
        "precision": float(st.pred_matched.sum() / max(1, st.pred_boxes.sum())),
        "count_mae": float(o.vehicle_count_err.abs().mean()), "count_bias": float(o.vehicle_count_err.mean()),
        "queue_mae": float(o.queue_length_err.abs().mean()), "queue_bias": float(o.queue_length_err.mean()),
        "speed_mae": float(o.mean_speed_err.abs().mean()),
        "flow_in_mae": float(o.flow_in_err.abs().mean()), "flow_out_mae": float(o.flow_out_err.abs().mean()),
        "exit_recall": float(exits.matched.sum() / max(1, exits.n_true.sum())),
        "exit_phantom_per_lane_h": float(exits.phantom.sum() / exits.lane_hours.sum()),
        "entry_recall": float(entries.matched.sum() / max(1, entries.n_true.sum())),
        "entry_phantom_per_lane_h": float(entries.phantom.sum() / entries.lane_hours.sum()),
        "id_switches_per_track": float(st.id_switches.sum() / max(1, st.true_tracks.sum())),
        "rel_speed_err_median": float(r["speed"].rel_err.median()) if len(r["speed"]) else np.nan,
        "fps": float(fps_table.fps.mean()) if len(fps_table) else np.nan, "halt": halt,
    }


def run_model(cfg: dict, split: str, model: str, halts: list[float], workers: int) -> dict:
    seqs = cfg["data"]["sequences"][split]
    jobs = [{"cfg": cfg, "seq": s, "model": model, "halts": halts, "halt": halts[0]} for s in seqs]
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(analyze, jobs))
    r = {k: pd.concat([p[k] for p in parts], ignore_index=True) for k in parts[0]}
    out = REPO / cfg["results_dir"] / split / model
    out.mkdir(parents=True, exist_ok=True)
    r["det"].to_parquet(out / "detections.parquet", index=False)
    r["speed"].to_parquet(out / "speed.parquet", index=False)
    r["obs"].to_parquet(out / "obs_err.parquet", index=False)
    r["events"].to_csv(out / "events.csv", index=False)
    r["stats"].to_csv(out / "seq_stats.csv", index=False)
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase6.yaml")
    ap.add_argument("--split", choices=["dev", "eval"], required=True)
    ap.add_argument("--model")
    ap.add_argument("--halt", type=float)
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    res = REPO / cfg["results_dir"]
    cand = cfg["observer"]["cv_halt_speed_candidates"]
    models = [a.model] if a.model else cfg["detector"]["candidates"]
    rows = []
    for m in models:
        if not (res / "tracks" / m / "timing.csv").exists():
            print(f"{m}: no tracks, skipped")
            continue
        r = run_model(cfg, a.split, m, cand, cfg["workers"])
        fps_t = pd.read_csv(res / "tracks" / m / "timing.csv")
        fps_t = fps_t[fps_t.sequence.isin(cfg["data"]["sequences"][a.split])]
        for h in cand:
            rows.append({"model": m, **summarize(r, h, fps_t)})
        print(f"{m}: done", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(res / a.split / ("models.csv" if not a.model else f"models_{a.model}.csv"), index=False)
    if a.split == "dev" and not a.model:
        d = cfg["detector"]
        base = table[table.halt == cfg["observer"]["truth_halt_speed_mps"]]
        ok = base[base.fps >= d["min_fps"]]
        best = ok.sort_values(d["select_metric"]).iloc[0]
        halts = table[table.model == best.model].sort_values("queue_mae")
        sel = {"model": best.model, "halt_speed_mps": float(halts.iloc[0].halt),
               "rule": f"lowest {d['select_metric']} with fps >= {d['min_fps']} on dev, then lowest queue_mae over "
                       f"cv_halt_speed_candidates"}
        (res / "selection.json").write_text(json.dumps(sel, indent=2), encoding="utf-8")
        print(json.dumps(sel))
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
