"""Annotated demo video of the Phase 6 CV pipeline (run in .venv-cv).

  .venv-cv/Scripts/python scripts/render_cv_demo.py --seq MVI_40772 [--model yolo11s] [--halt 0.5]
Draws the camera zone (lanes, stop line), every tracked vehicle (red = halted, with id and speed) and a
side panel with the LaneObservation each lane reports every 5 s (the numbers the RL agent would get).
Output: <results>/video/<seq>_<model>.mp4 and a still frame <results>/video/<seq>_<model>.jpg.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from src.vision.geometry import load_zones, road_to_image  # noqa: E402
from src.vision.observer import ObserverCfg, observe_zone  # noqa: E402
from src.vision.tracks import add_road, add_speed, load_tracks  # noqa: E402

PANEL_W = 380
WHITE, GREY, RED, GREEN, CYAN, MAGENTA = (255, 255, 255), (170, 170, 170), (60, 60, 235), (90, 200, 90), (230, 200, 40), (220, 80, 220)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_zone(img: np.ndarray, zone) -> None:
    W, L = zone.width_m, zone.length_m

    def seg(a, b, c, w):
        p = road_to_image(zone, np.array([a, b], float)).astype(int)
        cv2.line(img, tuple(p[0]), tuple(p[1]), c, w, cv2.LINE_AA)
    for k in range(zone.lanes + 1):
        seg((W * k / zone.lanes, 0), (W * k / zone.lanes, L), MAGENTA, 2 if k in (0, zone.lanes) else 1)
    seg((0, 0), (W, 0), RED, 3)
    seg((0, L), (W, L), CYAN, 2)
    for i in range(zone.lanes):
        p = road_to_image(zone, np.array([[W * (i + 0.5) / zone.lanes, L * 0.04]])).astype(int)[0]
        cv2.putText(img, f"L{i}", (int(p[0]) - 10, int(p[1]) - 4), FONT, 0.5, MAGENTA, 1, cv2.LINE_AA)


def panel(h: int, obs_rows: pd.DataFrame, t: float, header: list[str]) -> np.ndarray:
    p = np.full((h, PANEL_W, 3), 28, np.uint8)
    y = 26
    for line in header:
        cv2.putText(p, line, (12, y), FONT, 0.52, WHITE, 1, cv2.LINE_AA)
        y += 22
    y += 6
    cv2.putText(p, f"LaneObservation @ t = {t:5.1f} s", (12, y), FONT, 0.55, CYAN, 1, cv2.LINE_AA)
    y += 24
    cols = ["lane", "count", "queue", "speed", "in", "out", "conf"]
    xs = [12, 62, 122, 182, 252, 292, 332]
    for x, c in zip(xs, cols):
        cv2.putText(p, c, (x, y), FONT, 0.45, GREY, 1, cv2.LINE_AA)
    y += 20
    for r in obs_rows.itertuples():
        sp = "-" if pd.isna(r.mean_speed) else f"{r.mean_speed * 3.6:.0f}"
        vals = [f"L{r.lane}", r.vehicle_count, r.queue_length, sp, r.flow_in, r.flow_out, f"{r.confidence:.2f}"]
        for x, v in zip(xs, vals):
            cv2.putText(p, str(v), (x, y), FONT, 0.5, WHITE, 1, cv2.LINE_AA)
        y += 22
    y += 10
    for line in ["speed in km/h; in / out = vehicles entering the", "zone / crossing the stop line in the last 5 s",
                 "red box = halted (speed < CV halt threshold)", "flags need the signal state: not in this video"]:
        cv2.putText(p, line, (12, y), FONT, 0.42, GREY, 1, cv2.LINE_AA)
        y += 18
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase6.yaml")
    ap.add_argument("--seq", default="MVI_40772")
    ap.add_argument("--model")
    ap.add_argument("--halt", type=float)
    ap.add_argument("--max-frames", type=int, default=0)
    a = ap.parse_args()
    cfg = yaml.safe_load((REPO / a.config).read_text(encoding="utf-8"))
    res = REPO / cfg["results_dir"]
    sel = json.loads((res / "selection.json").read_text(encoding="utf-8")) if (res / "selection.json").exists() else {}
    model = a.model or sel["model"]
    halt = a.halt if a.halt is not None else sel.get("halt_speed_mps", 0.5)
    d, ob = cfg["data"], cfg["observer"]
    fps = d["fps"]
    zone = load_zones(REPO / cfg["zones"])[a.seq][0]
    tr = add_speed(add_road(load_tracks(res / "tracks" / model / f"{a.seq}.parquet"), zone), fps, ob["speed_window_s"])
    ocfg = ObserverCfg(fps=fps, interval_s=ob["interval_s"], entry_band_m=ob["entry_band_m"], halt_speed_mps=halt)
    obs = observe_zone(tr, zone, ocfg, stride_s=ob["interval_s"])
    frames = sorted((REPO / d["root"] / a.seq / "img").glob("img*.jpg"))
    if a.max_frames:
        frames = frames[: a.max_frames]
    out_dir = res / "video"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{a.seq}_{model}.mp4"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (d["width"] + PANEL_W, d["height"]))
    by_frame = dict(tuple(tr.groupby("frame")))
    header = [f"UA-DETRAC {a.seq} ({cfg['conditions'][a.seq]})", f"{model} + ByteTrack (COCO weights)",
              "zone: lanes L0..; red line = stop line"]
    last = obs.iloc[0:0]
    f0 = int(tr.frame.min())
    still = None
    for fp in frames:
        f = int(fp.stem[3:])
        img = cv2.imread(str(fp))
        draw_zone(img, zone)
        g = by_frame.get(f)
        if g is not None:
            for r in g.itertuples():
                halted = (r.speed < halt) if not pd.isna(r.speed) else False
                col = RED if halted else (GREEN if r.in_zone else GREY)
                cv2.rectangle(img, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), col, 2 if r.in_zone else 1)
                if r.in_zone:
                    lab = f"{r.track_id}" + ("" if pd.isna(r.speed) else f" {r.speed * 3.6:.0f}km/h")
                    cv2.putText(img, lab, (int(r.x1), max(12, int(r.y1) - 4)), FONT, 0.42, col, 1, cv2.LINE_AA)
        cur = obs[obs.frame == f]
        if len(cur):
            last = cur
        t = (f - f0) / fps
        frame = np.hstack([img, panel(d["height"], last, float(last.t_s.iloc[0]) if len(last) else 0.0, header)])
        cv2.putText(frame, f"t = {t:5.1f} s", (12, d["height"] - 12), FONT, 0.6, WHITE, 2, cv2.LINE_AA)
        vw.write(frame)
        if still is None and len(last) and last.queue_length.sum() >= 3:
            still = frame.copy()
    vw.release()
    cv2.imwrite(str(out_dir / f"{a.seq}_{model}.jpg"), still if still is not None else frame)
    print(path)


if __name__ == "__main__":
    main()
