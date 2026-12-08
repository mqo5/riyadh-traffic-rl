"""Track tables: per-frame boxes with track ids, from the CV pipeline or rebuilt from ground truth.

Columns: frame (1-based), track_id, cls, conf, x1, y1, x2, y2 (pixels).
The Zenodo copy of UA-DETRAC has boxes per frame but no track ids, so ground-truth tracks are rebuilt
by linking each frame's boxes to the previous ones (Hungarian matching on IoU, short gaps allowed).
At 25 fps a vehicle's box moves only a few pixels between frames, so this linking is near exact;
tests/vision/test_tracks.py checks it on synthetic tracks.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from src.vision.geometry import Zone, ground_point, iou_matrix

COLUMNS = ["frame", "track_id", "cls", "conf", "x1", "y1", "x2", "y2"]


def read_yolo_labels(folder: Path, width: int, height: int, classes: dict[int, str]) -> pd.DataFrame:
    """All imgNNNNN.txt files of a sequence -> boxes (no track ids yet). Frames without a file have no boxes."""
    rows = []
    for p in sorted(Path(folder).glob("img*.txt")):
        frame = int(p.stem[3:])
        for line in p.read_text(encoding="utf-8").split("\n"):
            parts = line.split()
            if len(parts) != 5:
                continue
            c, cx, cy, w, h = int(parts[0]), *map(float, parts[1:])
            rows.append((frame, classes.get(c, "other"), (cx - w / 2) * width, (cy - h / 2) * height,
                         (cx + w / 2) * width, (cy + h / 2) * height))
    df = pd.DataFrame(rows, columns=["frame", "cls", "x1", "y1", "x2", "y2"])
    df["conf"] = 1.0
    return df


def link_tracks(boxes: pd.DataFrame, iou_min: float = 0.3, max_gap: int = 5) -> pd.DataFrame:
    """Give every box a track id by frame-to-frame IoU matching (ground-truth boxes only)."""
    boxes = boxes.sort_values(["frame", "x1", "y1"]).reset_index(drop=True)
    ids = np.full(len(boxes), -1, int)
    active: dict[int, tuple[int, np.ndarray]] = {}       # track id -> (last frame, last box)
    next_id = 1
    for frame, idx in boxes.groupby("frame").indices.items():
        cur = boxes.loc[idx, ["x1", "y1", "x2", "y2"]].to_numpy()
        live = [(tid, f, b) for tid, (f, b) in active.items() if frame - f <= max_gap]
        assigned = np.full(len(idx), -1, int)
        if live and len(cur):
            iou = iou_matrix(np.array([b for _, _, b in live]), cur)
            r, c = linear_sum_assignment(-iou)
            for i, j in zip(r, c):
                if iou[i, j] >= iou_min:
                    assigned[j] = live[i][0]
        for j, k in enumerate(idx):
            if assigned[j] < 0:
                assigned[j] = next_id
                next_id += 1
            ids[k] = assigned[j]
            active[assigned[j]] = (frame, cur[j])
        active = {t: v for t, v in active.items() if frame - v[0] <= max_gap}
    out = boxes.copy()
    out["track_id"] = ids
    return out[COLUMNS]


def add_road(tracks: pd.DataFrame, zone: Zone) -> pd.DataFrame:
    """Road coordinates of each box's ground point in this zone: rx (across), ry (to the stop line)."""
    out = tracks.copy()
    road = zone.to_road(ground_point(out[["x1", "y1", "x2", "y2"]].to_numpy()))
    out["rx"], out["ry"] = road[:, 0], road[:, 1]
    out["in_zone"] = zone.inside(road)
    out["lane"] = zone.lane_of(road)
    return out


def add_speed(tracks: pd.DataFrame, fps: float, window_s: float = 1.0, min_span_s: float = 0.4) -> pd.DataFrame:
    """Speed (m/s) of each track at each frame from its road displacement over the last window_s.

    Uses the earliest point of the track within the window; NaN while the track is younger than min_span_s.
    """
    out = tracks.sort_values(["track_id", "frame"]).copy()
    speed = np.full(len(out), np.nan)
    w = window_s * fps
    for _, idx in out.groupby("track_id").indices.items():
        f = out["frame"].to_numpy()[idx]
        x = out["rx"].to_numpy()[idx]
        y = out["ry"].to_numpy()[idx]
        j = np.searchsorted(f, f - w, side="left")      # first frame within the window
        span = (f - f[j]) / fps
        ok = span >= min_span_s
        d = np.hypot(x - x[j], y - y[j])
        s = np.where(ok, d / np.maximum(span, 1e-9), np.nan)
        speed[idx] = s
    out["speed"] = speed
    return out.sort_values(["frame", "track_id"]).reset_index(drop=True)


def save_tracks(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df[COLUMNS].to_parquet(path, index=False)


def load_tracks(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)
