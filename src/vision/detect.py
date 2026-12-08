"""YOLO detection + ByteTrack tracking over a folder of frames (runs in the .venv-cv environment).

Ultralytics (AGPL-3.0) provides the COCO-pretrained detectors and ByteTrack. COCO classes are mapped to
the project's vehicle classes; two-wheelers are left out (UA-DETRAC does not annotate them, and the
SUMO scenario has none). Non-maximum suppression is class-agnostic: with per-class NMS a van or
pickup often got both a 'car' and a 'truck' box, i.e. two tracks for one vehicle.
Output: a track table (src/vision/tracks.py columns).
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

COCO_TO_CLS = {2: "car", 5: "bus", 7: "other"}       # car, bus, truck


def run_sequence(weights: str | Path, frames: Path, tracker_cfg: Path, imgsz: int, conf: float,
                 device: str | int = 0) -> tuple[pd.DataFrame, dict]:
    """Detect and track every frame of a sequence; returns (tracks, timing)."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    files = sorted(Path(frames).glob("img*.jpg"))
    rows = []
    t0 = time.perf_counter()
    for f in files:                                   # one frame at a time, like a live video stream
        res = model.track(source=str(f), persist=True, tracker=str(tracker_cfg), imgsz=imgsz, conf=conf,
                          classes=list(COCO_TO_CLS), agnostic_nms=True, device=device, verbose=False)[0]
        frame = int(f.stem[3:])
        b = res.boxes
        if b is None or b.id is None:
            continue
        xyxy = b.xyxy.cpu().numpy()
        for (x1, y1, x2, y2), tid, c, s in zip(xyxy, b.id.cpu().numpy().astype(int), b.cls.cpu().numpy().astype(int),
                                               b.conf.cpu().numpy()):
            rows.append((frame, int(tid), COCO_TO_CLS.get(int(c), "other"), float(s), float(x1), float(y1),
                         float(x2), float(y2)))
    dt = time.perf_counter() - t0
    df = pd.DataFrame(rows, columns=["frame", "track_id", "cls", "conf", "x1", "y1", "x2", "y2"])
    return df, {"frames": len(files), "seconds": dt, "fps": len(files) / dt if dt > 0 else float("nan")}
