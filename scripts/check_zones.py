"""Draw every camera zone on a middle frame of its sequence (lane splits, 5 m marks, labelled boxes).

  .venv-cv/Scripts/python scripts/check_zones.py [--config configs/phase6.yaml] [--seqs MVI_...]
Output: <results>/zones/<seq>.jpg. Used to check the hand-drawn zones in configs/phase6_zones.yaml.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from src.vision.geometry import load_zones, road_to_image  # noqa: E402
from src.vision.tracks import read_yolo_labels  # noqa: E402


def draw(img: np.ndarray, zone, color) -> None:
    def line(a, b, c, w=1):
        p = road_to_image(zone, np.array([a, b], float)).astype(int)
        cv2.line(img, tuple(p[0]), tuple(p[1]), c, w, cv2.LINE_AA)
    W, L = zone.width_m, zone.length_m
    for k in range(zone.lanes + 1):
        line((W * k / zone.lanes, 0), (W * k / zone.lanes, L), color, 2 if k in (0, zone.lanes) else 1)
    for y in np.arange(5, L, 5):
        line((0, y), (W, y), (200, 200, 200))
    line((0, 0), (W, 0), (0, 0, 255), 3)                          # stop line / exit edge
    line((0, L), (W, L), (255, 128, 0), 2)                        # entry edge
    p = road_to_image(zone, np.array([[W / 2, -2.0]])).astype(int)[0]
    cv2.putText(img, zone.name, (int(p[0]) - 40, int(min(max(p[1], 15), 530))), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase6.yaml")
    ap.add_argument("--seqs", nargs="*")
    a = ap.parse_args()
    cfg = yaml.safe_load((REPO / a.config).read_text(encoding="utf-8"))
    zones = load_zones(REPO / cfg["zones"])
    out = REPO / cfg["results_dir"] / "zones"
    out.mkdir(parents=True, exist_ok=True)
    d = cfg["data"]
    for seq in a.seqs or zones:
        folder = REPO / d["root"] / seq
        if not (folder / "done.json").exists():
            continue
        gt = read_yolo_labels(folder / "labels", d["width"], d["height"], cfg["ground_truth"]["classes"])
        frames = sorted(gt.frame.unique())
        f = frames[len(frames) // 2]
        img = cv2.imread(str(folder / "img" / f"img{f:05d}.jpg"))
        for r in gt[gt.frame == f].itertuples():
            cv2.rectangle(img, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), (0, 255, 0), 1)
        for z in zones[seq]:
            draw(img, z, (255, 0, 255))
        cv2.imwrite(str(out / f"{seq}.jpg"), img)
        print(out / f"{seq}.jpg")


if __name__ == "__main__":
    main()
