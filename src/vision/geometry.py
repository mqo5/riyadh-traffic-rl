"""Camera zone geometry: image pixels -> road coordinates in metres.

A zone is a lane-aligned quadrilateral on the road, given by 4 image points in this order:
  exit_left, exit_right, entry_right, entry_left
The exit edge is the stop line (vehicles leave the zone there, flow_out); the entry edge is the far
end of the camera zone (flow_in). With the zone's real width and length, a homography maps every
pixel to road coordinates (x across the road from the exit_left side, y = distance to the stop line),
so distances and speeds are in metres and m/s like in SUMO. Lanes split the width equally.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """3x3 H with dst ~ H @ src for 4 point pairs (direct linear transform)."""
    a = []
    for (x, y), (u, v) in zip(src, dst):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    _, _, vt = np.linalg.svd(np.asarray(a, float))
    h = vt[-1].reshape(3, 3)
    return h / h[2, 2]


def apply_h(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.c_[np.asarray(pts, float).reshape(-1, 2), np.ones(len(np.asarray(pts).reshape(-1, 2)))] @ h.T
    return p[:, :2] / p[:, 2:3]


@dataclass(frozen=True)
class Zone:
    name: str                         # e.g. "MVI_40712/in"
    approach: str                     # approach label used in LaneObservation ids
    image_points: tuple[tuple[float, float], ...]   # exit_left, exit_right, entry_right, entry_left (px)
    width_m: float
    length_m: float
    lanes: int

    def __post_init__(self) -> None:
        if len(self.image_points) != 4:
            raise ValueError(f"{self.name}: a zone needs 4 image points")
        if self.width_m <= 0 or self.length_m <= 0 or self.lanes < 1:
            raise ValueError(f"{self.name}: bad zone size")

    @property
    def H(self) -> np.ndarray:
        w, l = self.width_m, self.length_m
        return homography(np.asarray(self.image_points, float), np.array([[0, 0], [w, 0], [w, l], [0, l]], float))

    def to_road(self, px: np.ndarray) -> np.ndarray:
        """(n, 2) pixel points -> (n, 2) road points (x across, y = distance to the stop line)."""
        return apply_h(self.H, px)

    def inside(self, road: np.ndarray) -> np.ndarray:
        road = np.asarray(road, float).reshape(-1, 2)
        return (road[:, 0] >= 0) & (road[:, 0] <= self.width_m) & (road[:, 1] >= 0) & (road[:, 1] <= self.length_m)

    def lane_of(self, road: np.ndarray) -> np.ndarray:
        """Lane index 0..lanes-1 from the exit_left side (clipped)."""
        x = np.asarray(road, float).reshape(-1, 2)[:, 0]
        return np.clip((x / self.width_m * self.lanes).astype(int), 0, self.lanes - 1)

    def lane_ids(self) -> list[str]:
        return [f"{self.approach}_{i}" for i in range(self.lanes)]


def ground_point(boxes: np.ndarray) -> np.ndarray:
    """Bottom-centre of (n, 4) x1, y1, x2, y2 boxes: where the vehicle touches the road."""
    b = np.asarray(boxes, float).reshape(-1, 4)
    return np.c_[(b[:, 0] + b[:, 2]) / 2, b[:, 3]]


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between (n, 4) and (m, 4) x1, y1, x2, y2 boxes."""
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def covered_share(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Share of each box in a covered by each box in b: (n, m)."""
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    return inter / np.maximum(area_a[:, None], 1e-9)


def load_zones(path) -> dict[str, list[Zone]]:
    """configs/phase6_zones.yaml -> {sequence: [Zone, ...]}."""
    import yaml
    from pathlib import Path
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["zones"]
    return {seq: [Zone(name=f"{seq}/{z['name']}", approach=z["name"],
                       image_points=tuple(tuple(map(float, p)) for p in z["points"]),
                       width_m=float(z["width_m"]), length_m=float(z["length_m"]), lanes=int(z["lanes"]))
                  for z in zs] for seq, zs in raw.items()}


def road_to_image(zone: Zone, road: np.ndarray) -> np.ndarray:
    """Inverse mapping: road points (m) -> pixels."""
    return apply_h(np.linalg.inv(zone.H), road)
