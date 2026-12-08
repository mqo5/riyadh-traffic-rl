"""Phase 6 vision code that runs without the detector: geometry, GT linking, observer, calibration."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.observation.base import LaneObservation
from src.vision.calibrate import fit_detection, match_events, match_frames, occlusion_hidden
from src.vision.geometry import Zone, iou_matrix, load_zones, road_to_image
from src.vision.observer import ObserverCfg, VideoObservationSource, observe_zone
from src.vision.tracks import add_road, add_speed, link_tracks

FPS = 25
# a straight 2-lane road seen from above: 1 px = 0.1 m, stop line at y = 500 px, zone 40 m long
ZONE = Zone("t/in", "in", ((100, 500), (170, 500), (170, 100), (100, 100)), width_m=7.0, length_m=40.0, lanes=2)


def box_at(x_m: float, y_m: float) -> tuple[float, float, float, float]:
    """Box whose ground point (bottom centre) is at road (x, y) in ZONE."""
    px, py = 100 + x_m * 10, 500 - y_m * 10
    return px - 9, py - 40, px + 9, py


def test_zone_maps_corners_and_lanes():
    road = ZONE.to_road(np.array(ZONE.image_points))
    assert np.allclose(road, [[0, 0], [7, 0], [7, 40], [0, 40]], atol=1e-6)
    assert np.allclose(road_to_image(ZONE, road), ZONE.image_points, atol=1e-6)
    pts = ZONE.to_road(np.array([[110, 300], [160, 300], [110, 520]]))
    assert ZONE.inside(pts).tolist() == [True, True, False]
    assert ZONE.lane_of(pts[:2]).tolist() == [0, 1]
    assert ZONE.lane_ids() == ["in_0", "in_1"]


def test_load_zones_yaml(tmp_path):
    p = tmp_path / "z.yaml"
    p.write_text("zones:\n  S1:\n    - {name: in, points: [[0, 0], [10, 0], [10, 10], [0, 10]], lanes: 2, "
                 "width_m: 7, length_m: 20}\n", encoding="utf-8")
    z = load_zones(p)["S1"][0]
    assert z.name == "S1/in" and z.lanes == 2 and z.length_m == 20


def test_iou_matrix():
    a = np.array([[0, 0, 10, 10]])
    assert iou_matrix(a, np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])).round(3).tolist() == \
        [[1.0, 0.333, 0.0]]


def synthetic_gt(rng: np.random.Generator, drop: float = 0.0) -> pd.DataFrame:
    """Three vehicles: two driving through the zone in lane 1 (6 s apart), one parked in lane 0."""
    rows = []
    for f in range(1, 501):
        t = (f - 1) / FPS
        cars = [(1, 5.25, 45 - 8 * t), (2, 5.25, 45 - 8 * (t - 6)), (3, 1.75, 20.0)]
        for vid, x, y in cars:
            if -6 < y < 48 and rng.random() >= drop:
                rows.append((f, vid, "car", 1.0, *box_at(x, y)))
    return pd.DataFrame(rows, columns=["frame", "vid", "cls", "conf", "x1", "y1", "x2", "y2"])


def test_link_tracks_recovers_identities_with_gaps():
    gt = synthetic_gt(np.random.default_rng(0), drop=0.1)
    linked = link_tracks(gt.drop(columns="vid"))
    m = linked.merge(gt, on=["frame", "x1", "y1", "x2", "y2"])
    # every rebuilt track belongs to exactly one vehicle and each vehicle has one track
    assert m.groupby("track_id").vid.nunique().max() == 1
    assert m.groupby("vid").track_id.nunique().max() == 1


def prepared(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns={"vid": "track_id"}) if "vid" in df else df
    return add_speed(add_road(df, ZONE), FPS)


def test_speed_and_observations_on_synthetic_tracks():
    tr = prepared(synthetic_gt(np.random.default_rng(1)))
    moving = tr[(tr.track_id == 1) & tr.speed.notna()]
    assert np.allclose(moving.speed, 8.0, atol=1e-6)
    cfg = ObserverCfg(fps=FPS, interval_s=5.0)
    obs = observe_zone(tr, ZONE, cfg, stride_s=5.0)
    assert set(obs.lane) == {0, 1}
    assert (obs.queue_length <= obs.vehicle_count).all()
    lane0 = obs[obs.lane == 0]
    assert lane0.queue_length.min() >= 1              # the parked car is always queued in lane 0
    assert lane0.flow_out.sum() == 0 and obs[obs.lane == 1].flow_out.sum() == 2
    assert obs.flow_in.sum() == 2      # the parked car is in the zone from frame 1, before any flow window
    assert not obs.lane_blocked.any() and not obs.stopped_vehicle.any()   # no signal info -> no flags


def test_flags_follow_the_camera_rules_when_the_signal_is_known():
    rows = []
    for f in range(1, 40 * FPS + 1):                  # one car stalled 15 m before the stop line, 40 s
        rows.append((f, 7, "car", 0.9, *box_at(1.75, 15.0)))
    tr = prepared(pd.DataFrame(rows, columns=["frame", "track_id", "cls", "conf", "x1", "y1", "x2", "y2"]))
    cfg = ObserverCfg(fps=FPS, interval_s=5.0)
    obs = observe_zone(tr, ZONE, cfg, stride_s=1.0, green=lambda lane, t: True)
    lane0 = obs[obs.lane == 0].set_index("t_s")
    assert not lane0.loc[10.0, "stopped_vehicle"] and lane0.loc[25.0, "stopped_vehicle"]
    assert not lane0.loc[10.0, "lane_blocked"] and lane0.loc[20.0, "lane_blocked"]
    red = observe_zone(tr, ZONE, cfg, stride_s=1.0, green=lambda lane, t: False)
    assert not red.stopped_vehicle.any() and not red.lane_blocked.any()


def test_video_source_serves_frozen_format():
    tr = prepared(synthetic_gt(np.random.default_rng(2)))
    obs = observe_zone(tr, ZONE, ObserverCfg(fps=FPS), stride_s=5.0)
    src = VideoObservationSource(obs, latency_s=1.0)
    assert src.lane_ids() == ["in_0", "in_1"]
    first = src.observe(5.5)                          # first capture at 5 s, delivered at 6 s
    assert not first.valid and first.lanes["in_0"] == LaneObservation.missing("in_0", "in", 0)
    later = src.observe(11.0)
    assert later.valid and later.time_s == 10.0 and later.age_s == pytest.approx(1.0)
    assert all(isinstance(v, LaneObservation) for v in later.lanes.values())


def test_matching_and_detection_fit():
    tr = prepared(synthetic_gt(np.random.default_rng(3)))
    gm, pm = match_frames(tr, tr.copy())
    assert (gm.match >= 0).all() and (pm.match >= 0).all()
    rng = np.random.default_rng(4)
    d = rng.uniform(0, 100, 20000)
    det = pd.DataFrame({"dist_m": d, "behind_large": False, "detected": rng.random(len(d)) < 0.95 - 0.002 * d})
    fit = fit_detection(det, 100.0)
    assert fit["p_near"] == pytest.approx(0.95, abs=0.02) and fit["p_far"] == pytest.approx(0.75, abs=0.02)
    occ = pd.DataFrame({"dist_m": d[:5000], "behind_large": True,
                        "detected": rng.random(5000) < 0.5 * (0.95 - 0.002 * d[:5000])})
    assert occlusion_hidden(occ, fit, 100.0)["p_hidden"] == pytest.approx(0.5, abs=0.05)


def test_event_matching():
    true = pd.DataFrame({"frame": [100, 200, 300], "lane": [0, 1, 0]})
    pred = pd.DataFrame({"frame": [102, 199, 330, 400], "lane": [0, 0, 0, 1]})
    r = match_events(true, pred, tol_frames=25)
    assert r["matched"] == 2 and r["same_lane"] == 1 and r["phantom"] == 2 and r["recall"] == pytest.approx(2 / 3)


def test_id_switch_inside_the_zone_is_not_a_new_entry():
    rows = []
    for f in range(1, 18 * FPS):                      # one car from 45 m past the stop line at 4 m/s
        y = 45 - 4 * (f - 1) / FPS
        tid = 1 if y > 20 else 2                      # the tracker switches its id at 20 m
        if y > -20:
            rows.append((f, tid, "car", 0.9, *box_at(1.75, y)))
    tr = prepared(pd.DataFrame(rows, columns=["frame", "track_id", "cls", "conf", "x1", "y1", "x2", "y2"]))
    obs = observe_zone(tr, ZONE, ObserverCfg(fps=FPS), stride_s=5.0)
    assert obs.flow_in.sum() == 1 and obs.flow_out.sum() == 1
