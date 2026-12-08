"""Statistical tests of the camera noise model on synthetic ground truth (no SUMO)."""
from datetime import date

import numpy as np
import pytest

from src.demand.calendar import day_info
from src.observation.noise import CameraCondition, CameraNoiseModel, sample_conditions
from src.observation.sim_truth import LaneTruth, TruthVehicle
from tests.conftest import with_updates

APPROACHES = ["N", "E", "S", "W"]


def veh(i, dist, speed=0.0, vtype="passenger", length=4.8, halted=0.0):
    return TruthVehicle(f"v{i}", dist, length, speed, halted, vtype)


def truth(t=0.0, vehicles=(), lane_id="N_in_0", approach="N", idx=0, flow_in=0, flow_out=0,
          blocked=False, stopped=False):
    return LaneTruth(lane_id, approach, idx, t, True, 30.0, tuple(vehicles), flow_in, flow_out,
                     stopped, blocked, 0.1)


def perfect_cfg(obs_cfg, **noise):
    """All error sources off, noise model still enabled."""
    base = {"detection": {"p_near": 1.0, "p_far": 1.0}, "occlusion": {"p_hidden_behind_large": 0.0},
            "false_positives_per_obs": 0.0, "speed_rel_sd": 0.0, "flow_false_per_obs": 0.0,
            "frame_dropout_prob": 0.0, "confidence_sd": 0.0,
            "flags": {"miss_prob": 0.0, "false_alarm_per_lane_hour": 0.0}}
    for k, v in noise.items():
        if isinstance(v, dict):
            base.setdefault(k, {}).update(v)
        else:
            base[k] = v
    return with_updates(obs_cfg, noise=base)


def model(cfg, conditions=(), seed=0):
    return CameraNoiseModel(cfg, list(conditions), np.random.default_rng(seed))


def lane_obs(m, lt, received=None):
    return m.apply({lt.lane_id: lt}, received_s=lt.time_s + 1 if received is None else received).lanes[lt.lane_id]


QUEUE = [veh(i, 3 + 7 * i, speed=0.0 if i < 4 else 8.0) for i in range(8)]


def test_disabled_noise_returns_truth(obs_cfg):
    cfg = with_updates(obs_cfg, noise={"enabled": False})
    lt = truth(vehicles=QUEUE, flow_in=3, flow_out=2, blocked=True)
    assert lane_obs(model(cfg), lt) == lt.perfect()


def test_zero_error_noise_matches_truth(obs_cfg):
    cfg = perfect_cfg(obs_cfg)
    lt = truth(vehicles=QUEUE, flow_in=3, flow_out=2, stopped=True)
    lo, p = lane_obs(model(cfg), lt), lt.perfect()
    assert (lo.vehicle_count, lo.queue_length, lo.flow_in, lo.flow_out) == (8, 4, 3, 2)
    assert lo.mean_speed == pytest.approx(p.mean_speed)
    assert lo.stopped_vehicle and not lo.lane_blocked
    assert lo.confidence == pytest.approx(1.0)


@pytest.mark.parametrize("dist,key", [(0.0, "p_near"), (100.0, "p_far")])
def test_detection_probability_by_distance(obs_cfg, dist, key):
    cfg = perfect_cfg(obs_cfg, detection={"p_near": 0.95, "p_far": 0.80})
    m = model(cfg)
    lt = truth(vehicles=[veh(i, dist) for i in range(50)])
    seen = np.mean([lane_obs(m, lt).vehicle_count for _ in range(400)]) / 50
    assert seen == pytest.approx({"p_near": 0.95, "p_far": 0.80}[key], abs=0.01)


def test_occlusion_behind_large_vehicle(obs_cfg):
    cfg = perfect_cfg(obs_cfg, occlusion={"p_hidden_behind_large": 0.4, "max_gap_m": 10.0})
    m = model(cfg)
    lt = truth(vehicles=[veh(0, 5, vtype="bus", length=12.0), veh(1, 20)])  # 15 m behind a 12 m bus
    far = truth(vehicles=[veh(0, 5, vtype="bus", length=12.0), veh(1, 40)])  # gap too large
    hidden = 1 - np.mean([lane_obs(m, lt).vehicle_count - 1 for _ in range(4000)])
    assert hidden == pytest.approx(0.4, abs=0.03)
    assert all(lane_obs(m, far).vehicle_count == 2 for _ in range(200))


def test_false_positives(obs_cfg):
    cfg = perfect_cfg(obs_cfg, false_positives_per_obs=0.3)
    m = model(cfg)
    counts = [lane_obs(m, truth()).vehicle_count for _ in range(5000)]
    assert np.mean(counts) == pytest.approx(0.3, abs=0.03)
    for _ in range(500):
        lo = lane_obs(m, truth())
        assert lo.queue_length <= lo.vehicle_count
        assert lo.mean_speed is None  # phantoms have no speed track


def test_flow_thinning(obs_cfg):
    cfg = perfect_cfg(obs_cfg, detection={"p_near": 0.97, "p_far": 0.8})
    m = model(cfg)
    obs = [lane_obs(m, truth(flow_in=10, flow_out=10)) for _ in range(2000)]
    assert np.mean([o.flow_in for o in obs]) / 10 == pytest.approx(0.8, abs=0.01)
    assert np.mean([o.flow_out for o in obs]) / 10 == pytest.approx(0.97, abs=0.01)


def test_measured_flow_recall_and_phantoms_per_vehicle(obs_cfg):
    """Phase 6 options: flow recall set directly, phantom events proportional to true flow."""
    cfg = perfect_cfg(obs_cfg, detection={"p_near": 0.97, "p_far": 0.8}, flow_in_recall=0.9, flow_out_recall=0.95,
                      flow_in_phantom_per_vehicle=0.2, flow_out_phantom_per_vehicle=0.05)
    m = model(cfg)
    obs = [lane_obs(m, truth(flow_in=10, flow_out=10)) for _ in range(3000)]
    assert np.mean([o.flow_in for o in obs]) / 10 == pytest.approx(0.9 + 0.2, abs=0.015)
    assert np.mean([o.flow_out for o in obs]) / 10 == pytest.approx(0.95 + 0.05, abs=0.015)
    empty = [lane_obs(m, truth()) for _ in range(500)]
    assert all(o.flow_in == 0 and o.flow_out == 0 for o in empty)   # no phantoms without traffic


def test_speed_error(obs_cfg):
    cfg = perfect_cfg(obs_cfg, speed_rel_sd=0.1)
    m = model(cfg)
    speeds = [lane_obs(m, truth(vehicles=[veh(0, 10, speed=10.0)])).mean_speed for _ in range(4000)]
    assert np.mean(speeds) == pytest.approx(10.0, abs=0.05)
    assert np.std(speeds) == pytest.approx(1.0, abs=0.05)


def test_frame_dropout_rate(obs_cfg):
    cfg = perfect_cfg(obs_cfg, frame_dropout_prob=0.05)
    m = model(cfg)
    valid = [lane_obs(m, truth(vehicles=QUEUE)).valid for _ in range(6000)]
    assert 1 - np.mean(valid) == pytest.approx(0.05, abs=0.01)


def test_outage_and_degradation(obs_cfg):
    cfg = perfect_cfg(obs_cfg)
    conds = [CameraCondition("outage", ("N",), 100, 200, 0.0), CameraCondition("dust", tuple(APPROACHES), 300, 400, 0.5)]
    m = model(cfg, conds)
    both = {"N_in_0": truth(150, QUEUE), "E_in_0": truth(150, QUEUE, lane_id="E_in_0", approach="E")}
    obs = m.apply(both, 151)
    assert not obs.lanes["N_in_0"].valid and obs.lanes["N_in_0"].confidence == 0.0
    assert obs.lanes["E_in_0"].valid  # outage only hits the N camera
    assert lane_obs(m, truth(250, QUEUE)).valid  # outage over
    assert m.detection_factor(350, "W") == 0.5 and m.detection_factor(450, "W") == 1.0
    dusty = [lane_obs(m, truth(350, [veh(i, 0) for i in range(20)])) for _ in range(300)]
    assert np.mean([o.vehicle_count for o in dusty]) / 20 == pytest.approx(0.5, abs=0.03)
    assert all(o.confidence == pytest.approx(0.5) for o in dusty)  # confidence reflects image quality


def test_flag_episode_miss_rate(obs_cfg):
    cfg = perfect_cfg(obs_cfg, flags={"miss_prob": 0.3})
    m = model(cfg)
    reported_episodes = []
    t = 0.0
    for _ in range(2000):
        ep = []
        for _k in range(4):  # flag true for 4 observations, then false
            t += 5
            ep.append(lane_obs(m, truth(t, QUEUE, blocked=True)).lane_blocked)
        t += 5
        assert not lane_obs(m, truth(t, QUEUE)).lane_blocked
        assert len(set(ep)) == 1  # a missed episode stays missed for its whole duration
        reported_episodes.append(ep[0])
    assert 1 - np.mean(reported_episodes) == pytest.approx(0.3, abs=0.03)


def test_false_alarm_rate(obs_cfg):
    rate = 2.0  # per lane-hour
    cfg = perfect_cfg(obs_cfg, flags={"false_alarm_per_lane_hour": rate, "false_alarm_duration_s": [10, 10]})
    m = model(cfg)
    edges, prev = 0, False
    n = 200_000
    for k in range(n):
        lo = lane_obs(m, truth(5.0 * k, QUEUE))
        edges += lo.stopped_vehicle and not prev
        prev = lo.stopped_vehicle
    hours = n * 5 / 3600
    assert edges / hours == pytest.approx(rate, rel=0.15)


def test_deterministic(obs_cfg):
    lt = truth(vehicles=QUEUE, flow_in=4, flow_out=3)
    a = [lane_obs(model(obs_cfg, seed=7), lt) for _ in range(1)]
    b = [lane_obs(model(obs_cfg, seed=7), lt) for _ in range(1)]
    assert a == b


def test_invariants_with_default_noise(obs_cfg):
    m = model(obs_cfg, [CameraCondition("dust", tuple(APPROACHES), 0, 1e9, 0.5)])
    for k in range(3000):
        lo = lane_obs(m, truth(5.0 * k, QUEUE, flow_in=2, flow_out=2))
        if lo.valid:
            assert 0 <= lo.queue_length <= lo.vehicle_count
            assert 0.0 <= lo.confidence <= 1.0


def test_sample_conditions(obs_cfg, demand_cfg):
    info = day_info(date(2026, 1, 5), demand_cfg)
    a = sample_conditions(info, obs_cfg, APPROACHES, seed=1)
    assert a == sample_conditions(info, obs_cfg, APPROACHES, seed=1)
    busy = with_updates(obs_cfg, conditions={"outages": {"rate_per_day": 3.0}, "dust": {"rate_per_day": 1.0},
                                             "glare": {"prob_per_event": 1.0}})
    days = [day_info(date(2026, 1, d), demand_cfg) for d in range(4, 32)]
    allc = [c for i, d in enumerate(days) for c in sample_conditions(d, busy, APPROACHES, seed=i)]
    outages = [c for c in allc if c.kind == "outage"]
    assert len(outages) / len(days) == pytest.approx(3.0, abs=0.7)
    assert all(len(c.approaches) == 1 and c.detection_factor == 0 for c in outages)
    assert all(len(c.approaches) == 4 for c in allc if c.kind == "dust")
    glare = [c for c in allc if c.kind == "glare"]
    assert len(glare) == 2 * len(days)
    for d, i in zip(days, range(len(days))):
        g = [c for c in sample_conditions(d, busy, APPROACHES, seed=i) if c.kind == "glare"]
        east = next(c for c in g if c.approaches == ("E",))
        west = next(c for c in g if c.approaches == ("W",))
        assert east.start_s == pytest.approx(d.prayers.sunrise * 3600)
        assert west.end_s == pytest.approx(d.prayers.maghrib * 3600)


def test_metrics_on_day_without_lane_incidents():
    """Days with no stall/closure must still produce metrics (empty incident table)."""
    import pandas as pd

    from src.demand.incidents import Incident
    from src.eval.obs_eval import ObservationRecorder, observation_metrics
    row = dict.fromkeys(ObservationRecorder.COLUMNS, 0)
    row.update(lane="N_in_0", approach="N", valid=True, blocked=False, stopped=False, true_blocked=False,
               true_stopped=False, mean_speed=1.0, true_mean_speed=1.0, detection_factor=1.0,
               incident_type="", incident_id="")
    df = pd.DataFrame([{**row, "time_s": 5.0 * k} for k in range(10)])
    for incidents in ([], [Incident("s", "demand_surge", "E", 0, 100, multiplier=2.0)]):
        m, inc = observation_metrics(df, incidents, {}, 100.0)
        assert len(inc) == 0 and np.isnan(m["incident_recall_in_zone"])
        assert m["availability"] == 1.0
