"""SimObservationSource against a real SUMO run."""
from __future__ import annotations

from datetime import date

import pytest

from src.baselines.actuated import ActuatedController
from src.demand.calendar import day_info
from src.demand.generator import generate_day
from src.demand.incidents import Incident, IncidentInjector
from src.env.network import build_network
from src.env.runner import SimulationRunner, traci_module
from src.observation.sim_source import SimObservationSource
from tests.conftest import with_updates

pytestmark = pytest.mark.sumo
D = date(2026, 1, 5)
T0 = 16 * 3600


@pytest.fixture(scope="module")
def env(tmp_path_factory, exp2_cfg):
    root = tmp_path_factory.mktemp("obs")
    cfg = with_updates(exp2_cfg, paths={"net_dir": root / "net", "days_dir": root / "days",
                                        "results_dir": root / "results"})
    net = build_network(cfg.intersection, root / "net")
    generate_day(D, cfg.demand, cfg.intersection, cfg.seed, root / "days" / D.isoformat())
    return cfg, net


def run_with_source(cfg, net, duration_s, incidents=(), noise=True, on_obs=None, on_capture=None):
    """Drive SUMO with the actuated controller; call on_obs(t, obs, src, tc) every camera interval."""
    obs_cfg = cfg.observation if noise else with_updates(cfg.observation, noise={"enabled": False})
    r = SimulationRunner(cfg, D, ActuatedController(cfg.intersection), begin_s=T0, end_s=T0 + duration_s)
    r.raw_dir.mkdir(parents=True, exist_ok=True)
    tc = traci_module(True, False)
    tc.start(r._cmd(net, r.raw_dir / "obs_tripinfo.xml"))
    try:
        info = day_info(D, cfg.demand)
        inj = IncidentInjector(list(incidents), cfg.intersection, net, tc)
        src = SimObservationSource(obs_cfg, cfg.intersection, net, tc, info, cfg.seed, conditions=[])
        ActuatedController(cfg.intersection).on_start(tc, T0, info, net)
        t = tc.simulation.getTime()
        first = src.observe(t)
        while t < T0 + duration_s:
            tc.simulationStep()
            t = tc.simulation.getTime()
            inj.step(t)
            n_pending = len(src._pending)
            src.on_sim_step(t)
            if on_capture and len(src._pending) > n_pending:
                on_capture(t, src._pending[-1][1], tc)
            if int(t) % obs_cfg.camera.interval_s == 0 and on_obs:
                on_obs(t, src.observe(t), src, tc)
    finally:
        tc.close()
    return first, inj


def test_latency_and_cadence(env):
    cfg, net = env
    lat = cfg.observation.camera.latency_s
    seen = []
    first, _ = run_with_source(cfg, net, 60, on_obs=lambda t, o, s, tc: seen.append((t, o)))
    assert not first.valid and first.missing_lanes  # nothing delivered yet
    assert len(seen) == 12
    for t, o in seen:
        assert o.received_s == t and o.time_s == t - lat and o.age_s == lat
        assert set(o.lanes) == set(net.in_lanes["N"] + net.in_lanes["E"] + net.in_lanes["S"] + net.in_lanes["W"])


def test_zero_noise_matches_detectors(env):
    cfg, net = env
    checks = []
    total_out = {"obs": 0, "loop": 0}

    def on_capture(t, truths, tc):
        for lane, tr in truths.items():
            a, i = tr.approach, tr.lane_index
            checks.append((len(tr.vehicles), tc.lanearea.getLastStepVehicleNumber(f"e2_{a}_{i}")))

    def on_obs(t, o, src, tc):
        for lo in o.lanes.values():
            assert lo.valid and lo.confidence == 1.0
            assert lo == src.last_truth[lo.lane_id].perfect()
            total_out["obs"] += lo.flow_out

    run_with_source(cfg, net, 300, noise=False, on_obs=on_obs, on_capture=on_capture)
    assert checks and all(a == b for a, b in checks)
    assert total_out["obs"] > 100


def test_no_rule_flags_in_normal_peak_traffic(env):
    cfg, net = env
    flags = []
    run_with_source(cfg, net, 900, noise=False,
                    on_obs=lambda t, o, s, tc: flags.extend(
                        lo.lane_id for lo in o.lanes.values() if lo.lane_blocked or lo.stopped_vehicle))
    assert flags == []


@pytest.mark.parametrize("incident,flag", [
    (Incident("c", "lane_closure", "N", T0 + 30, T0 + 630, lane=1), "lane_blocked"),
    # a stalled car must raise stopped_vehicle itself (regression: SUMO's waiting time ignores
    # planned stops, so the blocker never looked stationary)
    (Incident("s", "stalled_vehicle", "E", T0 + 30, T0 + 630, lane=0, distance_from_stopline_m=50.0),
     "stopped_vehicle"),
])
def test_incidents_are_flagged(env, incident, flag):
    cfg, net = env
    lane = net.in_lanes[incident.approach][incident.lane]
    hits, others = [], []

    def on_obs(t, o, src, tc):
        for lo in o.lanes.values():
            raised = getattr(lo, flag)
            if raised:
                (hits if lo.lane_id == lane else others).append(o.time_s)

    _, inj = run_with_source(cfg, net, 660, incidents=[incident], noise=False, on_obs=on_obs)
    start = inj.effective_start[incident.id]
    assert hits, "incident never flagged"
    assert min(hits) - start <= 240  # within ~2 signal cycles
    assert max(hits) < incident.end_s + 60  # flag clears after the incident
