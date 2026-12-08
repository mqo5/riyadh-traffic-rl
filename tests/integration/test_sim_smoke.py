"""End-to-end checks against a real SUMO run (short windows of the PM peak)."""
from __future__ import annotations

from datetime import date
from itertools import groupby

import pytest

from src.baselines.actuated import ActuatedController
from src.baselines.fixed_time import FixedTimeController
from src.baselines.webster import compute_plans, plan_for
from src.demand.calendar import day_info
from src.demand.generator import generate_day
from src.demand.incidents import INCIDENTS_FILE, Incident, IncidentInjector, sample_schedule, save_schedule
from src.env.network import ACTUATED_PROGRAM, PYTHON_PROGRAM, NetworkInfo, build_network
from src.env.runner import SimulationRunner, traci_module
from src.env.safety_config import check_clearance, check_conflicts, foe_matrix
from src.eval.step_logger import COLUMNS
from tests.conftest import with_updates

pytestmark = pytest.mark.sumo
D = date(2026, 1, 5)
T0, T1 = 16 * 3600, 16 * 3600 + 900   # 15 minutes of the weekday PM peak


@pytest.fixture(scope="module")
def env(tmp_path_factory, exp_cfg):
    root = tmp_path_factory.mktemp("sim")
    cfg = with_updates(exp_cfg, paths={"net_dir": root / "net", "days_dir": root / "days",
                                       "results_dir": root / "results"},
                       run={"use_libsumo": True, "gui": False})
    net = build_network(cfg.intersection, root / "net")
    day_dir = root / "days" / D.isoformat()
    generate_day(D, cfg.demand, cfg.intersection, cfg.seed, day_dir)
    save_schedule(sample_schedule(D, cfg.incidents, cfg.demand, cfg.intersection, cfg.seed), day_dir / INCIDENTS_FILE)
    return cfg, net, day_dir


def _start(cfg, net, begin, end):
    tc = traci_module(True, False)
    r = SimulationRunner(cfg, D, ActuatedController(cfg.intersection), begin_s=begin, end_s=end)
    r.raw_dir.mkdir(parents=True, exist_ok=True)
    tc.start(r._cmd(net, r.raw_dir / "smoke_tripinfo.xml"))
    return tc


def test_network_has_no_conflicting_greens(env):
    cfg, net, _ = env
    assert len(net.link_movements) == 16
    foes = foe_matrix(cfg.abs_path(cfg.paths.net_dir) / net.net_file, net.tls_id)
    assert check_conflicts(net.green_states, foes, net.phase_names) == []


def test_programs_in_sumo_have_configured_clearance(env):
    cfg, net, _ = env
    tc = _start(cfg, net, 0, 10)
    try:
        logics = {lg.programID: lg for lg in tc.trafficlight.getAllProgramLogics(net.tls_id)}
    finally:
        tc.close()
    assert {PYTHON_PROGRAM, ACTUATED_PROGRAM} <= set(logics)
    act = [(p.state, p.duration) for p in logics[ACTUATED_PROGRAM].phases]
    assert check_clearance(act, cfg.intersection) == []
    for ph, p in zip(cfg.intersection.phases, logics[ACTUATED_PROGRAM].phases[::net.entries_per_phase]):
        assert p.minDur >= cfg.intersection.min_green_for(ph)
        assert p.maxDur == cfg.intersection.max_green_for(ph)


def test_fixed_time_runs_plan_with_exact_clearance(env):
    cfg, net, _ = env
    plans = compute_plans(cfg.intersection, cfg.demand)
    ctl = FixedTimeController(cfg.intersection, plans)
    tc = _start(cfg, net, T0, T1)
    states = []
    try:
        t = tc.simulation.getTime()
        ctl.on_start(tc, t, day_info(D, cfg.demand), net)
        while t < T1:
            ctl.on_step(t)
            tc.simulationStep()
            t = tc.simulation.getTime()
            states.append(tc.trafficlight.getPhase(net.tls_id))
    finally:
        tc.close()
    runs = [(idx, len(list(g))) for idx, g in groupby(states)][1:-1]  # drop partial first/last
    plan = plan_for(plans["weekday"], T0)
    tm = cfg.intersection.timing
    expected = {"flash": 1, "yellow": tm.yellow_s, "all_red": tm.all_red_s}
    seen = set()
    for idx, n in runs:
        phase, stage = net.stage_of(idx)
        seen.add(stage)
        assert n == (plan.greens_s[phase] if stage == "green" else expected[stage])
    assert seen == {"green", "flash", "yellow", "all_red"}
    order = [net.stage_of(i)[0] for i, _ in runs if net.stage_of(i)[1] == "green"]
    assert all(b == (a + 1) % 4 for a, b in zip(order, order[1:]))      # fixed order N, E, S, W


@pytest.mark.parametrize("controller", ["fixed", "actuated"])
def test_runner_outputs(env, controller):
    cfg, net, _ = env
    ctl = (FixedTimeController(cfg.intersection, compute_plans(cfg.intersection, cfg.demand))
           if controller == "fixed" else ActuatedController(cfg.intersection))
    res = SimulationRunner(cfg, D, ctl, use_incidents=False, begin_s=T0, end_s=T1).run()
    import pandas as pd
    steps = pd.read_csv(res.out_dir / "steps.csv.gz")
    assert list(steps.columns) == COLUMNS
    assert len(steps) == (T1 - T0) // cfg.run.log_interval_s * len(net.approaches)
    assert steps["departures"].sum() > 300
    assert steps["queue_veh"].max() > 0
    s = res.summary
    assert s["teleports"] == 0 and s["n_trips"] > 0
    for a in net.approaches:
        assert f"max_wait_{a}_s" in s


def test_lane_closure_stops_flow_on_that_lane(env):
    cfg, net, _ = env
    c = Incident("t0", "lane_closure", "N", T0 + 60, T0 + 660, lane=1)
    tc = _start(cfg, net, T0, T0 + 720)
    inj = IncidentInjector([c], cfg.intersection, net, tc)
    ctl = ActuatedController(cfg.intersection)
    seen = {0: set(), 1: set()}
    blocker_seen = 0
    active_flags = 0
    try:
        t = tc.simulation.getTime()
        ctl.on_start(tc, t, day_info(D, cfg.demand), net)
        while t < T0 + 720:
            tc.simulationStep()
            t = tc.simulation.getTime()
            inj.step(t)
            eff = inj.effective_start.get(c.id)
            if eff is not None and eff + 5 <= t < c.end_s:
                blocker_seen += inj.blocker_id(c) in tc.vehicle.getIDList()
                active_flags += bool(inj.active(t))
                for lane in (0, 1):
                    seen[lane] |= {v for v in tc.inductionloop.getLastStepVehicleIDs(f"e1s_N_{lane}")
                                   if not v.startswith("blk_")}
        teleports = tc.simulation.getEndingTeleportNumber()
    finally:
        tc.close()
    eff = inj.effective_start[c.id]
    assert eff - c.start_s <= 180                       # blockage takes effect within ~1 cycle
    held = c.end_s - (eff + 5)
    assert blocker_seen == held and active_flags == held  # held, and flagged, the whole time
    assert inj.active(T0 + 720) == []                    # cleared after the end
    assert len(seen[1]) == 0                            # no flow over the closed lane
    assert len(seen[0]) > 20                            # traffic merged into the open lane
    assert teleports == 0


def test_surge_raises_arrivals(env):
    cfg, net, day_dir = env
    sched = sample_schedule(D, with_updates(cfg.incidents, stalled_vehicle={"rate_per_day": 0},
                                            lane_closure={"rate_per_day": 0},
                                            demand_surge={"rate_per_day": 0}),
                            cfg.demand, cfg.intersection, cfg.seed)
    assert sched == []
    from src.demand.incidents import _add_surge_vehicles
    import numpy as np
    surge = Incident("inc00", "demand_surge", "E", T0 + 60, T0 + 660, multiplier=3.0)
    _add_surge_vehicles([surge], D, cfg.demand, np.random.default_rng(0))
    save_schedule([surge], day_dir / INCIDENTS_FILE)
    import pandas as pd
    arrivals = {}
    for use in (False, True):
        res = SimulationRunner(cfg, D, ActuatedController(cfg.intersection), use_incidents=use,
                               begin_s=T0, end_s=T1).run()
        s = pd.read_csv(res.out_dir / "steps.csv.gz")
        arrivals[use] = s[(s.approach == "E") & s.time_s.between(surge.start_s, surge.end_s + 60)]["arrivals"].sum()
    assert len(surge.vehicles) > 50
    assert arrivals[True] > arrivals[False] + 0.6 * len(surge.vehicles)
