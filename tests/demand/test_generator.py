import hashlib
import xml.etree.ElementTree as ET
from datetime import date

import numpy as np
import pytest

from src.demand.calendar import day_info
from src.demand.generator import ROUTES_FILE, ar1_lognormal, generate_day, realize_day

D = date(2026, 1, 5)
SEED = 123


@pytest.fixture(scope="module")
def realized(demand_cfg):
    return realize_day(day_info(D, demand_cfg), demand_cfg, SEED)


def test_deterministic(realized, demand_cfg):
    rates2, veh2 = realize_day(day_info(D, demand_cfg), demand_cfg, SEED)
    assert veh2 == realized[1]
    assert rates2.equals(realized[0])
    _, other = realize_day(day_info(D, demand_cfg), demand_cfg, SEED + 1)
    assert other != realized[1]


def test_count_matches_rate(realized, demand_cfg):
    rates, vehicles = realized
    interval_h = demand_cfg.noise.interval_min / 60
    for a in demand_cfg.approaches:
        expected = (rates[f"{a}_realized_vph"] * interval_h).sum()
        n = sum(1 for v in vehicles if v.route.startswith(f"r_{a}_"))
        assert abs(n - expected) < 4 * np.sqrt(expected)
        assert n == rates[f"{a}_count"].sum()


def test_departures_sorted_and_in_day(realized):
    departs = [v.depart for v in realized[1]]
    assert departs == sorted(departs)
    assert 0 <= departs[0] and departs[-1] < 86400


def test_turning_ratios(realized, demand_cfg):
    for a, ad in demand_cfg.approaches.items():
        vs = [v for v in realized[1] if v.route.startswith(f"r_{a}_")]
        for turn, ratio in ad.turns.items():
            share = sum(v.route == f"r_{a}_{turn}" for v in vs) / len(vs)
            assert share == pytest.approx(ratio, abs=0.015)


def test_vehicle_mix(realized, demand_cfg):
    vs = realized[1]
    for name, vt in demand_cfg.vehicle_mix.items():
        assert sum(v.vtype == name for v in vs) / len(vs) == pytest.approx(vt.share, abs=0.01)


def test_ar1_noise_properties():
    rng = np.random.default_rng(0)
    x = ar1_lognormal(rng, 200_000, sigma=0.1, phi=0.7)
    assert x.mean() == pytest.approx(1.0, abs=0.005)
    lx = np.log(x)
    assert np.corrcoef(lx[:-1], lx[1:])[0, 1] == pytest.approx(0.7, abs=0.02)


def test_generate_day_files_reproducible(tmp_path, demand_cfg, inter_cfg):
    a, b = tmp_path / "a", tmp_path / "b"
    meta = generate_day(D, demand_cfg, inter_cfg, SEED, a)
    generate_day(D, demand_cfg, inter_cfg, SEED, b)
    for f in (ROUTES_FILE, "rates.csv", "meta.json"):
        assert hashlib.sha256((a / f).read_bytes()).digest() == hashlib.sha256((b / f).read_bytes()).digest()
    root = ET.parse(a / ROUTES_FILE).getroot()
    assert len(root.findall("vehicle")) == meta["n_vehicles"]
    assert len(root.findall("route")) == 16          # 4 approaches x (L, T, R, U)
    uturn = next(r for r in root.findall("route") if r.get("id") == "r_N_U")
    assert uturn.get("edges").split() == ["in_N_up", "in_N_bay", "uturn_N", "out_N_rcv", "out_N_dn"]
    assert meta["label"] == "weekday" and meta["prayers"]["dhuhr"][:2] in ("11", "12")
