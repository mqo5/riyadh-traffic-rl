import math

import numpy as np
import pytest

from src.forecast.trust import TrustGate, fit_phi, residual_scale, target_from_score
from tests.conftest import with_updates

APPR = ["N", "E", "S", "W"]


def gate(forecast_cfg, phi=1.0, **upd):
    cfg = with_updates(forecast_cfg.trust, **upd) if upd else forecast_cfg.trust
    return TrustGate(cfg, APPR, phi), cfg


def step(g, minute, z_by_approach=None, fc=600.0, missing=(), flags=()):
    """Feed residuals with a chosen z (default 0) for every approach."""
    z_by_approach = z_by_approach or {}
    scale = float(residual_scale(fc, g.phi, g.cfg.min_scale_vph))
    obs = {a: (math.nan if a in missing else fc + z_by_approach.get(a, 0.0) * scale) for a in APPR}
    return g.update(minute, {a: fc for a in APPR}, obs, {a: a in flags for a in APPR})


def test_target_mapping(forecast_cfg):
    c = forecast_cfg.trust
    assert target_from_score(math.nan, c) == 1.0
    assert target_from_score(c.score_full_trust, c) == 1.0
    assert target_from_score(c.score_zero_trust, c) == 0.0
    mid = (c.score_full_trust + c.score_zero_trust) / 2
    assert target_from_score(mid, c) == pytest.approx(0.5)


def test_normal_residuals_keep_full_trust(forecast_cfg):
    g, _ = gate(forecast_cfg)
    rng = np.random.default_rng(0)
    for m in range(200):
        s = step(g, m, {a: rng.normal() for a in APPR})
    assert s.overall >= 0.9 and not s.anomaly
    assert s.approaches["N"].reason in ("normal", "recovering")


def test_large_residuals_drop_fast_and_recover_slowly(forecast_cfg):
    g, c = gate(forecast_cfg)
    for m in range(20):
        step(g, m)
    for m in range(20, 30):                          # surge on E only: z = 6
        s = step(g, m, {"E": 6.0})
    e = s.approaches["E"]
    assert e.trust == 0.0 and e.reason == "large_residuals" and e.anomaly
    assert s.approaches["N"].trust == 1.0            # per-approach: N unaffected
    assert s.overall == 0.0
    # back to normal: trust must not jump back, it climbs by <= recovery_per_min
    trusts = []
    for m in range(30, 80):
        trusts.append(step(g, m).approaches["E"].trust)
    assert all(b - a <= c.recovery_per_min + 1e-9 for a, b in zip(trusts, trusts[1:]))
    assert trusts[-1] == 1.0
    minutes_to_full = next(i for i, t in enumerate(trusts) if t == 1.0)
    assert minutes_to_full >= c.residual_window_min  # stays low while bad residuals are in the window


def test_incident_flag_caps_trust(forecast_cfg):
    g, c = gate(forecast_cfg)
    for m in range(15):
        step(g, m)
    s = step(g, 15, flags=("W",))
    w = s.approaches["W"]
    assert w.trust == pytest.approx(c.incident_trust_cap) and w.incident_flag and w.anomaly
    assert w.reason == "incident_flag"
    # flag is held for incident_hold_min minutes, then trust recovers gradually
    for m in range(16, 16 + c.incident_hold_min):
        assert step(g, m).approaches["W"].trust == pytest.approx(c.incident_trust_cap)
    s = step(g, 16 + c.incident_hold_min)
    assert c.incident_trust_cap < s.approaches["W"].trust <= c.incident_trust_cap + c.recovery_per_min + 1e-9


def test_camera_missing_holds_trust(forecast_cfg):
    g, _ = gate(forecast_cfg)
    for m in range(10):
        step(g, m, {"S": 6.0})
    low = step(g, 10, {"S": 6.0}).approaches["S"].trust
    for m in range(11, 30):
        s = step(g, m, missing=("S",))
    assert s.approaches["S"].trust == low and s.approaches["S"].reason == "camera_missing"
    assert not s.approaches["S"].verified


def test_warming_up(forecast_cfg):
    g, _ = gate(forecast_cfg)
    s = g.update(0, {a: math.nan for a in APPR}, {a: 500.0 for a in APPR}, {})
    assert s.overall == 1.0 and s.approaches["N"].reason == "warming_up"


def test_anomaly_needs_sustained_residuals(forecast_cfg):
    g, c = gate(forecast_cfg, residual_window_min=1)
    s = step(g, 0, {"N": 10.0})
    assert not s.approaches["N"].anomaly or c.anomaly_min_minutes == 1
    for m in range(1, c.anomaly_min_minutes):
        s = step(g, m, {"N": 10.0})
    assert s.approaches["N"].anomaly


def test_fit_phi():
    rng = np.random.default_rng(1)
    fc = rng.uniform(200, 1200, 20000)
    obs = fc + 1.7 * np.sqrt(12 * fc) * rng.normal(size=fc.size)
    assert fit_phi(fc, obs, 60.0) == pytest.approx(1.7, rel=0.03)


def test_state_serializable(forecast_cfg):
    import json
    g, _ = gate(forecast_cfg)
    s = step(g, 3, {"E": 4.0}, flags=("N",))
    d = s.to_dict()
    json.dumps(d, allow_nan=True)
    assert set(d["approaches"]) == set(APPR) and d["overall"] == s.overall


def test_zone_saturation_caps_trust(forecast_cfg):
    g, c = gate(forecast_cfg)
    for m in range(10):
        step(g, m)
    sat = {a: a == "S" for a in APPR}
    fc = {a: 600.0 for a in APPR}
    obs = {a: 600.0 for a in APPR}            # censored camera agrees with the forecast...
    states = [g.update(10 + k, fc, obs, {}, sat) for k in range(c.saturation_min_minutes + 3)]
    first = states[c.saturation_min_minutes - 1].approaches["S"]
    assert first.trust == pytest.approx(c.saturation_trust_cap) and first.reason == "zone_saturated"
    assert states[0].approaches["S"].trust == 1.0          # one saturated minute is not enough
    assert states[-1].approaches["S"].anomaly               # sustained saturation -> anomaly
    assert states[-1].approaches["N"].trust == 1.0          # other approaches unaffected
    after = g.update(30, fc, obs, {}, {})                   # saturation over: gradual recovery
    assert c.saturation_trust_cap < after.approaches["S"].trust <= c.saturation_trust_cap + c.recovery_per_min + 1e-9
