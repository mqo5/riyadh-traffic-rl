"""Forecast ablation: only the forecast inputs change, with the StateBuilder's scaling."""
from __future__ import annotations

import math

import numpy as np
import pytest

from src.eval.ablation import ForecastAblation, constant_forecast, profile_forecast

A = ["N", "E", "S", "W"]
H = [5, 10, 15]


def profiles():
    m = np.arange(1440, dtype=float)[:, None]
    wk = np.hstack([m / 100, m / 200, np.full((1440, 1), 2.0), np.full((1440, 1), np.nan)])  # veh/min
    we = np.full((1440, 4), 1.0)
    return {"weekday": wk, "weekend": we}


def names():
    return ["in_N_1.queue"] + [f"forecast.{a}.h{h}" for a in A for h in H] + ["forecast_available", "trust.N"]


def test_profile_forecast_is_window_mean_per_hour():
    p = profiles()["weekday"]
    fc = profile_forecast(p, 600, H, 5)
    assert fc[15][0] == pytest.approx(np.mean(np.arange(610, 615)) / 100 * 60)
    assert fc[5][2] == pytest.approx(120.0)
    assert math.isnan(fc[5][3])                               # no profile -> NaN
    assert all(math.isnan(x) for x in profile_forecast(p, 1430, [15], 5)[15])   # past the day end


def test_apply_changes_only_forecast_inputs():
    n = names()
    ab = ForecastAblation("profile", n, A, H, 5, 1500.0, profiles(), "weekday")
    vec = np.arange(len(n), dtype=np.float32) + 7
    before = vec.copy()
    ab.apply(vec, 600 * 60 + 30)
    i = n.index("forecast.S.h5")
    assert vec[i] == pytest.approx(120.0 / 1500.0)
    assert vec[n.index("forecast.W.h10")] == 0.0              # NaN -> 0, like StateBuilder
    for k in ("in_N_1.queue", "forecast_available", "trust.N"):
        assert vec[n.index(k)] == before[n.index(k)]


def test_constant_is_same_all_day():
    n = names()
    ab = ForecastAblation("constant", n, A, H, 5, 1500.0, profiles(), "weekday")
    v1, v2 = np.zeros(len(n), np.float32), np.zeros(len(n), np.float32)
    ab.apply(v1, 3600)
    ab.apply(v2, 17 * 3600)
    assert np.array_equal(v1, v2)
    c = constant_forecast(profiles(), [5], 5)[5]
    assert c[2] == pytest.approx(60 * np.median([2.0] * 1 + [1.0] * 1))   # median over both day types


def test_bad_mode():
    with pytest.raises(ValueError):
        ForecastAblation("zero", names(), A, H, 5, 1500.0, profiles(), "weekday")
