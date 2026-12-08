from datetime import date

import numpy as np
import pytest

from src.demand.calendar import day_info
from src.forecast.data import MINUTES, DayData, calibration_factor
from src.forecast.features import _window_mean, build_profiles, feature_frame, feature_names, issue_minutes, target

A = 4
D = date(2026, 1, 5)


def synth_day(demand_cfg, d=D, level=10.0, seed=0, coverage=1.0, calib=0.9):
    rng = np.random.default_rng(seed)
    truth = rng.poisson(level, size=(MINUTES, A)).astype(float)
    cov = np.full((MINUTES, A), coverage)
    cam = truth * calib * cov  # expected camera counts (no rounding, so the ratio is exact)
    return DayData(d, day_info(d, demand_cfg), ["N", "E", "S", "W"], truth, cam, cov)


def test_window_mean_ignores_nan():
    x = np.array([[1.0], [np.nan], [3.0], [5.0]])
    m = _window_mean(x, np.array([0, 1, 3]), np.array([3, 2, 4]))
    assert m[0, 0] == pytest.approx(2.0) and np.isnan(m[1, 0]) and m[2, 0] == 5.0


def test_no_future_camera_leak(demand_cfg, forecast_cfg):
    """Features at issue minute m must not change if camera data from minute m onward is unknown."""
    fc = forecast_cfg.forecaster
    dd = synth_day(demand_cfg)
    cam = dd.cam_corrected(0.9, fc.min_coverage)
    prof = np.full((MINUTES, A), 10.0)
    for m in (0, 7, 61, 600, 1400):
        for h in fc.horizons_min:
            if m + h > MINUTES:
                continue
            full = feature_frame(cam, None, prof, dd.info, np.array([m]), h, fc)
            cut = cam.copy()
            cut[m:] = np.nan
            partial = feature_frame(cut, None, prof, dd.info, np.array([m]), h, fc)
            np.testing.assert_array_equal(full.to_numpy(dtype=float), partial.to_numpy(dtype=float))


def test_feature_values(demand_cfg, forecast_cfg):
    fc = forecast_cfg.forecaster
    dd = synth_day(demand_cfg)
    cam = np.full((MINUTES, A), 2.0)          # 2 veh/min = 120 veh/h everywhere
    prev = np.full((MINUTES, A), 3.0)
    prof = np.full((MINUTES, A), 4.0)
    X = feature_frame(cam, prev, prof, dd.info, np.array([600]), 10, fc)
    assert list(X.columns) == ["issue_minute"] + feature_names(fc)
    assert len(X) == A
    assert (X["lag_5"] == 120).all() and (X["lag_60"] == 120).all() and (X["trend_5"] == 0).all()
    assert (X["prof_target"] == 240).all() and (X["yday_target"] == 180).all()
    assert np.allclose(X["ratio_now_15"], 0.5)
    # minute 2: lags reach into yesterday's data
    X0 = feature_frame(cam, prev, prof, dd.info, np.array([2]), 5, fc)
    assert X0["lag_60"].iloc[0] == pytest.approx((58 * 3 + 2 * 2) / 60 * 60)


def test_target_window(demand_cfg, forecast_cfg):
    fc = forecast_cfg.forecaster
    truth = np.zeros((MINUTES, A))
    truth[100:105, 0] = 6.0                   # 30 vehicles in minutes 100..104
    y = target(truth, np.array([95, 100]), 10, fc.window_min)  # windows [100,105) and [105,110)
    assert y[0] == pytest.approx(360.0) and y[1] == 0.0
    assert issue_minutes(15, fc)[-1] == MINUTES - 15


def test_corrected_camera_and_calibration(demand_cfg):
    dd = synth_day(demand_cfg, coverage=0.5, calib=0.9)
    assert calibration_factor([dd], 0.5) == pytest.approx(0.9, abs=0.01)
    c = dd.cam_corrected(0.9, 0.5)
    assert np.nanmean(c) == pytest.approx(dd.truth.mean(), rel=0.02)
    assert np.isnan(dd.cam_corrected(0.9, 0.6)).all()   # coverage below threshold -> missing


def test_profiles_skip_event_days(demand_cfg):
    normal = synth_day(demand_cfg, level=10)
    event = synth_day(demand_cfg, d=date(2026, 1, 22), level=50, seed=1)
    p = build_profiles([normal, event], 0.9, 0.5)
    assert set(p) == {"weekday"}
    assert np.nanmean(p["weekday"]) == pytest.approx(10, rel=0.05)
