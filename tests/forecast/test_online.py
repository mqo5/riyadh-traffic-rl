"""The live ForecastPipeline must reproduce the offline forecasts exactly."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.demand.calendar import day_info
from src.forecast.data import MINUTES, DayData
from src.forecast.features import build_profiles
from src.forecast.model import InflowForecaster, dataset
from src.forecast.online import ForecastPipeline
from src.observation.base import IntersectionObservation, LaneObservation
from tests.conftest import with_updates

APPR = ["N", "E", "S", "W"]
LANES = 3
D0, D1 = date(2026, 1, 5), date(2026, 1, 6)


def synth(demand_cfg, d, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(MINUTES)
    level = 4 + 6 * np.exp(-((t - 960) / 120) ** 2)          # afternoon peak, veh/min per approach
    truth = rng.poisson(level[:, None] * np.ones((1, 4))).astype(float)
    cov = np.ones((MINUTES, 4))
    cov[300:310, 1] = 0.0                                     # E camera outage 05:00-05:10
    cam = np.floor(truth * 0.9) * cov
    return DayData(d, day_info(d, demand_cfg), APPR, truth, cam, cov)


@pytest.fixture(scope="module")
def trained(demand_cfg, forecast_cfg):
    fc = with_updates(forecast_cfg.forecaster, xgboost={"n_estimators": 30, "early_stopping_rounds": 5})
    days = {D0: synth(demand_cfg, D0, 0), D1: synth(demand_cfg, D1, 1)}
    profiles = build_profiles([days[D0]], 0.9, fc.min_coverage)
    data = {h: dataset(days, [D0], h, fc, 0.9, profiles) for h in fc.horizons_min}
    model = InflowForecaster(fc, 0.9, profiles)
    model.fit(data, data, seed=0)
    return model, days


def frames_for(dd: DayData, interval_s=5, latency_s=1):
    """Spread each minute's camera count over the 12 frames x 3 lanes of the approach."""
    per_frame = 60 // interval_s
    for m in range(MINUTES):
        for f in range(per_frame):
            t = m * 60 + f * interval_s + (interval_s - latency_s)
            lanes = {}
            for k, a in enumerate(APPR):
                total = int(dd.cam_raw[m, k])
                for i in range(LANES):
                    lid = f"{a}_in_{i}"
                    if dd.coverage[m, k] == 0:
                        lanes[lid] = LaneObservation.missing(lid, a, i)
                        continue
                    share = total // (per_frame * LANES)
                    extra = 1 if (f * LANES + i) < total - share * per_frame * LANES else 0
                    n = share + extra
                    lanes[lid] = LaneObservation(lid, a, i, True, n, 0, 10.0 if n else None, n, n,
                                                 False, False, 0.9)
            yield IntersectionObservation(float(t), float(t + latency_s), "synthetic", lanes)


def test_online_matches_offline(trained, forecast_cfg):
    model, days = trained
    dd = days[D1]
    pipe = ForecastPipeline(model, forecast_cfg.trust, 1.5, dd.info, APPR, LANES, 5,
                            days[D0].cam_corrected(0.9, model.cfg.min_coverage))
    states = {}
    for obs in frames_for(dd):
        st = pipe.observe(obs)
        if st is not None:
            states[st.minute] = st
    assert len(states) == MINUTES - 1   # minutes 1..1439 (the last minute closes with the next day)
    np.testing.assert_allclose(pipe.cam_corrected()[:-1], dd.cam_corrected(0.9, model.cfg.min_coverage)[:-1])
    for h in model.cfg.horizons_min:
        X = dataset(days, [D1], h, model.cfg, 0.9, model.profiles)
        offline = model.predict(X, h)
        mins = X["issue_minute"].to_numpy()
        appr = X["approach"].to_numpy().astype(int)
        for m in (30, 305, 600, 961, 1300):
            if m + h > MINUTES:
                continue
            for k, a in enumerate(APPR):
                want = offline[(mins == m) & (appr == k)][0]
                assert states[m].forecasts[a][h] == pytest.approx(want, rel=1e-5)


def fitted_phi(model, days, demand_cfg):
    """Residual scale fitted on a held-out normal day, as scripts/train_forecaster.py does."""
    from src.forecast.features import _window_mean, issue_minutes
    from src.forecast.trust import fit_phi
    W = model.cfg.window_min
    X = dataset(days, [D1], W, model.cfg, 0.9, model.profiles)
    mins = issue_minutes(W, model.cfg)
    cam = days[D1].cam_corrected(0.9, model.cfg.min_coverage)
    obs = _window_mean(cam, mins, mins + W) * 60
    return fit_phi(model.predict(X, W), np.concatenate([obs[:, a] for a in range(4)]), 60.0)


def test_trust_reacts_to_surge_online(trained, forecast_cfg, demand_cfg):
    model, days = trained
    phi = fitted_phi(model, days, demand_cfg)
    dd = synth(demand_cfg, D1, 1)
    dd.cam_raw[700:730, 2] *= 3                                  # S: camera sees 3x traffic for 30 min
    pipe = ForecastPipeline(model, forecast_cfg.trust, phi, dd.info, APPR, LANES, 5, None)
    trust = []
    for obs in frames_for(dd):
        st = pipe.observe(obs)
        if st is not None:
            trust.append((st.minute, st.trust.approaches["S"].trust, st.trust.approaches["N"].trust,
                          st.trust.approaches["E"].reason))
    df = pd.DataFrame(trust, columns=["minute", "S", "N", "E_reason"]).set_index("minute")
    assert df.loc[690:700, "S"].min() > 0.8
    assert df.loc[705:735, "S"].min() < 0.3                      # surge noticed
    assert df.loc[705:735, "N"].min() > 0.6                      # other approaches stay trusted (toy model: some noise)
    assert (df.loc[301:310, "E_reason"] == "camera_missing").any()  # outage: trust held
    assert df.loc[1000:, "S"].min() > 0.8                        # recovered later
