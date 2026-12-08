from datetime import date

import numpy as np
import pytest

from src.demand.calendar import all_dates, day_info, select_dates
from src.demand.profiles import approach_multiplier, expected_rates, level_profile, window
from tests.conftest import with_updates

T = np.arange(0, 24, 1 / 60)  # one-minute grid

MON, WED, THU, FRI, SAT = (date(2026, 1, d) for d in (5, 7, 8, 9, 10))
RAMADAN_SUN = date(2026, 2, 22)
EVENT_THU, PLAIN_THU = date(2026, 1, 22), date(2026, 1, 15)


def lvl(d, cfg, t=T):
    return level_profile(day_info(d, cfg), cfg, np.atleast_1d(np.asarray(t, float)))


def at(d, cfg, h):
    return float(lvl(d, cfg, [h])[0])


# ---- calendar
def test_calendar(demand_cfg):
    dates = all_dates(demand_cfg)
    assert len(dates) >= 30
    assert day_info(FRI, demand_cfg).is_weekend and day_info(SAT, demand_cfg).is_weekend
    assert day_info(THU, demand_cfg).day_type == "weekday"
    assert day_info(RAMADAN_SUN, demand_cfg).day_type == "ramadan"
    assert day_info(EVENT_THU, demand_cfg).label == "event"
    splits = {s: select_dates(demand_cfg, s) for s in ("train", "val", "test")}
    assert sum(len(v) for v in splits.values()) == len(dates)
    assert not set(splits["train"]) & set(splits["test"])


# ---- Riyadh shapes
def test_window_trapezoid():
    t = np.array([0.9, 1.0, 1.5, 2.0, 2.1])
    w = window(t, 1.0, 2.0, ramp_h=0.2)
    assert w[2] == 1 and w[0] == 0 and w[-1] == 0 and 0 < w[1] < 1


def test_weekday_peak_is_afternoon(demand_cfg):
    peak_h = T[np.argmax(lvl(MON, demand_cfg))]
    assert 15.0 <= peak_h < 17.0
    assert at(MON, demand_cfg, 16) > at(MON, demand_cfg, 7.25)  # evening rush > morning rush


def test_weekend_peak_is_evening(demand_cfg):
    peak_h = T[np.argmax(lvl(SAT, demand_cfg))]
    assert 18.0 <= peak_h < 24.0
    assert at(SAT, demand_cfg, 8) < 0.3


def test_thursday_evening_busier(demand_cfg):
    assert at(THU, demand_cfg, 21) > 1.1 * at(WED, demand_cfg, 21)
    assert at(THU, demand_cfg, 10) == pytest.approx(at(WED, demand_cfg, 10))


def test_friday_jumuah_dip(demand_cfg):
    dhuhr = day_info(FRI, demand_cfg).prayers.dhuhr
    assert at(FRI, demand_cfg, dhuhr + 0.3) < 0.5 * at(SAT, demand_cfg, dhuhr + 0.3)


def test_daily_prayers_neutral_by_default(demand_cfg):
    assert demand_cfg.overlays.daily_prayer.weight == 0
    on = with_updates(demand_cfg, overlays={"daily_prayer": {"weight": 1.0}})
    asr = day_info(MON, demand_cfg).prayers.asr
    assert at(MON, on, asr + 0.15) < at(MON, demand_cfg, asr + 0.15)  # the knob works
    off = with_updates(demand_cfg, overlays={"daily_prayer": {"duration_min": 0.0}})
    np.testing.assert_allclose(lvl(MON, demand_cfg), lvl(MON, off))


def test_ramadan_shape(demand_cfg):
    p = day_info(RAMADAN_SUN, demand_cfg).prayers
    pre_iftar = at(RAMADAN_SUN, demand_cfg, p.maghrib - 0.75)
    iftar = at(RAMADAN_SUN, demand_cfg, p.maghrib + 0.33)
    late = at(RAMADAN_SUN, demand_cfg, 22.75)
    assert iftar < 0.3 * pre_iftar
    assert late > at(RAMADAN_SUN, demand_cfg, 13.0)
    assert at(RAMADAN_SUN, demand_cfg, 0.5) > 3 * at(RAMADAN_SUN, demand_cfg, 5.5)
    peak_h = T[np.argmax(lvl(RAMADAN_SUN, demand_cfg))]
    assert peak_h >= 21.0 or peak_h < 1.5  # Ramadan peak is late at night
    morning_peak = T[np.argmax(np.where((T > 6) & (T < 12), lvl(RAMADAN_SUN, demand_cfg), 0))]
    assert 9.0 <= morning_peak <= 10.75  # shifted later than the normal 07:00


def test_event_only_on_event_day(demand_cfg):
    t = np.array([18.5])
    ev = approach_multiplier(day_info(EVENT_THU, demand_cfg), demand_cfg, t, "N")[0]
    plain = approach_multiplier(day_info(PLAIN_THU, demand_cfg), demand_cfg, t, "N")[0]
    assert ev == pytest.approx(1.9)
    assert plain == pytest.approx(1.0)


def test_expected_rates_table(demand_cfg):
    df = expected_rates(day_info(MON, demand_cfg), demand_cfg)
    assert len(df) == 24 * 60 // demand_cfg.noise.interval_min
    assert set(demand_cfg.approaches) <= set(df.columns)
    assert (df[list(demand_cfg.approaches)] >= 0).all().all()
    # major road heavier than minor road
    assert df["N"].sum() > df["E"].sum()
