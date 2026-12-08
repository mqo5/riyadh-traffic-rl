from datetime import date

import pytest

from src.demand.prayer_times import PrayerTimes, prayer_times

# Published Riyadh times (Umm al-Qura style; Isha = Maghrib + 90 min), HH:MM.
REFERENCES = {
    # muslimandquran.com Riyadh table, Jan 2026
    date(2026, 1, 17): {"fajr": "05:17", "sunrise": "06:39", "dhuhr": "12:03",
                        "asr": "15:06", "maghrib": "17:27", "isha": "18:57"},
    # truecalendar.com Riyadh (method-independent times only)
    date(2026, 1, 15): {"sunrise": "06:39", "dhuhr": "12:02", "asr": "15:04", "maghrib": "17:25"},
}


def _h(hhmm: str) -> float:
    h, m = hhmm.split(":")
    return int(h) + int(m) / 60


@pytest.mark.parametrize("d", [date(2026, 1, 4), date(2026, 2, 20), date(2026, 3, 9)])
def test_order_and_noon(d, demand_cfg):
    p = prayer_times(d, demand_cfg.prayer)
    assert p.fajr < p.sunrise < p.dhuhr < p.asr < p.maghrib < p.isha
    assert 11.75 < p.dhuhr < 12.4  # solar noon in Riyadh (UTC+3, 46.7E)


def test_isha_offset_ramadan(demand_cfg):
    d = date(2026, 2, 25)
    normal = prayer_times(d, demand_cfg.prayer, ramadan=False)
    ram = prayer_times(d, demand_cfg.prayer, ramadan=True)
    assert normal.isha - normal.maghrib == pytest.approx(1.5)
    assert ram.isha - ram.maghrib == pytest.approx(2.0)
    assert ram.maghrib == normal.maghrib


@pytest.mark.parametrize("d", list(REFERENCES))
def test_matches_published_times(d, demand_cfg):
    p = prayer_times(d, demand_cfg.prayer).as_dict()
    for name, ref in REFERENCES[d].items():
        assert abs(p[name] - _h(ref)) * 60 <= 3, f"{name}: {PrayerTimes.fmt(p[name])} vs {ref}"
