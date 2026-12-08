"""Astronomical prayer-time calculation (Umm al-Qura method) for one location and date.

Standard solar-position approach (as in the PrayTimes.org algorithm):
- Dhuhr  = solar noon
- Sunrise/Maghrib = sun 0.833 deg below horizon (refraction + solar radius)
- Fajr   = sun `fajr_angle_deg` below horizon (18.5 for Umm al-Qura)
- Asr    = shadow length = asr_shadow_factor x object height + noon shadow
- Isha   = Maghrib + fixed offset (90 min; 120 min in Ramadan)
Accuracy is about +-1-2 min, plenty for demand modelling.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

from src.common.config import PrayerCfg

RISE_SET_ANGLE = 0.833


@dataclass(frozen=True)
class PrayerTimes:
    """Local clock times in fractional hours (e.g. 12.25 = 12:15)."""

    fajr: float
    sunrise: float
    dhuhr: float
    asr: float
    maghrib: float
    isha: float

    def as_dict(self) -> dict[str, float]:
        return dict(self.__dict__)

    @staticmethod
    def fmt(h: float) -> str:
        m = int(round(h * 60))
        return f"{m // 60:02d}:{m % 60:02d}"


def _dsin(d: float) -> float:
    return math.sin(math.radians(d))


def _dcos(d: float) -> float:
    return math.cos(math.radians(d))


def _julian_day(d: date) -> float:
    y, m = d.year, d.month
    if m <= 2:
        y -= 1
        m += 12
    a = y // 100
    b = 2 - a + a // 4
    return math.floor(365.25 * (y + 4716)) + math.floor(30.6001 * (m + 1)) + d.day + b - 1524.5


def _sun_position(jd: float) -> tuple[float, float]:
    """Return (declination deg, equation of time hours)."""
    D = jd - 2451545.0
    g = (357.529 + 0.98560028 * D) % 360
    q = (280.459 + 0.98564736 * D) % 360
    L = (q + 1.915 * _dsin(g) + 0.020 * _dsin(2 * g)) % 360
    e = 23.439 - 0.00000036 * D
    ra = math.degrees(math.atan2(_dcos(e) * _dsin(L), _dcos(L))) / 15.0
    decl = math.degrees(math.asin(_dsin(e) * _dsin(L)))
    eqt = q / 15.0 - (ra % 24)
    eqt = (eqt + 12) % 24 - 12
    return decl, eqt


def prayer_times(d: date, cfg: PrayerCfg, ramadan: bool = False) -> PrayerTimes:
    """Compute local prayer times for date `d`."""
    # Julian day at local noon, expressed in UT
    jd = _julian_day(d) + (12 - cfg.utc_offset_h) / 24.0
    decl, eqt = _sun_position(jd)
    lat = cfg.latitude
    noon_local = 12 - eqt + cfg.utc_offset_h - cfg.longitude / 15.0

    def hour_angle(angle_below_horizon: float) -> float:
        cos_t = (-_dsin(angle_below_horizon) - _dsin(decl) * _dsin(lat)) / (_dcos(decl) * _dcos(lat))
        return math.degrees(math.acos(max(-1.0, min(1.0, cos_t)))) / 15.0

    # Asr: altitude where shadow = factor + tan(|lat - decl|)
    asr_alt = math.degrees(math.atan(1.0 / (cfg.asr_shadow_factor + math.tan(math.radians(abs(lat - decl))))))
    cos_t = (_dsin(asr_alt) - _dsin(decl) * _dsin(lat)) / (_dcos(decl) * _dcos(lat))
    asr = noon_local + math.degrees(math.acos(max(-1.0, min(1.0, cos_t)))) / 15.0

    maghrib = noon_local + hour_angle(RISE_SET_ANGLE)
    isha_off = cfg.isha_offset_ramadan_min if ramadan else cfg.isha_offset_min
    return PrayerTimes(
        fajr=noon_local - hour_angle(cfg.fajr_angle_deg),
        sunrise=noon_local - hour_angle(RISE_SET_ANGLE),
        dhuhr=noon_local,
        asr=asr,
        maghrib=maghrib,
        isha=maghrib + isha_off / 60.0,
    )
