"""Map a calendar date to everything the demand model needs to know about it."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Literal

from src.common.config import DemandCfg, EventDay
from src.demand.prayer_times import PrayerTimes, prayer_times

DAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
DayType = Literal["weekday", "weekend", "ramadan"]
Split = Literal["train", "val", "test"]


@dataclass(frozen=True)
class DayInfo:
    date: date
    weekday: str                 # Mon..Sun
    is_weekend: bool
    is_ramadan: bool
    day_type: DayType            # selects the base hourly profile
    school_day: bool
    event: EventDay | None
    split: Split
    prayers: PrayerTimes

    @property
    def is_friday(self) -> bool:
        return self.weekday == "Fri"

    @property
    def is_thursday(self) -> bool:
        return self.weekday == "Thu"

    @property
    def label(self) -> str:
        """Human-readable scenario label used in results tables."""
        if self.event is not None:
            return "event"
        if self.is_ramadan:
            return "ramadan_weekend" if self.is_weekend else "ramadan_weekday"
        return "weekend" if self.is_weekend else "weekday"


def all_dates(cfg: DemandCfg) -> list[date]:
    """Every simulated date, in order."""
    out: list[date] = []
    for r in cfg.calendar.ranges:
        d = r.start
        while d <= r.end:
            out.append(d)
            d += timedelta(days=1)
    return sorted(set(out))


def _in_ranges(d: date, ranges) -> bool:
    return any(r.start <= d <= r.end for r in ranges)


def day_info(d: date, cfg: DemandCfg) -> DayInfo:
    cal = cfg.calendar
    ranges = [r for r in cal.ranges if r.start <= d <= r.end]
    if not ranges:
        raise ValueError(f"{d} is not inside any calendar range")
    is_ramadan = ranges[0].kind == "ramadan"
    wd = DAY_NAMES[d.weekday()]
    is_weekend = wd in cal.weekend_days
    day_type: DayType = "ramadan" if is_ramadan else ("weekend" if is_weekend else "weekday")
    event = next((e for e in cal.event_days if e.date == d), None)
    split: Split = "val" if d in cfg.split.val else "test" if d in cfg.split.test else "train"
    return DayInfo(
        date=d,
        weekday=wd,
        is_weekend=is_weekend,
        is_ramadan=is_ramadan,
        day_type=day_type,
        school_day=(not is_weekend) and not _in_ranges(d, cal.school_holidays),
        event=event,
        split=split,
        prayers=prayer_times(d, cfg.prayer, ramadan=is_ramadan),
    )


def select_dates(cfg: DemandCfg, selector: str | list[date]) -> list[date]:
    """Resolve 'all', a split name, a list of dates, or comma-separated ISO dates."""
    dates = all_dates(cfg)
    if isinstance(selector, str) and selector not in ("all", "train", "val", "test"):
        selector = [date.fromisoformat(s.strip()) for s in selector.split(",") if s.strip()]
    if isinstance(selector, list):
        missing = [d for d in selector if d not in dates]
        if missing:
            raise ValueError(f"dates outside calendar: {missing}")
        return list(selector)
    if selector == "all":
        return dates
    if selector in ("train", "val", "test"):
        return [d for d in dates if day_info(d, cfg).split == selector]
    raise ValueError(f"unknown day selector {selector!r}")
