"""Business-day calendars and date-adjustment conventions.

A calendar is a set of weekend weekdays plus a pluggable holiday source:
explicit dates (e.g. loaded from a CSV published by the exchange / RBI) and/or
rule-based fixed-date holidays.  Calendars are looked up by name in a registry
so term sheets stay plain data.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from functools import lru_cache
from datetime import date, timedelta
from pathlib import Path
from typing import Callable, Dict, FrozenSet, Iterable, Tuple

__all__ = [
    "adjust_array",
    "BusinessCalendar",
    "BusinessDayConvention",
    "adjust",
    "get_calendar",
    "register_calendar",
    "load_holidays_csv",
    "available_calendars",
]


class BusinessDayConvention:
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"

    ALL = (UNADJUSTED, FOLLOWING, MODIFIED_FOLLOWING, PRECEDING, MODIFIED_PRECEDING)

    @classmethod
    def normalize(cls, name: str) -> str:
        key = name.upper().replace(" ", "_").replace("-", "_")
        aliases = {"F": cls.FOLLOWING, "MF": cls.MODIFIED_FOLLOWING, "P": cls.PRECEDING,
                   "MP": cls.MODIFIED_PRECEDING, "NONE": cls.UNADJUSTED}
        key = aliases.get(key, key)
        if key not in cls.ALL:
            raise ValueError(f"unknown business-day convention {name!r}; available: {cls.ALL}")
        return key


# A rule maps a year to the holidays it generates in that year.
HolidayRule = Callable[[int], Iterable[date]]


@dataclass(frozen=True)
class BusinessCalendar:
    name: str
    weekend: FrozenSet[int] = frozenset({5, 6})  # Saturday, Sunday (date.weekday())
    holidays: FrozenSet[date] = frozenset()
    rules: Tuple[HolidayRule, ...] = field(default=())

    def is_holiday(self, d: date) -> bool:
        if d in self.holidays:
            return True
        return any(d in _rule_dates(rule, d.year) for rule in self.rules)

    def is_business_day(self, d: date) -> bool:
        return d.weekday() not in self.weekend and not self.is_holiday(d)

    def next_business_day(self, d: date) -> date:
        while not self.is_business_day(d):
            d += timedelta(days=1)
        return d

    def previous_business_day(self, d: date) -> date:
        while not self.is_business_day(d):
            d -= timedelta(days=1)
        return d

    def add_business_days(self, d: date, n: int) -> date:
        """Move ``n`` business days forward (n >= 0) from ``d``. n=0 rolls to a business day."""
        if n < 0:
            raise ValueError("settlement lag must be non-negative")
        d = self.next_business_day(d)
        for _ in range(n):
            d = self.next_business_day(d + timedelta(days=1))
        return d

    def with_holidays(self, extra: Iterable[date], name: str | None = None) -> "BusinessCalendar":
        return BusinessCalendar(name or self.name, self.weekend, self.holidays | frozenset(extra), self.rules)


@lru_cache(maxsize=4096)
def _rule_dates(rule: HolidayRule, year: int) -> FrozenSet[date]:
    return frozenset(rule(year))


def adjust(d: date, convention: str, cal: BusinessCalendar) -> date:
    conv = BusinessDayConvention.normalize(convention)
    if conv == BusinessDayConvention.UNADJUSTED or cal.is_business_day(d):
        return d
    if conv == BusinessDayConvention.FOLLOWING:
        return cal.next_business_day(d)
    if conv == BusinessDayConvention.PRECEDING:
        return cal.previous_business_day(d)
    if conv == BusinessDayConvention.MODIFIED_FOLLOWING:
        f = cal.next_business_day(d)
        return f if f.month == d.month else cal.previous_business_day(d)
    # MODIFIED_PRECEDING
    p = cal.previous_business_day(d)
    return p if p.month == d.month else cal.next_business_day(d)


_NP_ROLL = {
    BusinessDayConvention.FOLLOWING: "forward",
    BusinessDayConvention.PRECEDING: "backward",
    BusinessDayConvention.MODIFIED_FOLLOWING: "modifiedfollowing",
    BusinessDayConvention.MODIFIED_PRECEDING: "modifiedpreceding",
}
_NP_YEARS = (1900, 2200)


@lru_cache(maxsize=64)
def _np_busdaycal(name: str):
    import numpy as np

    cal = get_calendar(name)
    mask = [0 if wd in cal.weekend else 1 for wd in range(7)]
    hol = set(cal.holidays)
    for rule in cal.rules:
        for y in range(*_NP_YEARS):
            hol.update(rule(y))
    return np.busdaycalendar(weekmask=mask, holidays=sorted(hol))


def adjust_array(dates, convention: str, calendar_name: str):
    """Vectorised :func:`adjust` for a ``datetime64[D]`` array (registered calendars)."""
    import numpy as np

    conv = BusinessDayConvention.normalize(convention)
    if conv == BusinessDayConvention.UNADJUSTED:
        return dates
    yrs = dates.astype("datetime64[Y]").astype(int) + 1970
    if len(yrs) and (yrs.min() < _NP_YEARS[0] + 1 or yrs.max() > _NP_YEARS[1] - 2):
        cal = get_calendar(calendar_name)   # outside the cached window: exact scalar path
        return np.array([adjust(d, conv, cal) for d in dates.astype(object)], dtype="datetime64[D]")
    return np.busday_offset(dates, 0, roll=_NP_ROLL[conv], busdaycal=_np_busdaycal(calendar_name.upper()))


def load_holidays_csv(path: str | Path) -> FrozenSet[date]:
    """Load holidays from a CSV whose first column is an ISO date (header optional)."""
    out = set()
    with open(path, newline="") as fh:
        for row in csv.reader(fh):
            if not row or row[0].startswith("#"):
                continue
            try:
                out.add(date.fromisoformat(row[0].strip()))
            except ValueError:
                if row[0].strip().lower() in {"date", "holiday"}:
                    continue
                raise ValueError(f"bad holiday date {row[0]!r} in {path}") from None
    return frozenset(out)


def _india_fixed_date_holidays(year: int) -> Tuple[date, ...]:
    # Fixed-date national / settlement holidays observed by Indian markets every year.
    # Lunar-calendar holidays (Diwali, Holi, Eid, ...) move each year and must be supplied
    # from the official list via load_holidays_csv(); we never hardcode them.
    return (
        date(year, 1, 26),   # Republic Day
        date(year, 5, 1),    # Maharashtra Day (Mumbai settlement holiday)
        date(year, 8, 15),   # Independence Day
        date(year, 10, 2),   # Gandhi Jayanti
        date(year, 12, 25),  # Christmas
    )


_CALENDARS: Dict[str, BusinessCalendar] = {}


def register_calendar(cal: BusinessCalendar) -> BusinessCalendar:
    _CALENDARS[cal.name.upper()] = cal
    return cal


def get_calendar(name: str) -> BusinessCalendar:
    try:
        return _CALENDARS[name.upper()]
    except KeyError:
        raise ValueError(f"unknown calendar {name!r}; available: {available_calendars()}") from None


def available_calendars() -> list[str]:
    return sorted(_CALENDARS)


register_calendar(BusinessCalendar("NONE", weekend=frozenset()))
register_calendar(BusinessCalendar("WEEKENDS"))
register_calendar(BusinessCalendar("IN", rules=(_india_fixed_date_holidays,)))
