"""Day-count conventions.

Every convention returns an exact ``fractions.Fraction`` year fraction so that
accrued interest can be computed without any floating-point error and then
rounded once, explicitly, to ``Decimal``.

New conventions are added with the :func:`register` decorator; nothing else in
the engine needs to change.
"""

from __future__ import annotations

import calendar as _stdcal
from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from typing import Callable, Dict, Optional

__all__ = [
    "DayCount",
    "get_day_count",
    "register",
    "available_day_counts",
    "is_last_day_of_feb",
]


def _is_leap(year: int) -> bool:
    return _stdcal.isleap(year)


def is_last_day_of_feb(d: date) -> bool:
    return d.month == 2 and d.day == (29 if _is_leap(d.year) else 28)


DayCountFn = Callable[[date, date, Optional[date], Optional[date], Optional[int]], Fraction]


@dataclass(frozen=True)
class DayCount:
    """A named day-count convention.

    ``fraction(start, end, ref_start, ref_end, frequency)`` returns the year
    fraction between ``start`` and ``end``.  ``ref_start``/``ref_end``/``frequency``
    are only used by conventions that need the coupon reference period
    (ACT/ACT ICMA).
    """

    name: str
    fn: DayCountFn
    needs_reference_period: bool = False

    def fraction(
        self,
        start: date,
        end: date,
        ref_start: Optional[date] = None,
        ref_end: Optional[date] = None,
        frequency: Optional[int] = None,
    ) -> Fraction:
        if end < start:
            raise ValueError(f"{self.name}: end date {end} is before start date {start}")
        return self.fn(start, end, ref_start, ref_end, frequency)


_REGISTRY: Dict[str, DayCount] = {}


def _norm(name: str) -> str:
    return name.upper().replace(" ", "").replace("_", "").replace("-", "")


def register(*names: str, needs_reference_period: bool = False):
    """Decorator registering a day-count function under one or more names."""

    def deco(fn: DayCountFn) -> DayCountFn:
        dc = DayCount(names[0], fn, needs_reference_period)
        for n in names:
            key = _norm(n)
            if key in _REGISTRY:
                raise ValueError(f"day count {n!r} already registered")
            _REGISTRY[key] = dc
        return fn

    return deco


def get_day_count(name: str) -> DayCount:
    try:
        return _REGISTRY[_norm(name)]
    except KeyError:
        raise ValueError(
            f"unknown day-count convention {name!r}; available: {available_day_counts()}"
        ) from None


def available_day_counts() -> list[str]:
    return sorted({dc.name for dc in _REGISTRY.values()})


def _days360(y1: int, m1: int, d1: int, y2: int, m2: int, d2: int) -> int:
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)


@register("30/360", "30/360 BOND BASIS", "BOND BASIS", "30/360 ISDA")
def _thirty_360_bond_basis(start, end, *_):
    """ISDA 2006 4.16(f): D1=31 -> 30; D2=31 -> 30 only if D1 (after adj.) is 30."""
    d1, d2 = start.day, end.day
    if d1 == 31:
        d1 = 30
    if d2 == 31 and d1 == 30:
        d2 = 30
    return Fraction(_days360(start.year, start.month, d1, end.year, end.month, d2), 360)


@register("30/360 US", "30U/360", "30/360 SIA")
def _thirty_360_us(start, end, *_):
    """SIA / US municipal 30/360 including the end-of-February rules."""
    d1, d2 = start.day, end.day
    if is_last_day_of_feb(start) and is_last_day_of_feb(end):
        d2 = 30
    if is_last_day_of_feb(start):
        d1 = 30
    if d2 == 31 and d1 >= 30:
        d2 = 30
    if d1 == 31:
        d1 = 30
    return Fraction(_days360(start.year, start.month, d1, end.year, end.month, d2), 360)


@register("30E/360", "EUROBOND BASIS", "30/360 ICMA")
def _thirty_e_360(start, end, *_):
    d1, d2 = min(start.day, 30), min(end.day, 30)
    return Fraction(_days360(start.year, start.month, d1, end.year, end.month, d2), 360)


@register("ACT/360", "ACTUAL/360", "A360")
def _act_360(start, end, *_):
    return Fraction((end - start).days, 360)


@register("ACT/365F", "ACT/365 FIXED", "ACTUAL/365F", "ACT/365", "A365F")
def _act_365f(start, end, *_):
    return Fraction((end - start).days, 365)


@register("ACT/ACT ISDA", "ACTUAL/ACTUAL ISDA", "ACT/ACT HISTORICAL")
def _act_act_isda(start, end, *_):
    if start == end:
        return Fraction(0)
    total = Fraction(0)
    cur = start
    while cur < end:
        year_end = date(cur.year + 1, 1, 1)
        seg_end = min(year_end, end)
        total += Fraction((seg_end - cur).days, 366 if _is_leap(cur.year) else 365)
        cur = seg_end
    return total


@register("ACT/ACT ICMA", "ACTUAL/ACTUAL ICMA", "ACT/ACT ISMA", "ACT/ACT BOND", needs_reference_period=True)
def _act_act_icma(start, end, ref_start, ref_end, frequency):
    """Days / (frequency x days in the reference coupon period).

    ``[start, end]`` must lie inside the reference period; stub periods are
    handled by :mod:`bond_engine.schedule` via notional regular periods.
    """
    if ref_start is None or ref_end is None or not frequency:
        raise ValueError("ACT/ACT ICMA requires ref_start, ref_end and frequency")
    ref_days = (ref_end - ref_start).days
    if ref_days <= 0:
        raise ValueError("ACT/ACT ICMA: empty reference period")
    return Fraction((end - start).days, frequency * ref_days)
