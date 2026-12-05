"""Coupon schedule generation.

Dates are generated *backward from maturity* in whole multiples of the coupon
tenor (``maturity - k * 12/f months``), never by repeatedly stepping from the
previous date, so day-of-month never drifts (31-Aug -> 28-Feb -> 31-Aug, not
28-Aug).  Any leftover at the front becomes a stub:

* short first stub (default) when the issue date is not on the regular grid;
* long first stub when ``stub="long"`` or when an explicit ``first_coupon_date``
  is more than one tenor after issue.

Every period carries ``units``: its length measured in regular coupon periods.
A regular period is exactly 1.  Stubs are measured with ICMA notional periods
for ACT/ACT ICMA and as ``frequency * day_count_fraction`` otherwise.  Pricing
discounts on this "period-units" time axis and pays ``face * rate / f * units``.
Accrual and discounting use *unadjusted* dates (street convention for fixed-rate
bonds); payment dates are adjusted with the business-day convention.
"""

from __future__ import annotations

import calendar as _stdcal
from dataclasses import dataclass, replace
from functools import lru_cache
from datetime import date
from fractions import Fraction
from typing import List, Optional

from .calendar import BusinessCalendar, adjust
from .daycount import DayCount, get_day_count

__all__ = ["Period", "ScheduleShape", "schedule_shape", "add_months", "is_end_of_month",
           "generate_schedule", "units_between"]

VALID_FREQUENCIES = (1, 2, 4, 12)


def is_end_of_month(d: date) -> bool:
    return d.day == days_in_month(d.year, d.month)


def days_in_month(y: int, m: int) -> int:
    if m == 2:
        return 29 if (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)) else 28
    return 30 if m in (4, 6, 9, 11) else 31


@lru_cache(maxsize=1 << 17)
def add_months(d: date, months: int, eom: bool = False) -> date:
    """Shift ``d`` by ``months`` calendar months, clamping the day to the month length.

    With ``eom=True`` and ``d`` on a month end, the result is also a month end.
    """
    idx = d.year * 12 + (d.month - 1) + months
    y, m = divmod(idx, 12)
    m += 1
    if y < 1 or y > 9999:
        raise ValueError("date arithmetic out of range")
    last = days_in_month(y, m)
    day = last if (eom and d.day == days_in_month(d.year, d.month)) else min(d.day, last)
    return date(y, m, day)


@dataclass(frozen=True)
class Period:
    start: date        # accrual start (unadjusted)
    end: date          # accrual end (unadjusted)
    pay_date: date     # end adjusted by business-day convention
    units: Fraction    # length in regular coupon periods (1 for a regular period)
    is_stub: bool


def _months_between(a: date, b: date) -> int:
    return (b.year * 12 + b.month) - (a.year * 12 + a.month)


def _notional_units(start: date, end: date, tenor: int, eom: bool, anchor: date) -> Fraction:
    """ICMA: number of notional regular periods in [start, end], counted backward from end.

    Notional dates are rolled from ``anchor`` (the maturity) in whole tenors, exactly
    like the real schedule, so they line up with it even when day-of-month was clamped
    (e.g. maturity 31-May: 30-Nov, 31-May, not 30-Nov -> 30-May).
    """
    if start >= end:
        return Fraction(0)
    k0 = _months_between(end, anchor) // tenor
    units = Fraction(0)
    k = k0
    while True:
        hi = add_months(anchor, -k * tenor, eom)
        lo = add_months(anchor, -(k + 1) * tenor, eom)
        if lo <= start:
            return units + Fraction((hi - start).days, (hi - lo).days)
        units += 1
        k += 1


def units_between(
    start: date,
    d: date,
    period: Period,
    day_count: DayCount,
    frequency: int,
    eom: bool,
    anchor: date,
) -> Fraction:
    """Elapsed period-units from ``period.start`` to ``d`` (start <= d <= end).

    ``anchor`` is the maturity date the schedule was rolled back from.
    """
    if not (period.start <= d <= period.end):
        raise ValueError(f"date {d} outside period {period.start}..{period.end}")
    if not period.is_stub:
        # regular period: share of the period elapsed under the bond's day count
        # (for ACT/ACT ICMA the period itself is the reference period -> days/days)
        full = day_count.fraction(period.start, period.end, period.start, period.end, frequency)
        return day_count.fraction(period.start, d, period.start, period.end, frequency) / full
    if day_count.needs_reference_period:
        tenor = 12 // frequency
        return period.units - _notional_units(d, period.end, tenor, eom, anchor)
    return frequency * day_count.fraction(period.start, d)


def _period_units(start: date, end: date, is_stub: bool, day_count: DayCount,
                  frequency: int, eom: bool, anchor: date) -> Fraction:
    if not is_stub:
        return Fraction(1)
    if day_count.needs_reference_period:
        return _notional_units(start, end, 12 // frequency, eom, anchor)
    return frequency * day_count.fraction(start, end)


@dataclass(frozen=True)
class ScheduleShape:
    """O(1) description of a whole schedule.

    Grid dates are ``g(k) = maturity - k * tenor`` (k = 0 is maturity).  There are
    ``m + 1`` periods: period 0 is ``[issue, g(m)]`` (a stub unless ``on_grid``) and
    period ``i >= 1`` is ``[g(m-i+1), g(m-i)]``, always regular.  Nothing is
    materialised, so locating the current period of a 100-year monthly bond costs
    the same as for a 1-year bond.
    """

    issue: date
    maturity: date
    frequency: int
    tenor: int
    roll_eom: bool
    m: int
    on_grid: bool
    first_units: Fraction
    day_count: DayCount

    @property
    def n_periods(self) -> int:
        return self.m + 1

    def grid(self, k: int) -> date:
        return add_months(self.maturity, -k * self.tenor, self.roll_eom)

    def period(self, i: int) -> Period:
        """Period ``i`` (0-based) with unadjusted pay date."""
        if i == 0:
            e = self.grid(self.m)
            return Period(self.issue, e, e, self.first_units, not self.on_grid)
        if not 0 < i <= self.m:
            raise IndexError(i)
        k = self.m - i
        e = self.grid(k)
        return Period(self.grid(k + 1), e, e, Fraction(1), False)

    def locate(self, d: date) -> int:
        """Index of the period with ``start <= d < end`` (issue <= d < maturity)."""
        if not self.issue <= d < self.maturity:
            raise ValueError(f"date {d} outside {self.issue}..{self.maturity}")
        if d < self.grid(self.m):
            return 0
        # find k with g(k+1) <= d < g(k); estimate from the month count, then correct
        k = max(0, min(self.m - 1, _months_between(d, self.maturity) // self.tenor))
        while k > 0 and self.grid(k) <= d:
            k -= 1
        while self.grid(k + 1) > d:
            k += 1
        return self.m - k


def schedule_shape(
    issue_date: date,
    maturity_date: date,
    frequency: int,
    day_count: str | DayCount = "30/360",
    first_coupon_date: Optional[date] = None,
    stub: str = "short",
    eom: bool = True,
) -> ScheduleShape:
    if frequency not in VALID_FREQUENCIES:
        raise ValueError(f"frequency must be one of {VALID_FREQUENCIES}, got {frequency}")
    if maturity_date <= issue_date:
        raise ValueError("maturity_date must be after issue_date")
    if stub not in ("short", "long"):
        raise ValueError("stub must be 'short' or 'long'")
    dc = get_day_count(day_count) if isinstance(day_count, str) else day_count
    tenor = 12 // frequency
    roll_eom = eom and is_end_of_month(maturity_date)

    def g(k: int) -> date:
        return add_months(maturity_date, -k * tenor, roll_eom)

    if first_coupon_date is not None:
        if not (issue_date < first_coupon_date <= maturity_date):
            raise ValueError("first_coupon_date must be after issue_date and on/before maturity")
        inside = lambda d: d >= first_coupon_date  # noqa: E731
    else:
        inside = lambda d: d > issue_date  # noqa: E731

    # m = largest k whose grid date is still inside (g(0) = maturity always is)
    m = max(0, _months_between(first_coupon_date or issue_date, maturity_date) // tenor)
    while m > 0 and not inside(g(m)):
        m -= 1
    while inside(g(m + 1)):
        m += 1

    on_grid = g(m + 1) == issue_date
    if first_coupon_date is not None:
        if g(m) != first_coupon_date:
            raise ValueError(
                f"first_coupon_date {first_coupon_date} is not on the regular grid rolled back "
                f"from maturity (nearest grid date {g(m)})"
            )
    elif not on_grid and stub == "long" and m > 0:
        m -= 1                                  # merge the short stub into the next period

    first_units = _period_units(issue_date, g(m), not on_grid, dc, frequency, roll_eom, maturity_date)
    if first_units == 0 and not on_grid and m > 0:
        # A stub that is non-empty in calendar days but zero under the day count
        # (e.g. 30-Jan -> 31-Jan under 30/360) would pay nothing and have zero length:
        # fold it into the next period as a long stub.
        m -= 1
        first_units = _period_units(issue_date, g(m), True, dc, frequency, roll_eom, maturity_date)
    if first_units <= 0:
        raise ValueError(f"degenerate first period {issue_date}..{g(m)} under {dc.name}")
    return ScheduleShape(issue_date, maturity_date, frequency, tenor, roll_eom, m, on_grid,
                         first_units, dc)


def generate_schedule(
    issue_date: date,
    maturity_date: date,
    frequency: int,
    day_count: str | DayCount = "30/360",
    first_coupon_date: Optional[date] = None,
    stub: str = "short",
    eom: bool = True,
    calendar: Optional[BusinessCalendar] = None,
    business_day_convention: str = "UNADJUSTED",
) -> List[Period]:
    """Materialise every period (with business-day-adjusted pay dates)."""
    shape = schedule_shape(issue_date, maturity_date, frequency, day_count, first_coupon_date, stub, eom)
    periods = []
    for i in range(shape.n_periods):
        p = shape.period(i)
        if calendar is not None:
            p = replace(p, pay_date=adjust(p.end, business_day_convention, calendar))
        periods.append(p)
    return periods
