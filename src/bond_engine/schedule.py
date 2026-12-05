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
from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from typing import List, Optional

from .calendar import BusinessCalendar, adjust
from .daycount import DayCount, get_day_count

__all__ = ["Period", "add_months", "is_end_of_month", "generate_schedule", "units_between"]

VALID_FREQUENCIES = (1, 2, 4, 12)


def is_end_of_month(d: date) -> bool:
    return d.day == _stdcal.monthrange(d.year, d.month)[1]


def add_months(d: date, months: int, eom: bool = False) -> date:
    """Shift ``d`` by ``months`` calendar months, clamping the day to the month length.

    With ``eom=True`` and ``d`` on a month end, the result is also a month end.
    """
    idx = d.year * 12 + (d.month - 1) + months
    y, m = divmod(idx, 12)
    m += 1
    if y < 1 or y > 9999:
        raise ValueError("date arithmetic out of range")
    last = _stdcal.monthrange(y, m)[1]
    day = last if (eom and is_end_of_month(d)) else min(d.day, last)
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
    if frequency not in VALID_FREQUENCIES:
        raise ValueError(f"frequency must be one of {VALID_FREQUENCIES}, got {frequency}")
    if maturity_date <= issue_date:
        raise ValueError("maturity_date must be after issue_date")
    if stub not in ("short", "long"):
        raise ValueError("stub must be 'short' or 'long'")
    dc = get_day_count(day_count) if isinstance(day_count, str) else day_count
    tenor = 12 // frequency
    use_eom = eom and is_end_of_month(maturity_date)

    if first_coupon_date is not None:
        if not (issue_date < first_coupon_date <= maturity_date):
            raise ValueError("first_coupon_date must be after issue_date and on/before maturity")
        boundary = first_coupon_date
    else:
        boundary = issue_date

    # Regular grid, generated backward from maturity.
    grid = [maturity_date]
    k = 1
    while True:
        d = add_months(maturity_date, -k * tenor, use_eom)
        if d < boundary or (d == boundary and first_coupon_date is None):
            break
        grid.append(d)
        k += 1
    grid.reverse()  # ascending, all > issue (or >= first coupon)

    if first_coupon_date is not None:
        if grid[0] != first_coupon_date:
            raise ValueError(
                f"first_coupon_date {first_coupon_date} is not on the regular grid rolled back "
                f"from maturity (nearest grid date {grid[0]})"
            )
        stub_start, stub_end = issue_date, first_coupon_date
        on_grid = add_months(first_coupon_date, -tenor, use_eom) == issue_date
    else:
        stub_start, stub_end = issue_date, grid[0]
        on_grid = add_months(grid[0], -tenor, use_eom) == issue_date
        if not on_grid and stub == "long" and len(grid) > 1:
            grid = grid[1:]
            stub_end = grid[0]

    dates = [stub_start] + grid
    if not on_grid and len(dates) > 2 and \
            _period_units(dates[0], dates[1], True, dc, frequency, use_eom, maturity_date) == 0:
        # A stub that is non-empty in calendar days but zero under the day count
        # (e.g. 30-Jan -> 31-Jan under 30/360) would pay nothing and have zero length:
        # fold it into the next period as a long stub.
        dates = [dates[0]] + dates[2:]

    periods: List[Period] = []
    for i in range(len(dates) - 1):
        s, e = dates[i], dates[i + 1]
        is_stub = (i == 0) and not on_grid
        units = _period_units(s, e, is_stub, dc, frequency, use_eom, maturity_date)
        if units <= 0:
            raise ValueError(f"degenerate period {s}..{e} under {dc.name}")
        pay = adjust(e, business_day_convention, calendar) if calendar is not None else e
        periods.append(Period(s, e, pay, units, is_stub))
    return periods
