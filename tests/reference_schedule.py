"""Deliberately naive reference schedule: materialise every grid date in a loop.

Used only as a test oracle for the O(1) ``schedule_shape`` implementation.
"""

from datetime import date
from fractions import Fraction

from bond_engine.daycount import get_day_count
from bond_engine.schedule import add_months, is_end_of_month


def reference_periods(issue, maturity, freq, day_count, first_coupon=None, stub="short", eom=True):
    dc = get_day_count(day_count)
    tenor = 12 // freq
    roll = eom and is_end_of_month(maturity)
    grid = []
    k = 0
    while True:
        d = add_months(maturity, -k * tenor, roll)
        if first_coupon is not None and d < first_coupon:
            break
        if first_coupon is None and d <= issue:
            break
        grid.append(d)
        k += 1
    on_grid = add_months(maturity, -k * tenor, roll) == issue
    grid.reverse()
    if first_coupon is not None:
        assert grid[0] == first_coupon
    elif not on_grid and stub == "long" and len(grid) > 1:
        grid = grid[1:]

    def stub_units(s, e):
        if dc.needs_reference_period:
            units, j = Fraction(0), 0
            # count notional periods back from e on the maturity-anchored grid
            months_back = (maturity.year * 12 + maturity.month) - (e.year * 12 + e.month)
            j = months_back // tenor
            while True:
                hi = add_months(maturity, -j * tenor, roll)
                lo = add_months(maturity, -(j + 1) * tenor, roll)
                if lo <= s:
                    return units + Fraction((hi - s).days, (hi - lo).days)
                units += 1
                j += 1
        return freq * dc.fraction(s, e)

    dates = [issue] + grid
    if not on_grid and len(dates) > 2 and stub_units(dates[0], dates[1]) == 0:
        dates = [dates[0]] + dates[2:]
    out = []
    for i in range(len(dates) - 1):
        is_stub = i == 0 and not on_grid
        out.append((dates[i], dates[i + 1], stub_units(dates[i], dates[i + 1]) if is_stub else Fraction(1), is_stub))
    return out
