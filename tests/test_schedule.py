from datetime import date
from fractions import Fraction as F

import pytest
from hypothesis import assume, given, settings, strategies as st

from bond_engine.calendar import get_calendar
from bond_engine.schedule import add_months, generate_schedule

D = date


def test_add_months_clamps_and_eom():
    assert add_months(D(2026, 8, 31), -6) == D(2026, 2, 28)
    assert add_months(D(2024, 8, 31), -6) == D(2024, 2, 29)
    assert add_months(D(2026, 2, 28), 6, eom=True) == D(2026, 8, 31)
    assert add_months(D(2026, 2, 28), 6, eom=False) == D(2026, 8, 28)
    assert add_months(D(2026, 1, 15), 13) == D(2027, 2, 15)


def test_regular_eom_schedule_no_day_drift():
    p = generate_schedule(D(2025, 8, 31), D(2030, 8, 31), 2, "30/360")
    assert len(p) == 10
    assert all(not x.is_stub and x.units == 1 for x in p)
    ends = [x.end for x in p]
    assert D(2026, 2, 28) in ends and D(2028, 2, 29) in ends and D(2029, 8, 31) in ends
    assert ends[-1] == D(2030, 8, 31)


def test_non_eom_schedule():
    p = generate_schedule(D(2025, 8, 30), D(2030, 8, 30), 2, "30/360", eom=False)
    assert [x.end for x in p][:3] == [D(2026, 2, 28), D(2026, 8, 30), D(2027, 2, 28)]


def test_short_first_stub_icma_notional():
    p = generate_schedule(D(2025, 10, 15), D(2030, 8, 31), 2, "ACT/ACT ICMA")
    assert p[0].is_stub and p[0].start == D(2025, 10, 15) and p[0].end == D(2026, 2, 28)
    assert p[0].units == F(136, 181)
    assert all(x.units == 1 for x in p[1:])


def test_long_first_stub():
    p = generate_schedule(D(2025, 10, 15), D(2030, 8, 31), 2, "ACT/ACT ICMA", stub="long")
    assert p[0].end == D(2026, 8, 31)
    assert p[0].units == 1 + F(136, 181)


def test_explicit_first_coupon_long_stub_act365():
    p = generate_schedule(D(2025, 1, 10), D(2030, 6, 30), 2, "ACT/365F",
                          first_coupon_date=D(2025, 12, 31))
    assert p[0].end == D(2025, 12, 31) and p[0].is_stub
    assert p[0].units == 2 * F((D(2025, 12, 31) - D(2025, 1, 10)).days, 365)
    assert p[0].units > 1


def test_first_coupon_off_grid_rejected():
    with pytest.raises(ValueError, match="not on the regular grid"):
        generate_schedule(D(2025, 1, 10), D(2030, 6, 30), 2, first_coupon_date=D(2025, 11, 30))


@pytest.mark.parametrize("kwargs", [
    dict(issue_date=D(2030, 1, 1), maturity_date=D(2025, 1, 1), frequency=2),
    dict(issue_date=D(2025, 1, 1), maturity_date=D(2030, 1, 1), frequency=3),
    dict(issue_date=D(2025, 1, 1), maturity_date=D(2030, 1, 1), frequency=2, stub="middle"),
])
def test_invalid_rejected(kwargs):
    with pytest.raises(ValueError):
        generate_schedule(**kwargs)


def test_payment_dates_adjusted_accrual_dates_not():
    cal = get_calendar("WEEKENDS")
    p = generate_schedule(D(2025, 7, 31), D(2026, 1, 31), 2, calendar=cal,
                          business_day_convention="MODIFIED_FOLLOWING")
    assert p[-1].end == D(2026, 1, 31)
    assert p[-1].pay_date == D(2026, 1, 30)


def test_hundred_year_bond():
    p = generate_schedule(D(2026, 1, 15), D(2126, 1, 15), 2, "30/360")
    assert len(p) == 200 and all(x.units == 1 for x in p)


@settings(max_examples=200, deadline=None)
@given(
    issue=st.dates(min_value=D(2000, 1, 1), max_value=D(2040, 12, 31)),
    years=st.integers(1, 40), extra_days=st.integers(0, 364),
    freq=st.sampled_from([1, 2, 4, 12]),
    dc=st.sampled_from(["30/360", "30E/360", "ACT/360", "ACT/365F", "ACT/ACT ISDA", "ACT/ACT ICMA"]),
    stub=st.sampled_from(["short", "long"]), eom=st.booleans(),
)
def test_schedule_properties(issue, years, extra_days, freq, dc, stub, eom):
    from datetime import timedelta
    mat = add_months(issue, 12 * years) + timedelta(days=extra_days)
    assume(mat > issue)
    p = generate_schedule(issue, mat, freq, dc, stub=stub, eom=eom)
    assert p[0].start == issue and p[-1].end == mat
    for a, b in zip(p, p[1:]):
        assert a.end == b.start and a.start < a.end
    assert all(x.units == 1 for x in p if not x.is_stub)
    assert all(x.units > 0 for x in p)
    assert sum(1 for x in p if x.is_stub) <= 1 and (not p[0].is_stub or True)


# ---------------------------------------------------------------- O(1) shape vs naive oracle
from bond_engine.schedule import schedule_shape  # noqa: E402
from reference_schedule import reference_periods  # noqa: E402


@settings(max_examples=300, deadline=None)
@given(
    issue=st.dates(min_value=D(2000, 1, 1), max_value=D(2040, 12, 31)),
    months=st.integers(1, 12 * 60), extra_days=st.integers(-40, 40),
    freq=st.sampled_from([1, 2, 4, 12]),
    dc=st.sampled_from(["30/360", "30/360 US", "30E/360", "ACT/360", "ACT/365F", "ACT/ACT ISDA", "ACT/ACT ICMA"]),
    stub=st.sampled_from(["short", "long"]), eom=st.booleans(), data=st.data(),
)
def test_shape_matches_naive_reference(issue, months, extra_days, freq, dc, stub, eom, data):
    from datetime import timedelta
    mat = add_months(issue, months) + timedelta(days=extra_days)
    assume(mat > issue)
    fast = [(p.start, p.end, p.units, p.is_stub)
            for p in generate_schedule(issue, mat, freq, dc, stub=stub, eom=eom)]
    assert fast == reference_periods(issue, mat, freq, dc, stub=stub, eom=eom)
    shape = schedule_shape(issue, mat, freq, dc, stub=stub, eom=eom)
    # locate() agrees with a linear scan for a random date in the bond's life
    d = data.draw(st.dates(min_value=issue, max_value=mat - timedelta(days=1)))
    i = shape.locate(d)
    assert fast[i][0] <= d < fast[i][1]
