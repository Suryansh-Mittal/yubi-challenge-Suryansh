"""Shared Hypothesis strategies: random but *valid* term sheets, settlements and yields."""

from datetime import date, timedelta
from decimal import Decimal

from hypothesis import strategies as st

from bond_engine.models import TermSheet
from bond_engine.schedule import add_months

DAY_COUNTS = ["30/360", "30/360 US", "30E/360", "ACT/360", "ACT/365F", "ACT/ACT ISDA", "ACT/ACT ICMA"]


@st.composite
def term_sheets(draw, max_years=100, coupon=None):
    issue = draw(st.dates(min_value=date(1995, 1, 1), max_value=date(2040, 12, 31)))
    years = draw(st.integers(1, max_years))
    mat = add_months(issue, 12 * years) + timedelta(days=draw(st.integers(0, 200)))
    rate = coupon if coupon is not None else Decimal(draw(st.integers(0, 2000))) / Decimal(10000)
    return TermSheet(
        bond_id="H",
        face=Decimal(draw(st.sampled_from([100, 1000, 100000, 10000000]))),
        coupon_rate=rate,
        frequency=draw(st.sampled_from([1, 2, 4, 12])),
        issue_date=issue,
        maturity_date=mat,
        day_count=draw(st.sampled_from(DAY_COUNTS)),
        stub=draw(st.sampled_from(["short", "long"])),
        eom=draw(st.booleans()),
        business_day_convention=draw(st.sampled_from(["FOLLOWING", "MODIFIED_FOLLOWING", "PRECEDING"])),
    )


@st.composite
def bond_and_settle(draw, **kw):
    ts = draw(term_sheets(**kw))
    span = (ts.maturity_date - ts.issue_date).days
    settle = ts.issue_date + timedelta(days=draw(st.integers(0, span - 1)))
    return ts, settle


yields = st.floats(min_value=-0.03, max_value=0.35, allow_nan=False, allow_infinity=False)
