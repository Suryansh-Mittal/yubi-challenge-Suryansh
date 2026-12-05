from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction as F

import numpy as np
import pytest
from hypothesis import assume, given, strategies as st

from bond_engine.models import MarketQuote, TermSheet, from_preset
from bond_engine.pricing import (accrued_interest, clean_price, compile_bond,
                                 dirty_price, pack, price_from_yield_matrix,
                                 solve_yield_matrix, yield_from_clean_price)
from bond_engine.schedule import generate_schedule
from strategies import bond_and_settle, term_sheets, yields

D = date


def excel_bond(**kw):
    base = dict(bond_id="XL", face=Decimal(100), coupon_rate=Decimal("0.0575"), frequency=2,
                issue_date=D(2007, 11, 15), maturity_date=D(2017, 11, 15), day_count="30/360 US",
                business_day_convention="UNADJUSTED")
    base.update(kw)
    return TermSheet(**base)


# ---------------------------------------------------------------- reference values
def test_matches_excel_price_reference():
    # Microsoft Excel PRICE() documentation example: 94.63436162
    p = clean_price(excel_bond(), D(2008, 2, 15), 0.065)
    assert abs(p - Decimal("94.63436162")) < Decimal("5e-9")


def test_matches_excel_yield_reference():
    # Microsoft Excel YIELD() documentation example: price 95.04287 -> yield 6.5%.
    # The quoted price is rounded to 5 dp, so the exact yield differs from 0.065 by ~1e-8.
    ts = excel_bond(maturity_date=D(2016, 11, 15))
    y = yield_from_clean_price(ts, D(2008, 2, 15), "95.04287")
    assert abs(y - 0.065) < 1e-7
    assert clean_price(ts, D(2008, 2, 15), 0.065).quantize(Decimal("1e-5")) == Decimal("95.04287")
    assert abs(clean_price(ts, D(2008, 2, 15), y) - Decimal("95.04287")) < Decimal("1e-9")


def test_hand_computed_accrued():
    # 30/360 US: 15-Nov-2007 -> 15-Feb-2008 = 90 days of 180 => half a coupon of 2.875
    assert accrued_interest(excel_bond(), D(2008, 2, 15)) == Decimal("1.4375000000")


# ---------------------------------------------------------------- invariants (property-based)
@given(bond_and_settle(), yields)
def test_price_yield_price_round_trip(bs, y):
    ts, settle = bs
    b = compile_bond(ts, settle)
    cf, tt, f = pack([b])
    p0 = price_from_yield_matrix(cf, tt, f, np.array([y]))
    assume(1e-3 < p0[0] < 1e7)
    ys, it, ok = solve_yield_matrix(cf, tt, f, p0)
    assert ok[0], (ts, settle, y)
    p1 = price_from_yield_matrix(cf, tt, f, ys)
    assert abs(p1[0] - p0[0]) < 1e-9 * max(1.0, p0[0] / 100.0)
    assert it[0] <= 20  # safeguarded Newton: quadratic convergence, no bisection crawl


@given(bond_and_settle(), yields)
def test_dirty_equals_clean_plus_accrued_exactly(bs, y):
    ts, settle = bs
    assert dirty_price(ts, settle, y) == clean_price(ts, settle, y) + accrued_interest(ts, settle)


@given(bond_and_settle(), yields, st.floats(1e-6, 0.05))
def test_price_strictly_decreasing_in_yield(bs, y, dy):
    ts, settle = bs
    b = compile_bond(ts, settle)
    cf, tt, f = pack([b])
    p0 = price_from_yield_matrix(cf, tt, f, np.array([y]))[0]
    p1 = price_from_yield_matrix(cf, tt, f, np.array([y + dy]))[0]
    assert p0 > p1


@given(bond_and_settle())
def test_accrued_bounds(bs):
    ts, settle = bs
    b = compile_bond(ts, settle)
    assert 0 <= b.accrued_amount <= b.current_coupon
    assert 0 <= b.accrual_fraction <= 1  # 30/360 US can reach 1 a day early (Feb-EOM rule)


@given(term_sheets(max_years=40), st.data())
def test_accrued_zero_on_coupon_dates(ts, data):
    periods = generate_schedule(ts.issue_date, ts.maturity_date, ts.frequency, ts.day_count,
                                stub=ts.stub, eom=ts.eom)
    assume(len(periods) > 1)
    p = data.draw(st.sampled_from(periods[:-1]))
    assert compile_bond(ts, p.end).accrued_amount == 0
    assert accrued_interest(ts, p.end) == 0


@given(term_sheets(max_years=60), st.data())
def test_par_on_coupon_date_when_yield_equals_coupon(ts, data):
    periods = generate_schedule(ts.issue_date, ts.maturity_date, ts.frequency, ts.day_count,
                                stub=ts.stub, eom=ts.eom)
    assume(len(periods) > 1)
    p = data.draw(st.sampled_from(periods[:-1]))
    price = dirty_price(ts, p.end, float(ts.coupon_rate))
    assert abs(price - 100) < Decimal("1e-9")


@given(term_sheets(coupon=Decimal(0)), yields)
def test_zero_coupon_closed_form(ts, y):
    b = compile_bond(ts, ts.issue_date)
    n = float(b.times[-1])
    expected = 100.0 / (1 + y / ts.frequency) ** n
    assert len(b.amounts) == 1 or all(a == 0 for a in b.amounts[:-1])
    assert abs(float(dirty_price(ts, ts.issue_date, y)) - expected) <= 1e-9 * max(1.0, expected / 100)


@given(term_sheets())
def test_undiscounted_cashflows_sum_to_face_plus_coupons(ts):
    b = compile_bond(ts, ts.issue_date)
    periods = generate_schedule(ts.issue_date, ts.maturity_date, ts.frequency, ts.day_count,
                                stub=ts.stub, eom=ts.eom)
    coupons = sum(F(ts.face) * F(ts.coupon_rate) / ts.frequency * p.units for p in periods)
    assert sum(b.amounts) == F(ts.face) + coupons


def test_undiscounted_hand_example():
    ts = TermSheet("H", Decimal(1000), Decimal("0.08"), 2, D(2025, 1, 15), D(2030, 1, 15))
    assert sum(compile_bond(ts, D(2025, 1, 15)).amounts) == 1400


# ---------------------------------------------------------------- edge cases
def test_settle_on_coupon_date_excludes_that_coupon():
    ts = excel_bond()
    b = compile_bond(ts, D(2008, 5, 15))
    assert b.accrued_amount == 0
    assert b.times[0] == 1 and len(b.amounts) == 19


def test_settle_one_day_before_maturity():
    ts = excel_bond()
    s = D(2017, 11, 14)
    b = compile_bond(ts, s)
    assert len(b.amounts) == 1
    assert b.times[0] == F(1, 180)
    ai = accrued_interest(ts, s)
    assert ai == Decimal("2.8590277778")  # 179/180 * 2.875
    y = yield_from_clean_price(ts, s, Decimal("99.99"))
    assert abs(clean_price(ts, s, y) - Decimal("99.99")) < Decimal("1e-9")


def test_negative_yield():
    ts = from_preset("EUR_CORP", bond_id="NEG", face=Decimal(100), coupon_rate=Decimal("0.001"),
                     issue_date=D(2020, 3, 1), maturity_date=D(2030, 3, 1))
    s = D(2021, 6, 1)
    p = clean_price(ts, s, -0.005)
    assert p > 100
    assert abs(yield_from_clean_price(ts, s, p) + 0.005) < 1e-11


def test_hundred_year_bond_round_trip():
    ts = from_preset("IN_GSEC", bond_id="C100", face=Decimal(100), coupon_rate=Decimal("0.0725"),
                     issue_date=D(2026, 1, 15), maturity_date=D(2126, 1, 15))
    s = D(2026, 3, 3)
    for y in (0.0001, 0.0725, 0.2):
        p = clean_price(ts, s, y)
        assert abs(yield_from_clean_price(ts, s, p) - y) < 1e-11


def test_stub_period_accrual_icma():
    ts = TermSheet("S", Decimal(100), Decimal("0.06"), 2, D(2025, 10, 15), D(2030, 8, 31),
                   day_count="ACT/ACT ICMA")
    b = compile_bond(ts, D(2025, 12, 15))
    # first coupon = 3 * 136/181; accrued = 3 * 61/181 (Oct15->Dec15 = 61 days of a 181-day notional period)
    assert b.current_coupon == 3 * F(136, 181)
    assert b.accrued_amount == 3 * F(61, 181)


def test_unreachable_price_rejected():
    with pytest.raises(ValueError, match="no yield"):
        yield_from_clean_price(excel_bond(), D(2008, 2, 15), Decimal("1000000"))


@pytest.mark.parametrize("settle", [D(2007, 11, 14), D(2017, 11, 15), D(2018, 1, 1)])
def test_settlement_outside_life_rejected(settle):
    with pytest.raises(ValueError):
        compile_bond(excel_bond(), settle)


@pytest.mark.parametrize("bad", [
    dict(face=Decimal(-1)), dict(coupon_rate=Decimal("7.5")), dict(frequency=3),
    dict(maturity_date=D(2007, 1, 1)), dict(day_count="ACT/999"), dict(face="abc"),
    dict(business_day_convention="SIDEWAYS"), dict(calendar="MARS"), dict(settlement_lag=-1),
    dict(currency="RUPEES"), dict(bond_id=""), dict(face=float("nan")),
])
def test_invalid_term_sheets_rejected(bad):
    with pytest.raises(ValueError):
        excel_bond(**bad)


@pytest.mark.parametrize("bad", [
    dict(trade_date=D(2026, 1, 1)),  # neither price nor yield
    dict(trade_date=D(2026, 1, 1), clean_price=100, ytm=0.05),
    dict(clean_price=100),           # no date
    dict(trade_date=D(2026, 1, 1), clean_price=-5),
    dict(trade_date=D(2026, 1, 1), ytm=7),
])
def test_invalid_quotes_rejected(bad):
    with pytest.raises(ValueError):
        MarketQuote("Q", **bad)


def test_float_inputs_are_not_binary_expanded():
    ts = excel_bond(coupon_rate=0.0575)
    assert ts.coupon_rate == Decimal("0.0575")
