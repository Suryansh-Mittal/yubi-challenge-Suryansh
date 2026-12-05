from datetime import date
from decimal import Decimal

import numpy as np
import pytest
from hypothesis import assume, given

from bond_engine.models import TermSheet
from bond_engine.pricing import compile_bond, pack, price_from_yield_matrix
from bond_engine.risk import risk, risk_matrix
from strategies import bond_and_settle, term_sheets, yields

D = date


@given(bond_and_settle(), yields)
def test_risk_invariants(bs, y):
    ts, settle = bs
    b = compile_bond(ts, settle)
    cf, tt, f = pack([b])
    r = {k: v[0] for k, v in risk_matrix(cf, tt, f, np.array([y])).items()}
    assume(1e-3 < r["dirty"] < 1e7)
    t_years = float(b.times[-1]) / ts.frequency
    assert r["convexity"] > 0                                  # option-free bonds are convex
    assert 0 <= r["macaulay"] <= t_years * (1 + 1e-12)          # weighted-average time
    assert r["dv01"] > 0
    assert r["modified"] == pytest.approx(r["macaulay"] / (1 + y / ts.frequency), rel=1e-12)
    # analytic vs bump-and-reprice (central difference, error O(h^2))
    assert r["effective_duration"] == pytest.approx(r["modified"], rel=2e-4, abs=1e-7)
    assert r["effective_convexity"] == pytest.approx(r["convexity"], rel=2e-3, abs=2e-3)


@given(term_sheets(coupon=Decimal(0)), yields)
def test_zero_coupon_macaulay_equals_maturity(ts, y):
    b = compile_bond(ts, ts.issue_date)
    rm = risk(ts, ts.issue_date, y)
    assert rm.macaulay == pytest.approx(float(b.times[-1]) / ts.frequency, rel=1e-12)


def test_dv01_matches_one_bp_reprice():
    ts = TermSheet("R", Decimal(100), Decimal("0.0725"), 2, D(2024, 6, 15), D(2034, 6, 15))
    s, y = D(2026, 2, 3), 0.071
    cf, tt, f = pack([compile_bond(ts, s)])
    p_dn = price_from_yield_matrix(cf, tt, f, np.array([y - 1e-4]))[0]
    p_up = price_from_yield_matrix(cf, tt, f, np.array([y + 1e-4]))[0]
    assert risk(ts, s, y).dv01 == pytest.approx((p_dn - p_up) / 2, rel=1e-6)


def test_par_bond_textbook_duration():
    # 10y 8% semi-annual par bond at 8%: Macaulay = (1.04/0.04)(1 - 1/1.04^20)/2 years
    ts = TermSheet("T", Decimal(100), Decimal("0.08"), 2, D(2026, 1, 15), D(2036, 1, 15))
    rm = risk(ts, D(2026, 1, 15), 0.08)
    expected = (1.04 / 0.04) * (1 - 1 / 1.04 ** 20) / 2
    assert rm.macaulay == pytest.approx(expected, rel=1e-12)
    assert rm.modified == pytest.approx(expected / 1.04, rel=1e-12)


def test_longer_bond_has_higher_duration_and_convexity():
    s = D(2026, 1, 15)
    a = risk(TermSheet("A", Decimal(100), Decimal("0.07"), 2, s, D(2031, 1, 15)), s, 0.07)
    b = risk(TermSheet("B", Decimal(100), Decimal("0.07"), 2, s, D(2056, 1, 15)), s, 0.07)
    assert b.modified > a.modified and b.convexity > a.convexity
