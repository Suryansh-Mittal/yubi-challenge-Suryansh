import math
from datetime import date
from decimal import Decimal

import numpy as np
import pytest
from hypothesis import assume, given, strategies as st

from bond_engine.batch import price_batch
from bond_engine.cli import main
from bond_engine.curve import (ZeroCurve, curve_pv_matrix, load_curve_csv, nelson_siegel_curve,
                               solve_spread_matrix, write_curve_csv)
from bond_engine.datagen import generate, sample_curve
from bond_engine.models import MarketQuote, TermSheet
from bond_engine.pricing import compile_bond, pack, pay_dates_array
from strategies import bond_and_settle

D = date
CURVE = nelson_siegel_curve(0.07, -0.012, 0.01, 2.0)


def tau_of(b, t):
    return np.array([max(0, (d - b.settle).days) / 365.0 for d in b.pay_dates(t)])


# ---------------------------------------------------------------- curve object
@pytest.mark.parametrize("tenors,rates", [
    ((), ()), ((1, 2), (0.05,)), ((2, 1), (0.05, 0.05)), ((0, 1), (0.05, 0.05)),
    ((1, 1), (0.05, 0.05)), ((1, 2), (0.05, float("nan"))), ((1,), (2.0,)),
])
def test_invalid_curves_rejected(tenors, rates):
    with pytest.raises(ValueError):
        ZeroCurve(tenors, rates)


def test_interpolation_linear_with_flat_extrapolation():
    c = ZeroCurve((1, 3), (0.04, 0.06))
    assert c.zero([0.5, 1, 2, 3, 10]).tolist() == [0.04, 0.04, 0.05, 0.06, 0.06]


def test_curve_csv_round_trip(tmp_path):
    write_curve_csv(tmp_path / "c.csv", CURVE)
    assert load_curve_csv(tmp_path / "c.csv") == CURVE
    (tmp_path / "bad.csv").write_text("tenor,rate\n1,0.05\n")
    with pytest.raises(ValueError, match="tenor_years"):
        load_curve_csv(tmp_path / "bad.csv")


# ---------------------------------------------------------------- invariants
@given(bond_and_settle(max_years=60), st.floats(-0.02, 0.15), st.floats(-0.03, 0.05))
def test_curve_price_matches_independent_closed_form(bs, r, s):
    ts, settle = bs
    b = compile_bond(ts, settle)
    cf, _, _ = pack([b])
    tau = tau_of(b, ts)[None, :]
    flat = ZeroCurve((1.0,), (r,))
    p, _ = curve_pv_matrix(cf, tau, flat.zero(tau), np.array([s]))
    expected = math.fsum(float(a) * 100 / float(ts.face) * math.exp(-(r + s) * t)
                         for a, t in zip(b.amounts, tau[0]))
    assert p[0] == pytest.approx(expected, rel=1e-12)


@given(bond_and_settle(max_years=60), st.floats(-0.05, 0.3))
def test_z_spread_round_trip_and_monotone(bs, s0):
    ts, settle = bs
    b = compile_bond(ts, settle)
    cf, _, _ = pack([b])
    tau = tau_of(b, ts)[None, :]
    z = CURVE.zero(tau)
    target, _ = curve_pv_matrix(cf, tau, z, np.array([s0]))
    assume(target[0] > 1e-6)
    s = solve_spread_matrix(cf, tau, z, target)
    assert abs(s[0] - s0) < 1e-9 or abs(curve_pv_matrix(cf, tau, z, s)[0][0] - target[0]) < 1e-9
    p_up, _ = curve_pv_matrix(cf, tau, z, np.array([s0 + 1e-4]))
    assert p_up[0] < target[0] or tau.max() == 0


@given(bond_and_settle(max_years=40))
def test_vectorised_pay_dates_equal_scalar(bs):
    ts, settle = bs
    b = compile_bond(ts, settle)
    assert tuple(pay_dates_array(b, ts).astype(object)) == b.pay_dates(ts)


def test_zero_spread_when_market_equals_curve_price_and_parallel_shift():
    terms, quotes = generate(300, seed=3, universe="out_of_sample", price_quote_share=0)
    base = price_batch(terms, quotes, curve=CURVE)
    # quote every bond at its own curve price -> Z-spread 0
    pq = [MarketQuote(t.bond_id, trade_date=q.trade_date,
                      clean_price=(Decimal(base.risk["curve_dirty"][i]).quantize(Decimal("1e-10"))
                                   - base.accrued[i]))
          for i, (t, q) in enumerate(zip(terms, quotes))]
    keep = [i for i, q in enumerate(pq) if q.clean_price > 0]
    res = price_batch([terms[i] for i in keep], [pq[i] for i in keep], curve=CURVE)
    assert np.nanmax(np.abs(res.risk["z_spread"])) < 1e-9
    # shifting the curve up by 25bp lowers every Z-spread by exactly 25bp
    shifted = price_batch(terms, quotes, curve=CURVE.shifted(25))
    assert np.allclose(shifted.risk["z_spread"], base.risk["z_spread"] - 0.0025, atol=1e-10)


def test_curve_dv01_matches_bump_and_reprice():
    ts = TermSheet("C", Decimal(100), Decimal("0.0725"), 2, D(2024, 6, 15), D(2054, 6, 15))
    b = compile_bond(ts, D(2026, 12, 7))
    cf, _, _ = pack([b])
    tau = tau_of(b, ts)[None, :]
    z = CURVE.zero(tau)
    _, d1 = curve_pv_matrix(cf, tau, z, np.zeros(1), 1)
    up, _ = curve_pv_matrix(cf, tau, z, np.array([1e-4]))
    dn, _ = curve_pv_matrix(cf, tau, z, np.array([-1e-4]))
    assert d1[0] * 1e-4 == pytest.approx((dn[0] - up[0]) / 2, rel=1e-6)


def test_zero_coupon_curve_closed_form():
    ts = TermSheet("Z", Decimal(100), Decimal(0), 1, D(2026, 1, 15), D(2036, 1, 15),
                   business_day_convention="UNADJUSTED")
    settle = D(2026, 12, 7)
    res = price_batch([ts], [MarketQuote("Z", settle_date=settle, ytm=Decimal("0.07"))], curve=CURVE)
    tau = (D(2036, 1, 15) - settle).days / 365
    assert res.risk["curve_dirty"][0] == pytest.approx(100 * math.exp(-CURVE.zero(tau) * tau), rel=1e-13)


def test_curve_results_deterministic_across_workers_and_blocks():
    terms, quotes = generate(600, seed=5, universe="stress")
    a = price_batch(terms, quotes, curve=CURVE)
    b = price_batch(terms, quotes, curve=CURVE, workers=3, block_size=37, chunk_size=111)
    for k in ("z_spread", "curve_dirty", "curve_dv01"):
        assert np.array_equal(a.risk[k], b.risk[k], equal_nan=True)


def test_cli_with_curve_and_bad_curve(tmp_path, capsys):
    assert main(["gen", "--universe", "in_sample", "--n", "40", "--out", str(tmp_path)]) == 0
    write_curve_csv(tmp_path / "curve.csv", sample_curve(1))
    args = ["price", "--terms", str(tmp_path / "in_sample_terms.csv"),
            "--quotes", str(tmp_path / "in_sample_quotes.csv"), "--out", str(tmp_path / "r.csv")]
    assert main(args + ["--curve", str(tmp_path / "curve.csv")]) == 0
    rows = (tmp_path / "r.csv").read_text().splitlines()
    assert "z_spread" in rows[0] and all(r.split(",")[15] for r in rows[1:])
    (tmp_path / "bad.csv").write_text("tenor_years,zero_rate\n2,0.05\n1,0.05\n")
    assert main(args + ["--curve", str(tmp_path / "bad.csv")]) == 2
