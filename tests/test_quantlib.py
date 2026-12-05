"""Independent cross-check against QuantLib (pinned test dependency, QuantLib 1.44).

QuantLib is an independent C++ implementation, so agreement here validates the day counters,
schedules, accrued interest, yield <-> price, risk measures and the curve / Z-spread code
against a reference the engine shares no code with.

Bonds are drawn from a seeded RNG (regular schedules, 1-30y, every frequency, coupons 0-15%,
yields -1%..20%, random settlement inside the bond's life).

Convention note. The engine pays a fixed coupon ``face * rate / f`` every regular period and
accrues the day-count *share* of the period (so accrued never exceeds one coupon). QuantLib's
FixedRateBond pays ``rate * DCF(period)``. For 30/360 Bond Basis, 30E/360 and ACT/ACT ICMA a
regular period has DCF = 1/f exactly, so the two agree directly and prices / yields / risk are
compared one to one. For ACT/360, ACT/365F, ACT/ACT ISDA and 30/360 US the period DCF is not
1/f, so accrued interest is compared after QuantLib's amount is rescaled to a 1/f period; this
still checks every day counter against QuantLib's.

Tolerances (per 100 face): accrued and prices 1e-9; YTM within 1e-9 of price (QuantLib's
solver tolerance); Z-spread 1e-10 absolute;
durations / convexity 1e-10 relative, curve DV01 1e-6 relative (QuantLib side is a central
finite difference).
"""

from __future__ import annotations

import datetime as dt
import random
from decimal import Decimal

import pytest
import QuantLib as ql

from bond_engine.batch import price_batch
from bond_engine.curve import ZeroCurve
from bond_engine.models import MarketQuote, TermSheet
from bond_engine.pricing import accrued_interest, clean_price, dirty_price, yield_from_clean_price
from bond_engine.risk import risk
from bond_engine.schedule import add_months

N = 150
FREQ = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}
ALL_DC = ["30/360", "30/360 US", "30E/360", "ACT/360", "ACT/365F", "ACT/ACT ISDA", "ACT/ACT ICMA"]
DIRECT_DC = ["30/360", "30E/360", "ACT/ACT ICMA"]   # regular period DCF == 1/f


def qd(d: dt.date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def ql_daycount(name: str, schedule: ql.Schedule) -> ql.DayCounter:
    return {
        "30/360": ql.Thirty360(ql.Thirty360.BondBasis),
        "30/360 US": ql.Thirty360(ql.Thirty360.USA),
        "30E/360": ql.Thirty360(ql.Thirty360.European),
        "ACT/360": ql.Actual360(),
        "ACT/365F": ql.Actual365Fixed(),
        "ACT/ACT ISDA": ql.ActualActual(ql.ActualActual.ISDA),
        "ACT/ACT ICMA": ql.ActualActual(ql.ActualActual.ISMA, schedule),
    }[name]


def random_bond(rng: random.Random, dc: str, weekends: bool = False):
    f = rng.choice([1, 2, 4, 12])
    maturity = dt.date(rng.randint(2030, 2060), rng.randint(1, 12), rng.randint(1, 28))
    issue = add_months(maturity, -12 * rng.randint(1, 30))
    coupon = Decimal(rng.randint(0, 1500)) / 10000
    settle = issue + dt.timedelta(days=rng.randint(1, (maturity - issue).days - 1))
    if weekends:
        while settle.weekday() >= 5:
            settle -= dt.timedelta(days=1)
    term = TermSheet("QL", Decimal(100), coupon, f, issue, maturity, day_count=dc,
                     calendar="WEEKENDS" if weekends else "NONE",
                     business_day_convention="FOLLOWING" if weekends else "NONE", eom=False)
    schedule = ql.Schedule(qd(issue), qd(maturity), ql.Period(FREQ[f]), ql.NullCalendar(),
                           ql.Unadjusted, ql.Unadjusted, ql.DateGeneration.Backward, False)
    dcq = ql_daycount(dc, schedule)
    bond = ql.FixedRateBond(0, 100.0, schedule, [float(coupon)], dcq,
                            ql.Following if weekends else ql.Unadjusted, 100.0, qd(issue),
                            ql.WeekendsOnly() if weekends else ql.NullCalendar())
    ql.Settings.instance().evaluationDate = qd(settle)
    return term, settle, bond, dcq, f


def current_coupon(bond: ql.Bond, settle: dt.date) -> ql.FixedRateCoupon:
    s = qd(settle)
    for cf in bond.cashflows():
        c = ql.as_fixed_rate_coupon(cf)
        if c is not None and c.accrualStartDate() < s <= c.accrualEndDate():
            return c
    raise AssertionError("no current coupon")


@pytest.mark.parametrize("dc", ALL_DC)
def test_accrued_interest_matches_quantlib(dc):
    rng = random.Random(f"acc-{dc}")
    for _ in range(N):
        term, settle, bond, dcq, f = random_bond(rng, dc)
        ql_acc = bond.accruedAmount(qd(settle))
        if dc not in DIRECT_DC:   # rescale QuantLib's rate*DCF coupon to the engine's rate/f coupon
            c = current_coupon(bond, settle)
            ql_acc /= f * dcq.yearFraction(c.accrualStartDate(), c.accrualEndDate())
        assert float(accrued_interest(term, settle)) == pytest.approx(ql_acc, abs=1e-9), (term, settle)


@pytest.mark.parametrize("dc", DIRECT_DC)
def test_price_yield_and_risk_match_quantlib(dc):
    rng = random.Random(f"px-{dc}")
    for _ in range(N):
        term, settle, bond, dcq, f = random_bond(rng, dc)
        y = rng.uniform(-0.01, 0.20)
        s, fq = qd(settle), FREQ[f]
        ql_clean = ql.BondFunctions.cleanPrice(bond, y, dcq, ql.Compounded, fq, s)
        ql_dirty = ql_clean + bond.accruedAmount(s)
        ctx = (term, settle, y)
        assert float(clean_price(term, settle, y)) == pytest.approx(ql_clean, abs=1e-9), ctx
        assert float(dirty_price(term, settle, y)) == pytest.approx(ql_dirty, abs=1e-9), ctx

        cp = clean_price(term, settle, y)
        ql_y = ql.BondFunctions.bondYield(bond, ql.BondPrice(float(cp), ql.BondPrice.Clean),
                                          dcq, ql.Compounded, fq, s, 1e-14, 500)
        r = risk(term, settle, y)
        mod = ql.BondFunctions.duration(bond, y, dcq, ql.Compounded, fq, ql.Duration.Modified, s)
        # QuantLib's solver stops on a price-scale criterion, so compare the two yields in price
        # terms: their gap times the price's yield sensitivity must be below 1e-9 per 100.
        y_engine = yield_from_clean_price(term, settle, cp)
        assert abs(y_engine - ql_y) * mod * ql_dirty <= 1e-9, (ctx, y_engine, ql_y)
        assert abs(y_engine - ql_y) <= 1e-8, (ctx, y_engine, ql_y)
        mac = ql.BondFunctions.duration(bond, y, dcq, ql.Compounded, fq, ql.Duration.Macaulay, s)
        cvx = ql.BondFunctions.convexity(bond, y, dcq, ql.Compounded, fq, s)
        assert r.modified == pytest.approx(mod, rel=1e-10, abs=1e-12), ctx
        assert r.macaulay == pytest.approx(mac, rel=1e-10, abs=1e-12), ctx
        assert r.convexity == pytest.approx(cvx, rel=1e-10, abs=1e-12), ctx
        assert r.dv01 == pytest.approx(mod * ql_dirty * 1e-4, rel=1e-9, abs=1e-12), ctx


def test_curve_price_z_spread_and_curve_dv01_match_quantlib():
    rng = random.Random("curve")
    for _ in range(60):
        dc = rng.choice(DIRECT_DC)
        term, settle, bond, dcq, f = random_bond(rng, dc, weekends=True)
        s = qd(settle)
        # pillars on whole days so both sides see identical nodes; last pillar beyond any maturity
        days = [1, 91, 182, 365, 730, 1825, 3650, 7300, 10950, 18250]
        rates = sorted(rng.uniform(0.01, 0.09) for _ in days)
        curve = ZeroCurve(tuple(d / 365 for d in days), tuple(rates))
        ql_curve = ql.ZeroCurve([s] + [s + d for d in days], [rates[0]] + rates,
                                ql.Actual365Fixed(), ql.NullCalendar(), ql.Linear(), ql.Continuous)
        handle = ql.YieldTermStructureHandle(ql_curve)

        clean = Decimal(rng.randint(6000, 14000)) / 100
        res = price_batch([term], [MarketQuote("QL", settle_date=settle, clean_price=clean)], curve=curve)
        assert res.status[0] == "OK", res.error[0]
        ctx = (term, settle, clean)

        ql_curve_dirty = ql.BondFunctions.cleanPrice(bond, ql_curve, s) + bond.accruedAmount(s)
        assert float(res.risk["curve_dirty"][0]) == pytest.approx(ql_curve_dirty, abs=1e-9), ctx

        z = ql.BondFunctions.zSpread(bond, ql.BondPrice(float(clean), ql.BondPrice.Clean), ql_curve,
                                     ql.Actual365Fixed(), ql.Continuous, ql.Annual, s, 1e-14, 500, 0.0)
        assert float(res.risk["z_spread"][0]) == pytest.approx(z, abs=1e-10), ctx

        def ql_dirty_at(spread):
            shifted = ql.ZeroSpreadedTermStructure(handle, ql.QuoteHandle(ql.SimpleQuote(spread)),
                                                   ql.Continuous, ql.Annual, ql.Actual365Fixed())
            return ql.BondFunctions.cleanPrice(bond, shifted, s) + bond.accruedAmount(s)

        ql_dv01 = (ql_dirty_at(-0.5e-4) - ql_dirty_at(0.5e-4))
        assert float(res.risk["curve_dv01"][0]) == pytest.approx(ql_dv01, rel=1e-6), ctx
