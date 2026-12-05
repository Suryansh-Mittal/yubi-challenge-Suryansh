"""Seeded synthetic term sheets and quotes.

Three universes, all generated from first principles (no lookup tables):

* ``in_sample``     - Indian-market style: G-Sec (semi-annual 30/360) and corporate
                      (annual ACT/365F) presets, 1-40y, 5-11% coupons.
* ``out_of_sample`` - every day count, frequencies 1/2/4/12, short/long stubs,
                      explicit first-coupon dates, month-end maturities, 0-20% coupons.
* ``stress``        - 100y bonds, monthly payers, zero coupons, deep discount / premium,
                      negative yields, settlement on a coupon date or one day before maturity.

Half of the quotes are clean prices and half yields.  Price quotes are produced by
pricing a randomly drawn "true" yield with the engine and rounding to 4 dp (as a
market screen would), so every price quote has a solution.

The same ``(n, seed, universe)`` always yields byte-identical data.
"""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from typing import List, Tuple

import numpy as np

from .models import PRESETS, MarketQuote, TermSheet
from .schedule import add_months, is_end_of_month

__all__ = ["generate", "sample_curve", "UNIVERSES", "DEFAULT_AS_OF"]

UNIVERSES = ("in_sample", "out_of_sample", "stress")
DEFAULT_AS_OF = date(2026, 12, 4)
_CORE_DAY_COUNTS = ("30/360", "30/360 US", "30E/360", "ACT/360", "ACT/365F", "ACT/ACT ISDA", "ACT/ACT ICMA")
_BDC = ("FOLLOWING", "MODIFIED_FOLLOWING", "PRECEDING", "UNADJUSTED")


def _dec(x: float, places: int) -> Decimal:
    return Decimal(f"{x:.{places}f}")


def _in_sample(rng: np.random.Generator, i: int, as_of: date) -> Tuple[TermSheet, float]:
    preset = "IN_GSEC" if rng.random() < 0.5 else "IN_CORP"
    tenor_y = int(rng.integers(1, 41))
    issue = as_of - timedelta(days=int(rng.integers(1, 365 * min(tenor_y, 10))))
    maturity = add_months(issue, 12 * tenor_y)
    if maturity <= as_of + timedelta(days=7):
        maturity = add_months(as_of, 12 * tenor_y)
    coupon = _dec(rng.uniform(0.05, 0.11), 4)
    ts = TermSheet(bond_id=f"IS{i:07d}", face=Decimal(100) if preset == "IN_GSEC" else Decimal(1000000),
                   coupon_rate=coupon, issue_date=issue, maturity_date=maturity, **PRESETS[preset])
    ytm = float(coupon) + rng.normal(0, 0.006)
    return ts, ytm


def _out_of_sample(rng: np.random.Generator, i: int, as_of: date) -> Tuple[TermSheet, float]:
    freq = int(rng.choice([1, 2, 4, 12]))
    dc = str(rng.choice(_CORE_DAY_COUNTS))
    tenor_m = int(rng.integers(6, 12 * 50))
    issue = as_of - timedelta(days=int(rng.integers(1, 3650)))
    maturity = issue + timedelta(days=int(tenor_m * 30.44))
    if rng.random() < 0.3:  # month-end maturity
        maturity = add_months(maturity.replace(day=1), 1) - timedelta(days=1)
    if maturity <= as_of + timedelta(days=7):
        maturity = as_of + timedelta(days=int(rng.integers(8, 3650)))
    first_coupon = None
    eom = bool(rng.random() < 0.8)
    if rng.random() < 0.15:
        # a first coupon date on the regular grid: either the first grid date (short stub)
        # or the second one (long stub)
        roll_eom = eom and is_end_of_month(maturity)
        k = 1
        tenor = 12 // freq
        while add_months(maturity, -(k + 1) * tenor, roll_eom) > issue:
            k += 1
        cand = add_months(maturity, -(k - int(rng.integers(0, 2))) * tenor, roll_eom)
        if issue < cand < maturity:
            first_coupon = cand
    coupon = _dec(rng.uniform(0.0, 0.20), 4)
    ts = TermSheet(bond_id=f"OS{i:07d}", face=Decimal(int(rng.choice([100, 1000, 100000, 1000000]))),
                   coupon_rate=coupon, frequency=freq, issue_date=issue, maturity_date=maturity,
                   day_count=dc, first_coupon_date=first_coupon,
                   business_day_convention=str(rng.choice(_BDC)),
                   calendar=str(rng.choice(["WEEKENDS", "IN", "NONE"])),
                   settlement_lag=int(rng.integers(0, 4)), currency="INR",
                   eom=eom, stub="long" if rng.random() < 0.3 else "short")
    ytm = float(rng.uniform(-0.01, 0.25))
    return ts, ytm


def _stress(rng: np.random.Generator, i: int, as_of: date) -> Tuple[TermSheet, float]:
    kind = int(rng.integers(0, 6))
    freq = int(rng.choice([1, 2, 4, 12]))
    dc = str(rng.choice(_CORE_DAY_COUNTS))
    coupon = _dec(rng.uniform(0.0, 0.15), 4)
    # issued recently enough that even the 1y bonds are still alive on as_of
    issue = as_of - timedelta(days=int(rng.integers(1, 300)))
    if kind == 0:      # century bond
        maturity = add_months(issue, 1200)
    elif kind == 1:    # zero coupon, long
        coupon = Decimal(0)
        maturity = add_months(issue, 12 * int(rng.integers(1, 60)))
    elif kind == 2:    # matures in a few days
        maturity = as_of + timedelta(days=int(rng.integers(2, 10)))
    elif kind == 3:    # monthly payer, 30y
        freq = 12
        maturity = add_months(issue, 360)
    elif kind == 4:    # trades on a coupon date (issue on the regular grid, lag 0)
        k = int(rng.integers(1, 20))
        maturity = add_months(as_of, 12 // freq * k * 2 + 12)
        issue = add_months(as_of, -12 // freq)
    else:              # deep discount/premium
        maturity = add_months(issue, 12 * int(rng.integers(5, 40)))
    ts = TermSheet(bond_id=f"ST{i:07d}", face=Decimal(1000), coupon_rate=coupon, frequency=freq,
                   issue_date=issue, maturity_date=maturity, day_count=dc,
                   business_day_convention="UNADJUSTED" if kind == 4 else "FOLLOWING",
                   calendar="NONE" if kind == 4 else "WEEKENDS",
                   settlement_lag=0 if kind in (2, 4) else 1)
    if kind == 5:
        ytm = float(rng.choice([rng.uniform(-0.02, 0.0), rng.uniform(0.25, 0.45)]))
    else:
        ytm = float(rng.uniform(-0.005, 0.15))
    return ts, ytm


_MAKERS = {"in_sample": _in_sample, "out_of_sample": _out_of_sample, "stress": _stress}


def generate(n: int, seed: int = 20261206, universe: str = "in_sample",
             as_of: date = DEFAULT_AS_OF, price_quote_share: float = 0.5
             ) -> Tuple[List[TermSheet], List[MarketQuote]]:
    """Generate ``n`` term sheets and one quote each, deterministically from ``seed``."""
    if universe not in _MAKERS:
        raise ValueError(f"universe must be one of {UNIVERSES}")
    if n < 0:
        raise ValueError("n must be non-negative")
    from .batch import price_batch  # local import: batch depends on models only

    rng = np.random.default_rng(np.random.PCG64([seed, UNIVERSES.index(universe)]))
    make = _MAKERS[universe]
    terms: List[TermSheet] = []
    ytms: List[float] = []
    for i in range(n):
        ts, y = make(rng, i, as_of)
        terms.append(ts)
        ytms.append(round(y, 6))
    as_price = rng.random(n) < price_quote_share
    yq = [MarketQuote(t.bond_id, trade_date=as_of, ytm=_dec(y, 6)) for t, y in zip(terms, ytms)]
    if not as_price.any():
        return terms, yq
    # price-quoted bonds: clean price implied by the drawn yield, rounded to 4 dp like a screen
    res = price_batch(terms, yq, workers=1)
    quotes: List[MarketQuote] = []
    for i, (t, q) in enumerate(zip(terms, yq)):
        clean = res.clean[i]
        if as_price[i] and clean is not None and clean > 0:
            quotes.append(MarketQuote(t.bond_id, trade_date=as_of,
                                      clean_price=clean.quantize(Decimal("0.0001"))))
        else:
            quotes.append(q)
    return terms, quotes


def sample_curve(seed: int = 20261206):
    """Seeded Nelson-Siegel zero curve (continuous compounding) used as sample market data."""
    from .curve import nelson_siegel_curve

    rng = np.random.default_rng(np.random.PCG64([seed, 99]))
    return nelson_siegel_curve(b0=float(rng.uniform(0.065, 0.075)), b1=float(rng.uniform(-0.015, 0.0)),
                               b2=float(rng.uniform(-0.01, 0.02)), lam=float(rng.uniform(1.5, 3.0)))
