"""Accrued interest, clean/dirty price and the price <-> yield solver.

Two layers:

1. ``compile_bond(term, settle)`` turns a term sheet + settlement date into the
   exact future cash flows (``Fraction``/``Decimal``) and their times on the
   period-unit axis, plus the exact accrued interest.  All calendar logic lives
   here and is done once per bond.

2. A vectorised NumPy kernel prices / solves *N bonds at once* on padded
   ``(N, M)`` matrices.  The scalar API simply calls the kernel with N = 1, so the
   single-bond path and the batch path are the same code and cannot disagree.

Pricing formula (street convention, compounding at the coupon frequency f):

    dirty = sum_k CF_k * (1 + y/f) ** (-t_k)

where ``t_k`` is measured in coupon periods from settlement:
``t_1 = units_current - elapsed`` and ``t_{k+1} = t_k + units_{k+1}``.

Determinism: per-bond sums are accumulated column by column in a fixed order and
padding cells are exact zeros, so a bond's result never depends on which other
bonds share its batch, the batch order, the padding width or the worker count.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from fractions import Fraction
from typing import List, Sequence, Tuple

import numpy as np

from .calendar import get_calendar
from .daycount import get_day_count
from .models import TermSheet
from .schedule import Period, generate_schedule, is_end_of_month, units_between

__all__ = [
    "CompiledBond",
    "compile_bond",
    "settlement_date",
    "frac_to_decimal",
    "PRICE_QUANTUM",
    "price_from_yield_matrix",
    "solve_yield_matrix",
    "pack",
    "accrued_interest",
    "dirty_price",
    "clean_price",
    "yield_from_clean_price",
    "YIELD_LO",
    "YIELD_HI",
    "YTM_TOL",
    "MAX_ITER",
]

PRICE_QUANTUM = Decimal("1e-10")   # prices / accrued are reported per 100 face to 10 dp
YIELD_LO, YIELD_HI = -0.5, 5.0      # solver bracket: -50% .. 500%
YTM_TOL = 1e-12
MAX_ITER = 100


def frac_to_decimal(x: Fraction, quantum: Decimal = PRICE_QUANTUM) -> Decimal:
    """Exact rational -> Decimal, rounded once (banker's rounding) to ``quantum``."""
    with localcontext() as ctx:
        ctx.prec = 60
        return (Decimal(x.numerator) / Decimal(x.denominator)).quantize(quantum, rounding=ROUND_HALF_EVEN)


def float_to_decimal(x: float, quantum: Decimal = PRICE_QUANTUM) -> Decimal:
    return Decimal(x).quantize(quantum, rounding=ROUND_HALF_EVEN)


def settlement_date(term: TermSheet, trade_date: date) -> date:
    return get_calendar(term.calendar).add_business_days(trade_date, term.settlement_lag)


@dataclass(frozen=True)
class CompiledBond:
    bond_id: str
    settle: date
    frequency: int
    face: Decimal
    pay_dates: Tuple[date, ...]           # adjusted payment dates of future flows
    amounts: Tuple[Fraction, ...]         # exact future cash flows (currency units)
    times: Tuple[Fraction, ...]           # period units from settlement
    accrued_amount: Fraction              # exact accrued interest (currency units)
    accrual_fraction: Fraction            # elapsed share of the current coupon period
    current_coupon: Fraction              # coupon paid at the end of the current period

    @property
    def accrued_per100(self) -> Decimal:
        return frac_to_decimal(self.accrued_amount * 100 / Fraction(self.face))

    def cf_per100(self) -> np.ndarray:
        scale = Fraction(100) / Fraction(self.face)
        return np.array([float(a * scale) for a in self.amounts], dtype=np.float64)

    def times_array(self) -> np.ndarray:
        return np.array([float(t) for t in self.times], dtype=np.float64)


def compile_bond(term: TermSheet, settle: date) -> CompiledBond:
    if settle < term.issue_date:
        raise ValueError(f"{term.bond_id}: settlement {settle} is before issue date {term.issue_date}")
    if settle >= term.maturity_date:
        raise ValueError(f"{term.bond_id}: settlement {settle} is on/after maturity {term.maturity_date}")
    dc = get_day_count(term.day_count)
    periods: List[Period] = generate_schedule(
        term.issue_date, term.maturity_date, term.frequency, dc,
        first_coupon_date=term.first_coupon_date, stub=term.stub, eom=term.eom,
        calendar=get_calendar(term.calendar), business_day_convention=term.business_day_convention,
    )
    use_eom = term.eom and is_end_of_month(term.maturity_date)
    # current period: start <= settle < end  (settling on a coupon date -> next period, zero accrued)
    c = next(i for i, p in enumerate(periods) if p.start <= settle < p.end)
    cur = periods[c]
    elapsed = units_between(cur.start, settle, cur, dc, term.frequency, use_eom, term.maturity_date)
    per_unit_coupon = Fraction(term.face) * Fraction(term.coupon_rate) / term.frequency

    pay_dates, amounts, times = [], [], []
    t = cur.units - elapsed
    for j in range(c, len(periods)):
        p = periods[j]
        if j > c:
            t += p.units
        amt = per_unit_coupon * p.units
        if j == len(periods) - 1:
            amt += Fraction(term.face)
        pay_dates.append(p.pay_date)
        amounts.append(amt)
        times.append(t)
    return CompiledBond(
        bond_id=term.bond_id, settle=settle, frequency=term.frequency, face=term.face,
        pay_dates=tuple(pay_dates), amounts=tuple(amounts), times=tuple(times),
        accrued_amount=per_unit_coupon * elapsed,
        accrual_fraction=elapsed / cur.units,
        current_coupon=per_unit_coupon * cur.units,
    )


# ----------------------------------------------------------------------------------------------
# Vectorised kernel
# ----------------------------------------------------------------------------------------------

def pack(bonds: Sequence[CompiledBond]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pad bonds into (N, M) cash-flow and time matrices (+ frequency vector)."""
    n = len(bonds)
    m = max((len(b.amounts) for b in bonds), default=1)
    cf = np.zeros((n, m), dtype=np.float64)
    tt = np.zeros((n, m), dtype=np.float64)
    for i, b in enumerate(bonds):
        k = len(b.amounts)
        cf[i, :k] = b.cf_per100()
        tt[i, :k] = b.times_array()
    freq = np.array([b.frequency for b in bonds], dtype=np.float64)
    return cf, tt, freq


def _pv_sums(cf: np.ndarray, tt: np.ndarray, base: np.ndarray, order: int):
    """Return sum(pv), sum(t*pv), sum(t*(t+1)*pv) (up to ``order``), column-sequentially."""
    n, m = cf.shape
    s0 = np.zeros(n)
    s1 = np.zeros(n) if order >= 1 else None
    s2 = np.zeros(n) if order >= 2 else None
    for j in range(m):
        t = tt[:, j]
        pv = cf[:, j] * np.power(base, -t)
        s0 += pv
        if order >= 1:
            tpv = t * pv
            s1 += tpv
            if order >= 2:
                s2 += (t + 1.0) * tpv
    return s0, s1, s2


def price_from_yield_matrix(cf, tt, freq, y) -> np.ndarray:
    """Dirty price per 100 face for each row at annual yield ``y`` (compounded ``freq``)."""
    base = 1.0 + np.asarray(y, dtype=np.float64) / freq
    if np.any(base <= 0):
        raise ValueError("yield must exceed -frequency (1 + y/f > 0)")
    return _pv_sums(cf, tt, base, 0)[0]


def solve_yield_matrix(cf, tt, freq, target, tol: float = YTM_TOL, max_iter: int = MAX_ITER):
    """Yield-to-maturity for each row so that dirty price == target.

    Safeguarded Newton (rtsafe): every row keeps a bracket [lo, hi] with
    P(lo) > target > P(hi); a Newton step that leaves the bracket or is not
    finite is replaced by bisection.  Rows evolve independently and stop
    individually once |dy| <= tol.

    Returns (y, iterations, converged).  Rows whose target lies outside
    [P(YIELD_HI), P(YIELD_LO)] are returned as NaN / not converged.
    """
    target = np.asarray(target, dtype=np.float64)
    n = target.shape[0]
    lo = np.full(n, YIELD_LO)
    hi = np.full(n, YIELD_HI)
    p_lo = price_from_yield_matrix(cf, tt, freq, lo)
    p_hi = price_from_yield_matrix(cf, tt, freq, hi)
    feasible = (target <= p_lo) & (target >= p_hi) & np.isfinite(target) & (target > 0)

    # Initial guess: zero-coupon-equivalent yield of the whole cash-flow stream.
    # NB: accumulate column by column; ndarray.sum uses pairwise summation whose grouping
    # depends on the padded width M, which would make the start point (and so the last
    # bits of the converged yield) depend on the other bonds in the batch.
    total = np.zeros(n)
    tmax = np.zeros(n)
    for j in range(cf.shape[1]):
        total += cf[:, j]
        tmax = np.maximum(tmax, tt[:, j])
    with np.errstate(all="ignore"):
        y = freq * (np.power(total / np.where(feasible, target, 1.0), 1.0 / np.maximum(tmax, 1e-9)) - 1.0)
    y = np.where(np.isfinite(y), y, 0.05)
    y = np.clip(y, YIELD_LO + 1e-6, YIELD_HI - 1e-6)

    iters = np.zeros(n, dtype=np.int64)
    active = feasible.copy()
    converged = np.zeros(n, dtype=bool)
    for _ in range(max_iter):
        if not active.any():
            break
        base = 1.0 + y / freq
        p, s1, _ = _pv_sums(cf, tt, base, 1)
        dp = -s1 / (freq * base)               # dP/dy
        r = p - target
        exact = r == 0.0
        # shrink the bracket using the sign of the residual (P is decreasing in y)
        lo = np.where(active & (r > 0), y, lo)
        hi = np.where(active & (r < 0), y, hi)
        with np.errstate(all="ignore"):
            y_newton = y - r / dp
        ok = np.isfinite(y_newton) & (y_newton > lo) & (y_newton < hi)
        y_new = np.where(ok, y_newton, 0.5 * (lo + hi))
        y_new = np.where(exact, y, y_new)
        step = np.abs(y_new - y)
        iters = iters + active
        y = np.where(active, y_new, y)
        done = active & ((step <= tol) | exact | (hi - lo <= tol))
        converged |= done
        active &= ~done
    y = np.where(feasible & converged, y, np.nan)
    return y, iters, converged & feasible


# ----------------------------------------------------------------------------------------------
# Scalar convenience API (wraps the kernel with N = 1)
# ----------------------------------------------------------------------------------------------

def accrued_interest(term: TermSheet, settle: date) -> Decimal:
    """Accrued interest per 100 face, exact to 1e-10."""
    return compile_bond(term, settle).accrued_per100


def dirty_price(term: TermSheet, settle: date, ytm) -> Decimal:
    b = compile_bond(term, settle)
    cf, tt, f = pack([b])
    return float_to_decimal(float(price_from_yield_matrix(cf, tt, f, np.array([float(ytm)]))[0]))


def clean_price(term: TermSheet, settle: date, ytm) -> Decimal:
    b = compile_bond(term, settle)
    cf, tt, f = pack([b])
    dirty = float_to_decimal(float(price_from_yield_matrix(cf, tt, f, np.array([float(ytm)]))[0]))
    return dirty - b.accrued_per100


def yield_from_clean_price(term: TermSheet, settle: date, clean) -> float:
    b = compile_bond(term, settle)
    cf, tt, f = pack([b])
    target = float(Decimal(str(clean)) + b.accrued_per100)
    y, _, ok = solve_yield_matrix(cf, tt, f, np.array([target]))
    if not ok[0]:
        raise ValueError(f"{term.bond_id}: no yield in [{YIELD_LO}, {YIELD_HI}] reproduces price {clean}")
    return float(y[0])
