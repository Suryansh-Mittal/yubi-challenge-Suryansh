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
from typing import Sequence, Tuple

import numpy as np

from .calendar import adjust, adjust_array, get_calendar
from .daycount import get_day_count
from .models import TermSheet
from .schedule import ScheduleShape, schedule_shape, units_between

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
    """Everything the numeric kernel needs about one bond at one settlement date.

    Future flows are ``n_flows`` coupons at period-unit times ``t0, t0+1, ..., t0+n-1``
    (only the first remaining period can be a stub) with the face paid with the last.
    """

    bond_id: str
    settle: date
    frequency: int
    face: Decimal
    n_flows: int
    t0: Fraction                          # period units from settlement to the next coupon
    first_coupon: Fraction                # next coupon amount (currency units)
    regular_coupon: Fraction              # every later coupon amount
    accrued_amount: Fraction              # exact accrued interest (currency units)
    accrual_fraction: Fraction            # elapsed share of the current coupon period
    current_index: int                    # index of the current period in the schedule
    shape: ScheduleShape

    @property
    def current_coupon(self) -> Fraction:
        return self.first_coupon

    @property
    def accrued_per100(self) -> Decimal:
        return frac_to_decimal(self.accrued_amount * 100 / Fraction(self.face))

    @property
    def amounts(self) -> Tuple[Fraction, ...]:
        """Exact future cash flows (coupon, ..., coupon + face)."""
        a = [self.first_coupon] + [self.regular_coupon] * (self.n_flows - 1)
        a[-1] += Fraction(self.face)
        return tuple(a)

    @property
    def times(self) -> Tuple[Fraction, ...]:
        return tuple(self.t0 + k for k in range(self.n_flows))

    def cf_per100(self) -> np.ndarray:
        scale = Fraction(100) / Fraction(self.face)
        reg = self.regular_coupon * scale
        out = np.full(self.n_flows, float(reg), dtype=np.float64)
        first = self.first_coupon * scale
        out[0] = float(first)
        out[-1] = float((first if self.n_flows == 1 else reg) + 100)
        return out

    def times_array(self) -> np.ndarray:
        return float(self.t0) + np.arange(self.n_flows, dtype=np.float64)

    def pay_dates(self, term: TermSheet) -> Tuple[date, ...]:
        """Business-day-adjusted payment dates of the future flows (for cash-flow reports)."""
        cal = get_calendar(term.calendar)
        bdc = term.business_day_convention          # already normalised by TermSheet
        sh = self.shape
        out = []
        for i in range(self.current_index, sh.n_periods):
            d = sh.grid(sh.m - i)                   # period i ends on grid date g(m - i)
            out.append(d if cal.is_business_day(d) else adjust(d, bdc, cal))
        return tuple(out)


def pay_dates_array(b: "CompiledBond", term: TermSheet) -> np.ndarray:
    """Adjusted payment dates of the future flows as ``datetime64[D]`` (vectorised)."""
    sh = b.shape
    mat = sh.maturity
    k = np.arange(sh.m - b.current_index, -1, -1, dtype=np.int64)       # grid index per flow
    idx = mat.year * 12 + (mat.month - 1) - k * sh.tenor
    first = (idx - 1970 * 12).astype("datetime64[M]").astype("datetime64[D]")
    dim = ((idx + 1 - 1970 * 12).astype("datetime64[M]").astype("datetime64[D]") - first).astype(np.int64)
    if sh.roll_eom:
        day = dim
    else:
        day = np.minimum(mat.day, dim)
    d = first + (day - 1).astype("timedelta64[D]")
    return adjust_array(d, term.business_day_convention, term.calendar)


def compile_bond(term: TermSheet, settle: date) -> CompiledBond:
    if settle < term.issue_date:
        raise ValueError(f"{term.bond_id}: settlement {settle} is before issue date {term.issue_date}")
    if settle >= term.maturity_date:
        raise ValueError(f"{term.bond_id}: settlement {settle} is on/after maturity {term.maturity_date}")
    dc = get_day_count(term.day_count)
    shape = schedule_shape(term.issue_date, term.maturity_date, term.frequency, dc,
                           first_coupon_date=term.first_coupon_date, stub=term.stub, eom=term.eom)
    # current period: start <= settle < end  (settling on a coupon date -> next period, zero accrued)
    c = shape.locate(settle)
    cur = shape.period(c)
    elapsed = units_between(cur.start, settle, cur, dc, term.frequency, shape.roll_eom, term.maturity_date)
    per_unit_coupon = term._coupon_per_unit_q
    return CompiledBond(
        bond_id=term.bond_id, settle=settle, frequency=term.frequency, face=term.face,
        n_flows=shape.n_periods - c, t0=cur.units - elapsed,
        first_coupon=per_unit_coupon * cur.units, regular_coupon=per_unit_coupon,
        accrued_amount=per_unit_coupon * elapsed, accrual_fraction=elapsed / cur.units,
        current_index=c, shape=shape,
    )


# ----------------------------------------------------------------------------------------------
# Vectorised kernel
# ----------------------------------------------------------------------------------------------

def pack(bonds: Sequence[CompiledBond]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pad bonds into (N, M) cash-flow and time matrices (+ frequency vector)."""
    n = len(bonds)
    m = max((b.n_flows for b in bonds), default=1)
    cf = np.zeros((n, m), dtype=np.float64)
    tt = np.zeros((n, m), dtype=np.float64)
    for i, b in enumerate(bonds):
        k = b.n_flows
        cf[i, :k] = b.cf_per100()
        tt[i, :k] = b.times_array()
    freq = np.array([b.frequency for b in bonds], dtype=np.float64)
    return cf, tt, freq


def _pv_sums(cf: np.ndarray, tt: np.ndarray, base: np.ndarray, order: int):
    """Return sum(pv), sum(t*pv), sum(t*(t+1)*pv) (up to ``order``) per row.

    Row sums use ``np.cumsum(..., axis=1)[:, -1]``: an *accumulate* is strictly
    sequential left-to-right by definition, unlike ``ndarray.sum`` whose pairwise
    grouping depends on the (padded) row width.  Padding cells hold exact zeros, so a
    bond's sums are bit-identical whatever the width of the block it is priced in.
    """
    pv = cf * np.exp(-tt * np.log(base)[:, None])   # == base**-t, ~25% cheaper than np.power
    s0 = np.cumsum(pv, axis=1)[:, -1]
    if order == 0:
        return s0, None, None
    tpv = tt * pv
    s1 = np.cumsum(tpv, axis=1)[:, -1]
    if order == 1:
        return s0, s1, None
    s2 = np.cumsum((tt + 1.0) * tpv, axis=1)[:, -1]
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
        act = np.flatnonzero(active)
        p = np.zeros(n)
        s1 = np.ones(n)
        # rows are independent, so evaluating only the still-active ones is exact
        p[act], s1[act], _ = _pv_sums(cf[act], tt[act], base[act], 1)
        dp = -s1 / (freq * base)               # dP/dy
        r = p - target
        exact = r == 0.0
        # shrink the bracket using the sign of the residual (P is decreasing in y)
        lo = np.where(active & (r > 0), y, lo)
        hi = np.where(active & (r < 0), y, hi)
        with np.errstate(all="ignore"):
            y_newton = y - r / dp
        newton_step = np.abs(y_newton - y)
        # A Newton step below tolerance is accepted even if it lands on the bracket edge:
        # once the step underflows, y_newton == y == lo (or hi) and a strict bracket test
        # would wrongly fall back to bisection (SUBMISSION.md section 8, numerical bug).
        tiny = np.isfinite(y_newton) & (newton_step <= tol)
        ok = tiny | (np.isfinite(y_newton) & (y_newton > lo) & (y_newton < hi))
        y_new = np.where(ok, y_newton, 0.5 * (lo + hi))
        y_new = np.where(exact, y, y_new)
        step = np.abs(y_new - y)
        iters = iters + active
        y = np.where(active, y_new, y)
        done = active & (tiny | exact | (step <= tol) | (hi - lo <= tol))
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
