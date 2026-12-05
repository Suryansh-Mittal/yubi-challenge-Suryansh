"""Zero-coupon yield curve: market data for curve-based pricing and Z-spreads.

A curve is a set of pillars ``(tenor in years, continuously-compounded zero rate)``.
Rates are linearly interpolated in tenor and held flat beyond the first/last pillar.
Time to each cash flow is ACT/365F from settlement to its *business-day-adjusted*
payment date; the curve is read as the spot curve at the settlement date.

    curve dirty price   P(s) = sum CF_k exp(-(z(tau_k) + s) tau_k)
    Z-spread            the constant s with P(s) = market dirty price
    curve DV01          -dP/ds * 1bp = sum tau_k PV_k * 1e-4  (parallel shift of the curve)

All row sums are sequential (``cumsum``) like the YTM kernel, so curve results are
deterministic in batch composition too.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np

__all__ = ["ZeroCurve", "load_curve_csv", "write_curve_csv", "nelson_siegel_curve",
           "curve_pv_matrix", "solve_spread_matrix", "SPREAD_LO", "SPREAD_HI"]

SPREAD_LO, SPREAD_HI = -1.0, 5.0     # Z-spread bracket: -10000bp .. +50000bp
SPREAD_TOL = 1e-12


@dataclass(frozen=True)
class ZeroCurve:
    tenors: Tuple[float, ...]   # years, strictly increasing, > 0
    rates: Tuple[float, ...]    # continuously compounded zero rates (fractions)

    def __post_init__(self) -> None:
        t, r = tuple(float(x) for x in self.tenors), tuple(float(x) for x in self.rates)
        if len(t) == 0 or len(t) != len(r):
            raise ValueError("curve needs at least one pillar and equal numbers of tenors and rates")
        if not all(math.isfinite(x) for x in t + r):
            raise ValueError("curve tenors and rates must be finite")
        if any(x <= 0 for x in t):
            raise ValueError("curve tenors must be positive (years)")
        if any(b <= a for a, b in zip(t, t[1:])):
            raise ValueError("curve tenors must be strictly increasing")
        if any(not -0.5 < x < 1.0 for x in r):
            raise ValueError("curve zero rates must be in (-50%, 100%)")
        object.__setattr__(self, "tenors", t)
        object.__setattr__(self, "rates", r)

    def zero(self, tau) -> np.ndarray:
        """Interpolated zero rate(s); flat extrapolation."""
        return np.interp(np.asarray(tau, dtype=np.float64), self.tenors, self.rates)

    def shifted(self, bp: float) -> "ZeroCurve":
        return ZeroCurve(self.tenors, tuple(r + bp * 1e-4 for r in self.rates))


def load_curve_csv(path) -> ZeroCurve:
    """CSV with header ``tenor_years,zero_rate`` (rates as fractions, continuous compounding)."""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"{path}: curve file not found")
    tenors, rates = [], []
    with open(p, newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        header = [h.strip().lower() for h in next(reader, [])]
        if "tenor_years" not in header or "zero_rate" not in header:
            raise ValueError(f"{path}: curve needs columns tenor_years, zero_rate; found {header}")
        it, ir = header.index("tenor_years"), header.index("zero_rate")
        for line, row in enumerate(reader, start=2):
            if not row or not "".join(row).strip() or row[0].lstrip().startswith("#"):
                continue
            try:
                tenors.append(float(row[it]))
                rates.append(float(row[ir]))
            except (ValueError, IndexError):
                raise ValueError(f"{path}:{line}: bad curve row {row!r}") from None
    return ZeroCurve(tuple(tenors), tuple(rates))


def write_curve_csv(path, curve: ZeroCurve) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["tenor_years", "zero_rate"])
        for t, r in zip(curve.tenors, curve.rates):
            w.writerow([repr(t), f"{r:.10f}"])


def nelson_siegel_curve(b0: float, b1: float, b2: float, lam: float,
                        tenors: Sequence[float] = (0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 100)
                        ) -> ZeroCurve:
    """Zero curve from the Nelson-Siegel formula (used to generate sample market data)."""
    t = np.asarray(tenors, dtype=np.float64)
    x = t / lam
    f1 = (1 - np.exp(-x)) / x
    z = b0 + b1 * f1 + b2 * (f1 - np.exp(-x))
    return ZeroCurve(tuple(float(v) for v in t), tuple(float(round(v, 10)) for v in z))


def curve_pv_matrix(cf: np.ndarray, tau: np.ndarray, zero: np.ndarray, s, order: int = 0):
    """Row sums of PV (and tau*PV if order >= 1) at spread ``s`` over zero rates ``zero``."""
    s = np.asarray(s, dtype=np.float64)
    pv = cf * np.exp(-(zero + s[:, None]) * tau)
    p = np.cumsum(pv, axis=1)[:, -1]
    if order == 0:
        return p, None
    return p, np.cumsum(tau * pv, axis=1)[:, -1]


def solve_spread_matrix(cf, tau, zero, target, tol: float = SPREAD_TOL, max_iter: int = 100):
    """Z-spread per row (safeguarded Newton, per-row bracket), NaN where infeasible."""
    target = np.asarray(target, dtype=np.float64)
    n = target.shape[0]
    lo, hi = np.full(n, SPREAD_LO), np.full(n, SPREAD_HI)
    p_lo, _ = curve_pv_matrix(cf, tau, zero, lo)
    p_hi, _ = curve_pv_matrix(cf, tau, zero, hi)
    feasible = np.isfinite(target) & (target > 0) & (target <= p_lo) & (target >= p_hi)
    s = np.zeros(n)
    active = feasible.copy()
    converged = np.zeros(n, dtype=bool)
    for _ in range(max_iter):
        if not active.any():
            break
        act = np.flatnonzero(active)
        p = np.zeros(n)
        d = np.ones(n)
        p[act], d[act] = curve_pv_matrix(cf[act], tau[act], zero[act], s[act], 1)
        r = p - target
        exact = r == 0.0
        lo = np.where(active & (r > 0), s, lo)
        hi = np.where(active & (r < 0), s, hi)
        with np.errstate(all="ignore"):
            s_newton = s + r / d                      # dP/ds = -d
        tiny = np.isfinite(s_newton) & (np.abs(s_newton - s) <= tol)
        ok = tiny | (np.isfinite(s_newton) & (s_newton > lo) & (s_newton < hi))
        s_new = np.where(ok, s_newton, 0.5 * (lo + hi))
        s_new = np.where(exact, s, s_new)
        step = np.abs(s_new - s)
        s = np.where(active, s_new, s)
        done = active & (tiny | exact | (step <= tol) | (hi - lo <= tol))
        converged |= done
        active &= ~done
    return np.where(feasible & converged, s, np.nan)
