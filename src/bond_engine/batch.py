"""Batch pricing: vectorised NumPy kernel + optional multiprocessing.

Pipeline per batch:

1. *compile*  - per bond (pure Python, exact): settlement date, schedule, future
   cash flows, period-unit times, exact accrued interest.  Invalid bonds become
   error rows; they never abort the batch.
2. *bucket*   - bonds are ordered by cash-flow count and packed into blocks of
   ``block_size`` rows so padding stays small (a single 100y monthly bond does
   not inflate everyone's matrix to 1200 columns).
3. *kernel*   - one vectorised call per block: Newton/bisection yield solve for
   price quotes, pricing for yield quotes, analytic + effective risk.
4. *assemble* - results are scattered back to input order.

Every per-bond number is a function of that bond's row only (column-sequential
accumulation, exact-zero padding, per-row solver state), so results are identical
for any input order, block size or worker count.  ``tests/test_batch.py`` checks it.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import List, Optional, Sequence

import numpy as np

from .models import MarketQuote, TermSheet
from .pricing import (pay_dates_array, PRICE_QUANTUM, CompiledBond, compile_bond, float_to_decimal,
                      pack, settlement_date, solve_yield_matrix)
from .curve import ZeroCurve, curve_pv_matrix, solve_spread_matrix
from .risk import risk_matrix

__all__ = ["CURVE_FIELDS", "FLOAT_FIELDS", "BatchResult", "price_batch", "price_with_errors", "compile_all", "blocks", "RISK_FIELDS"]

RISK_FIELDS = ("macaulay", "modified", "convexity", "dv01", "effective_duration", "effective_convexity")
CURVE_FIELDS = ("z_spread", "curve_dirty", "curve_dv01")   # filled only when a curve is supplied
FLOAT_FIELDS = RISK_FIELDS + CURVE_FIELDS
DEFAULT_BLOCK = 4096      # max rows per kernel call
CELL_BUDGET = 1 << 16     # target rows x columns per block: keeps temporaries cache-resident


def blocks(n_flows_sorted: Sequence[int], max_rows: int = DEFAULT_BLOCK,
           cell_budget: int = CELL_BUDGET):
    """Split an ascending list of cash-flow counts into (start, stop) blocks.

    Rows per block shrink as bonds get longer so that rows x width stays near
    ``cell_budget`` (measured: ~2.5x faster than fixed 8192-row blocks).
    """
    out, s, n = [], 0, len(n_flows_sorted)
    while s < n:
        e = min(n, s + max_rows)
        # the widest bond in [s, e) is the last one; shrink until within budget
        while e - s > 64 and (e - s) * n_flows_sorted[e - 1] > cell_budget:
            e = s + max(64, (e - s) // 2)
        out.append((s, e))
        s = e
    return out


@dataclass
class BatchResult:
    bond_id: List[str]
    settle: List[Optional[date]]
    quote_type: List[str]
    ytm: np.ndarray
    clean: List[Optional[Decimal]]
    accrued: List[Optional[Decimal]]
    dirty: List[Optional[Decimal]]
    accrued_amount: List[Optional[Decimal]]
    risk: dict
    iterations: np.ndarray
    status: List[str]
    error: List[str]

    def __len__(self) -> int:
        return len(self.bond_id)

    @staticmethod
    def empty(n: int) -> "BatchResult":
        return BatchResult(
            bond_id=[""] * n, settle=[None] * n, quote_type=[""] * n,
            ytm=np.full(n, np.nan), clean=[None] * n, accrued=[None] * n, dirty=[None] * n,
            accrued_amount=[None] * n, risk={k: np.full(n, np.nan) for k in FLOAT_FIELDS},
            iterations=np.zeros(n, dtype=np.int64), status=["ERROR"] * n, error=[""] * n,
        )

    @staticmethod
    def concat(parts: Sequence["BatchResult"]) -> "BatchResult":
        if not parts:
            return BatchResult.empty(0)
        cat = lambda name: [x for p in parts for x in getattr(p, name)]  # noqa: E731
        return BatchResult(
            bond_id=cat("bond_id"), settle=cat("settle"), quote_type=cat("quote_type"),
            ytm=np.concatenate([p.ytm for p in parts]), clean=cat("clean"), accrued=cat("accrued"),
            dirty=cat("dirty"), accrued_amount=cat("accrued_amount"),
            risk={k: np.concatenate([p.risk[k] for p in parts]) for k in FLOAT_FIELDS},
            iterations=np.concatenate([p.iterations for p in parts]),
            status=cat("status"), error=cat("error"),
        )


def compile_all(terms: Sequence[TermSheet], quotes: Sequence[MarketQuote]):
    """Compile every (term, quote) pair; returns (compiled-or-None list, error list)."""
    compiled: List[Optional[CompiledBond]] = []
    errors: List[str] = []
    for t, q in zip(terms, quotes):
        try:
            if t.bond_id != q.bond_id:
                raise ValueError(f"quote for {q.bond_id!r} paired with term sheet {t.bond_id!r}")
            settle = q.settle_date or settlement_date(t, q.trade_date)
            compiled.append(compile_bond(t, settle))
            errors.append("")
        except (ValueError, ArithmeticError) as exc:
            compiled.append(None)
            errors.append(str(exc))
        except Exception as exc:  # defensive: one hostile row must never kill a batch
            compiled.append(None)
            errors.append(f"{t.bond_id}: internal error {type(exc).__name__}: {exc}")
    return compiled, errors


def _price_serial(terms: Sequence[TermSheet], quotes: Sequence[MarketQuote],
                  block_size: int = DEFAULT_BLOCK, curve: Optional[ZeroCurve] = None) -> BatchResult:
    n = len(terms)
    if len(quotes) != n:
        raise ValueError("terms and quotes must have the same length")
    out = BatchResult.empty(n)
    compiled, errors = compile_all(terms, quotes)
    for i in range(n):
        out.bond_id[i] = terms[i].bond_id
        out.quote_type[i] = "price" if quotes[i].clean_price is not None else "yield"
        out.error[i] = errors[i]
        if compiled[i] is not None:
            out.settle[i] = compiled[i].settle

    ok_idx = [i for i in range(n) if compiled[i] is not None]
    # stable sort by cash-flow count -> blocks with little padding
    ok_idx.sort(key=lambda i: compiled[i].n_flows)
    for s, e in blocks([compiled[i].n_flows for i in ok_idx], block_size):
        idx = ok_idx[s:e]
        bonds = [compiled[i] for i in idx]
        cf, tt, freq = pack(bonds)
        accrued = [b.accrued_per100 for b in bonds]
        is_px = np.array([quotes[i].clean_price is not None for i in idx])
        clean_in = [quotes[i].clean_price.quantize(PRICE_QUANTUM) if is_px[k] else None
                    for k, i in enumerate(idx)]
        target = np.array([float(clean_in[k] + accrued[k]) if is_px[k] else np.nan
                           for k in range(len(idx))])
        y = np.array([float(quotes[i].ytm) if not is_px[k] else np.nan for k, i in enumerate(idx)])
        its = np.zeros(len(idx), dtype=np.int64)
        if is_px.any():
            # solve only the rows that need it (row-independent, so sub-selecting is safe)
            ys, it, conv = solve_yield_matrix(cf[is_px], tt[is_px], freq[is_px], target[is_px])
            y[is_px] = ys
            its[is_px] = it
            bad = np.flatnonzero(is_px)[~conv]
            for k in bad:
                out.error[idx[k]] = "no yield in [-50%, 500%] reproduces the quoted price"
        good = np.isfinite(y)
        r = risk_matrix(cf, tt, freq, np.where(good, y, 0.0))
        if curve is not None:
            _curve_block(curve, bonds, [terms[i] for i in idx], cf, good, is_px, target, r)
        for k, i in enumerate(idx):
            if not good[k]:
                continue
            if is_px[k]:
                clean = clean_in[k]
                dirty = clean + accrued[k]
            else:
                dirty = float_to_decimal(float(r["dirty"][k]))
                clean = dirty - accrued[k]
            out.ytm[i] = y[k]
            out.clean[i], out.accrued[i], out.dirty[i] = clean, accrued[k], dirty
            b = bonds[k]
            out.accrued_amount[i] = (accrued[k] * b.face / 100).quantize(Decimal("0.000001"))
            for f in RISK_FIELDS:
                out.risk[f][i] = r[f][k]
            if curve is not None:
                for f in CURVE_FIELDS:
                    out.risk[f][i] = r[f][k]
            out.iterations[i] = its[k]
            out.status[i] = "OK"
    return out


def _curve_block(curve, bonds, terms, cf, good, is_px, target, r) -> None:
    """Curve price at zero spread, Z-spread to the market dirty price, curve DV01 (in place)."""
    n, m = cf.shape
    tau = np.zeros((n, m))
    for k, (b, t) in enumerate(zip(bonds, terms)):
        days = (pay_dates_array(b, t) - np.datetime64(b.settle, "D")).astype(np.int64)
        tau[k, :len(days)] = np.maximum(days, 0) / 365.0
    zero = curve.zero(tau)
    p0, d1 = curve_pv_matrix(cf, tau, zero, np.zeros(n), 1)
    market = np.where(is_px, target, r["dirty"])
    z = np.full(n, np.nan)
    if good.any():
        z[good] = solve_spread_matrix(cf[good], tau[good], zero[good], market[good])
    r["z_spread"], r["curve_dirty"], r["curve_dv01"] = z, p0, d1 * 1e-4


_SHARED: tuple = ()  # (terms, quotes) inherited by forked workers: no input pickling


def _worker(args):
    terms, quotes, block_size, curve = args
    return _price_serial(terms, quotes, block_size, curve)


def _worker_shared(args):
    s, e, block_size = args
    terms, quotes, curve = _SHARED
    return _price_serial(terms[s:e], quotes[s:e], block_size, curve)


def price_batch(terms: Sequence[TermSheet], quotes: Sequence[MarketQuote], workers: int = 1,
                block_size: int = DEFAULT_BLOCK, chunk_size: Optional[int] = None,
                curve: Optional[ZeroCurve] = None) -> BatchResult:
    """Price ``terms`` against ``quotes``.  ``workers > 1`` uses a process pool.

    Output is always in input order and independent of ``workers``/``block_size``.
    """
    global _SHARED
    terms, quotes = list(terms), list(quotes)
    if len(terms) != len(quotes):
        raise ValueError("terms and quotes must have the same length")
    if workers <= 0:
        workers = os.cpu_count() or 1
    n = len(terms)
    if workers == 1 or n < 2 * min(block_size, 1024):
        return _price_serial(terms, quotes, block_size, curve)
    chunk = chunk_size or max(256, -(-n // (workers * 4)))
    ranges = [(s, min(n, s + chunk)) for s in range(0, n, chunk)]
    if "fork" in mp.get_all_start_methods() and sys.platform.startswith("linux"):
        _SHARED = (terms, quotes, curve)
        try:
            with mp.get_context("fork").Pool(workers) as pool:
                parts = pool.map(_worker_shared, [(s, e, block_size) for s, e in ranges], chunksize=1)
        finally:
            _SHARED = ()
    else:  # spawn (macOS / Windows): ship the slices
        with mp.get_context("spawn").Pool(workers) as pool:
            parts = pool.map(_worker, [(terms[s:e], quotes[s:e], block_size, curve) for s, e in ranges],
                             chunksize=1)
    return BatchResult.concat(parts)


def price_with_errors(items: Sequence[tuple], workers: int = 1,
                      block_size: int = DEFAULT_BLOCK, curve: Optional[ZeroCurve] = None) -> BatchResult:
    """Price a mixed list of ``(bond_id, term_or_None, quote_or_None, error)`` items.

    Items that already failed parsing/lookup become ERROR rows; the rest are priced.
    Output order equals input order.
    """
    n = len(items)
    good = [i for i, it in enumerate(items) if it[1] is not None and it[2] is not None]
    priced = price_batch([items[i][1] for i in good], [items[i][2] for i in good],
                         workers=workers, block_size=block_size, curve=curve)
    if len(good) == n:
        return priced
    out = BatchResult.empty(n)
    for i, (bid, t, q, err) in enumerate(items):
        out.bond_id[i] = bid
        out.error[i] = err
        if q is not None:
            out.quote_type[i] = "price" if q.clean_price is not None else "yield"
    for k, i in enumerate(good):
        out.bond_id[i] = priced.bond_id[k]
        out.settle[i] = priced.settle[k]
        out.quote_type[i] = priced.quote_type[k]
        out.ytm[i] = priced.ytm[k]
        out.clean[i], out.accrued[i], out.dirty[i] = priced.clean[k], priced.accrued[k], priced.dirty[k]
        out.accrued_amount[i] = priced.accrued_amount[k]
        for f in FLOAT_FIELDS:
            out.risk[f][i] = priced.risk[f][k]
        out.iterations[i] = priced.iterations[k]
        out.status[i] = priced.status[k]
        out.error[i] = priced.error[k]
    return out
