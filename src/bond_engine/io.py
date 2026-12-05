"""CSV / JSON input and output with fixed, deterministic formatting.

Input is parsed *per row*: a malformed row becomes an error record carrying the
file, line number and reason, and never aborts the run (``read_*`` raise on the
first bad row for callers that want strictness).  Only file-level problems -
missing file, missing required columns - are fatal (:class:`InputFileError`).
"""

from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass, fields
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Sequence

import numpy as np

from .batch import RISK_FIELDS, BatchResult
from .pricing import float_to_decimal
from .models import MarketQuote, TermSheet

__all__ = ["write_terms", "read_terms", "iter_terms", "write_quotes", "read_quotes", "iter_quotes",
           "write_results", "ResultWriter", "results_rows", "result_records", "Summary", "summary",
           "write_json", "InputFileError", "ParsedRow", "RESULT_FIELDS"]

TERM_FIELDS = [f.name for f in fields(TermSheet)]
QUOTE_FIELDS = [f.name for f in fields(MarketQuote)]
TERM_REQUIRED = ["bond_id", "face", "coupon_rate", "frequency", "issue_date", "maturity_date"]
QUOTE_REQUIRED = ["bond_id"]
RESULT_FIELDS = (["bond_id", "settle_date", "quote_type", "status", "ytm", "clean_price",
                  "accrued_interest", "dirty_price", "accrued_amount"] + list(RISK_FIELDS)
                 + ["z_spread", "curve_clean_price", "curve_dv01", "ytm_iterations", "error"])
_NUM = re.compile(r"\d[\d\-.:]*")
MAX_FIELD = 10_000  # characters; longer cells are rejected, not parsed

# csv module default field limit is 128 KiB; keep it but make hostile files fail per row
csv.field_size_limit(1 << 20)


class InputFileError(ValueError):
    """A whole input file is unusable (missing, unreadable, required columns absent)."""


@dataclass(frozen=True)
class ParsedRow:
    line: int
    bond_id: str
    value: Optional[object]   # TermSheet / MarketQuote, or None if the row is invalid
    error: str = ""


def _s(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def _open_dict_reader(path, required: Sequence[str], allowed: Sequence[str]):
    p = Path(path)
    if not p.is_file():
        raise InputFileError(f"{path}: file not found")
    fh = open(p, newline="", encoding="utf-8-sig", errors="replace")  # tolerate BOM / bad bytes
    reader = csv.reader(fh)
    try:
        header = next(reader)
    except StopIteration:
        fh.close()
        raise InputFileError(f"{path}: empty file (no header row)") from None
    header = [h.strip().lower() for h in header]
    missing = [c for c in required if c not in header]
    if missing:
        fh.close()
        raise InputFileError(f"{path}: missing required column(s) {missing}; found {header}")
    if len(set(header)) != len(header):
        fh.close()
        raise InputFileError(f"{path}: duplicate column names in header {header}")
    return fh, reader, header


def _rows(path, required, allowed):
    fh, reader, header = _open_dict_reader(path, required, allowed)
    with fh:
        line = 1
        while True:
            try:
                row = next(reader)
            except StopIteration:
                return
            except csv.Error as exc:
                line += 1
                yield line, None, f"malformed CSV: {exc}"
                continue
            line += 1
            if not row or all(not c.strip() for c in row):
                continue
            if row[0].lstrip().startswith("#"):
                continue
            if len(row) > len(header):
                yield line, None, f"{len(row)} fields but header has {len(header)}"
                continue
            if any(len(c) > MAX_FIELD for c in row):
                yield line, None, "field too long"
                continue
            d = {k: v.strip() for k, v in zip(header, row) if k in allowed and v.strip() != ""}
            yield line, d, ""


def _term_from_dict(kw: dict) -> TermSheet:
    kw = dict(kw)
    for k in ("frequency", "settlement_lag"):
        if k in kw:
            try:
                kw[k] = int(kw[k])
            except ValueError:
                raise ValueError(f"{k}: expected an integer, got {kw[k]!r}") from None
    if "eom" in kw:
        v = kw["eom"].lower()
        if v not in ("1", "0", "true", "false", "yes", "no", "y", "n"):
            raise ValueError(f"eom: expected true/false, got {kw['eom']!r}")
        kw["eom"] = v in ("1", "true", "yes", "y")
    return TermSheet(**kw)


def iter_terms(path) -> Iterator[ParsedRow]:
    for line, d, err in _rows(path, TERM_REQUIRED, TERM_FIELDS):
        bid = (d or {}).get("bond_id", "")
        if d is None:
            yield ParsedRow(line, bid, None, err)
            continue
        try:
            yield ParsedRow(line, bid, _term_from_dict(d))
        except (TypeError, ValueError, ArithmeticError) as exc:
            yield ParsedRow(line, bid, None, str(exc))


def iter_quotes(path) -> Iterator[ParsedRow]:
    for line, d, err in _rows(path, QUOTE_REQUIRED, QUOTE_FIELDS):
        bid = (d or {}).get("bond_id", "")
        if d is None:
            yield ParsedRow(line, bid, None, err)
            continue
        try:
            yield ParsedRow(line, bid, MarketQuote(**d))
        except (TypeError, ValueError, ArithmeticError) as exc:
            yield ParsedRow(line, bid, None, str(exc))


def _strict(rows: Iterable[ParsedRow], path) -> list:
    out = []
    for r in rows:
        if r.value is None:
            raise ValueError(f"{path}:{r.line}: {r.error}")
        out.append(r.value)
    return out


def read_terms(path) -> List[TermSheet]:
    """Strict reader: raises ``ValueError('<path>:<line>: reason')`` on the first bad row."""
    return _strict(iter_terms(path), path)


def read_quotes(path) -> List[MarketQuote]:
    return _strict(iter_quotes(path), path)


def write_terms(path, terms: Iterable[TermSheet]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(TERM_FIELDS)
        for t in terms:
            w.writerow([_s(getattr(t, f)) for f in TERM_FIELDS])


def write_quotes(path, quotes: Iterable[MarketQuote]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(QUOTE_FIELDS)
        for q in quotes:
            w.writerow([_s(getattr(q, f)) for f in QUOTE_FIELDS])


# ------------------------------------------------------------------------------------- results

def _f(x: float, nd: int) -> str:
    if x is None or not math.isfinite(x):
        return ""
    s = f"{x:.{nd}f}"
    return "0." + "0" * nd if s == "-0." + "0" * nd else s


def _curve_clean(res: BatchResult, i: int) -> str:
    x = float(res.risk["curve_dirty"][i])
    if not math.isfinite(x) or res.accrued[i] is None:
        return ""
    return str(float_to_decimal(x) - res.accrued[i])


def results_rows(res: BatchResult):
    for i in range(len(res)):
        ok = res.status[i] == "OK"
        yield [
            res.bond_id[i], _s(res.settle[i]), res.quote_type[i], res.status[i],
            _f(float(res.ytm[i]), 12) if ok else "",
            _s(res.clean[i]), _s(res.accrued[i]), _s(res.dirty[i]), _s(res.accrued_amount[i]),
            *[_f(float(res.risk[k][i]), 10) if ok else "" for k in RISK_FIELDS],
            _f(float(res.risk["z_spread"][i]), 12) if ok else "",
            _curve_clean(res, i) if ok else "",
            _f(float(res.risk["curve_dv01"][i]), 10) if ok else "",
            str(int(res.iterations[i])), res.error[i],
        ]


def result_records(res: BatchResult):
    """Typed dicts for JSON output: exact Decimals as strings, floats as numbers, null if absent."""
    for row in results_rows(res):
        rec = {}
        for k, v in zip(RESULT_FIELDS, row):
            if v == "":
                rec[k] = None
            elif k == "ytm_iterations":
                rec[k] = int(v)
            elif k in ("ytm", "z_spread", "curve_dv01") or k in RISK_FIELDS:
                rec[k] = float(v)
            else:
                rec[k] = v
        yield rec


class ResultWriter:
    """Incremental results writer (``csv`` or ``jsonl``), safe for streaming chunks."""

    def __init__(self, path, fmt: str = "csv"):
        if fmt not in ("csv", "jsonl"):
            raise ValueError("format must be 'csv' or 'jsonl'")
        self.fmt = fmt
        self.fh = open(path, "w", newline="")
        if fmt == "csv":
            self.w = csv.writer(self.fh, lineterminator="\n")
            self.w.writerow(RESULT_FIELDS)

    def write(self, res: BatchResult) -> None:
        if self.fmt == "csv":
            self.w.writerows(results_rows(res))
        else:
            for rec in result_records(res):
                self.fh.write(json.dumps(rec, separators=(",", ":")) + "\n")

    def close(self) -> None:
        self.fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def write_results(path, res: BatchResult, fmt: str = "csv") -> None:
    with ResultWriter(path, fmt) as w:
        w.write(res)


class Summary:
    """Streaming summary statistics (constant memory in the number of bonds)."""

    METRICS = {"ytm": None, "modified_duration": "modified", "convexity": "convexity",
               "dv01_per_100": "dv01"}

    def __init__(self):
        self.bonds = self.ok = self.px = 0
        self.it_hist = np.zeros(1, dtype=np.int64)
        self.errors_by_reason: dict = {}
        self.acc = {k: [math.inf, -math.inf, 0.0] for k in self.METRICS}

    def update(self, res: BatchResult) -> None:
        ok = np.array([s == "OK" for s in res.status], dtype=bool)
        self.bonds += len(res)
        self.ok += int(ok.sum())
        for bid, s, e in zip(res.bond_id, res.status, res.error):
            if s != "OK":
                key = e[len(bid) + 2:] if bid and e.startswith(bid + ": ") else e
                key = _NUM.sub("#", key)[:80]
                self.errors_by_reason[key] = self.errors_by_reason.get(key, 0) + 1
        px = np.array([q == "price" for q in res.quote_type], dtype=bool) & ok
        self.px += int(px.sum())
        if px.any():
            h = np.bincount(res.iterations[px])
            if len(h) > len(self.it_hist):
                h, self.it_hist = self.it_hist, h
            self.it_hist[:len(h)] += h
        if ok.any():
            for k, src in self.METRICS.items():
                a = (res.ytm if src is None else res.risk[src])[ok]
                acc = self.acc[k]
                acc[0] = min(acc[0], float(a.min()))
                acc[1] = max(acc[1], float(a.max()))
                acc[2] += float(np.cumsum(a)[-1])  # sequential sum: deterministic

    def to_dict(self) -> dict:
        it = None
        if self.px:
            ks = np.arange(len(self.it_hist))
            cum = np.cumsum(self.it_hist)
            it = {"mean": round(float((ks * self.it_hist).sum() / self.px), 4),
                  "p99": int(ks[np.searchsorted(cum, 0.99 * self.px)]),
                  "max": int(ks[self.it_hist > 0].max())}
        stats = {}
        for k, (lo, hi, sm) in self.acc.items():
            stats[k] = None if not self.ok else {"min": round(lo, 8), "mean": round(sm / self.ok, 8),
                                                 "max": round(hi, 8)}
        top = sorted(self.errors_by_reason.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
        return {"bonds": self.bonds, "priced_ok": self.ok, "errors": self.bonds - self.ok,
                "price_quotes_solved": self.px, "ytm_iterations": it,
                "top_error_reasons": dict(top), **stats}


def summary(res: BatchResult) -> dict:
    s = Summary()
    s.update(res)
    return s.to_dict()


def write_json(path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
