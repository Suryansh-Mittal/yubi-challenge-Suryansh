"""CSV / JSON input and output with fixed, deterministic formatting."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import fields
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import numpy as np

from .batch import RISK_FIELDS, BatchResult
from .models import MarketQuote, TermSheet

__all__ = ["write_terms", "read_terms", "write_quotes", "read_quotes", "write_results",
           "results_rows", "summary"]

TERM_FIELDS = [f.name for f in fields(TermSheet)]
QUOTE_FIELDS = [f.name for f in fields(MarketQuote)]
RESULT_FIELDS = (["bond_id", "settle_date", "quote_type", "status", "ytm", "clean_price",
                  "accrued_interest", "dirty_price", "accrued_amount"] + list(RISK_FIELDS)
                 + ["ytm_iterations", "error"])


def _s(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (date, Decimal)):
        return str(v)
    return str(v)


def write_terms(path, terms: Iterable[TermSheet]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(TERM_FIELDS)
        for t in terms:
            w.writerow([_s(getattr(t, f)) for f in TERM_FIELDS])


def read_terms(path) -> List[TermSheet]:
    out = []
    with open(path, newline="") as fh:
        for line, row in enumerate(csv.DictReader(fh), start=2):
            try:
                kw = {k: v for k, v in row.items() if k in TERM_FIELDS and v not in (None, "")}
                for k in ("frequency", "settlement_lag"):
                    if k in kw:
                        kw[k] = int(kw[k])
                if "eom" in kw:
                    kw["eom"] = kw["eom"].strip().lower() in ("1", "true", "yes", "y")
                out.append(TermSheet(**kw))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line}: {exc}") from None
    return out


def write_quotes(path, quotes: Iterable[MarketQuote]) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(QUOTE_FIELDS)
        for q in quotes:
            w.writerow([_s(getattr(q, f)) for f in QUOTE_FIELDS])


def read_quotes(path) -> List[MarketQuote]:
    out = []
    with open(path, newline="") as fh:
        for line, row in enumerate(csv.DictReader(fh), start=2):
            try:
                kw = {k: v for k, v in row.items() if k in QUOTE_FIELDS and v not in (None, "")}
                out.append(MarketQuote(**kw))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line}: {exc}") from None
    return out


def _f(x: float, nd: int) -> str:
    if x is None or not math.isfinite(x):
        return ""
    s = f"{x:.{nd}f}"
    return "0." + "0" * nd if s == "-0." + "0" * nd else s


def results_rows(res: BatchResult):
    for i in range(len(res)):
        ok = res.status[i] == "OK"
        yield [
            res.bond_id[i], _s(res.settle[i]), res.quote_type[i], res.status[i],
            _f(float(res.ytm[i]), 12) if ok else "",
            _s(res.clean[i]), _s(res.accrued[i]), _s(res.dirty[i]), _s(res.accrued_amount[i]),
            *[_f(float(res.risk[k][i]), 10) if ok else "" for k in RISK_FIELDS],
            str(int(res.iterations[i])), res.error[i],
        ]


def write_results(path, res: BatchResult) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(RESULT_FIELDS)
        w.writerows(results_rows(res))


def summary(res: BatchResult) -> dict:
    ok = np.array([s == "OK" for s in res.status], dtype=bool)
    n_ok = int(ok.sum())

    def stats(a):
        a = a[ok]
        if a.size == 0:
            return None
        return {"min": round(float(a.min()), 8), "median": round(float(np.median(a)), 8),
                "max": round(float(a.max()), 8)}

    px = np.array([q == "price" for q in res.quote_type], dtype=bool) & ok
    it = res.iterations[px]
    return {
        "bonds": len(res),
        "priced_ok": n_ok,
        "errors": len(res) - n_ok,
        "price_quotes_solved": int(px.sum()),
        "ytm_iterations": None if it.size == 0 else {
            "mean": round(float(it.mean()), 4), "p99": int(np.percentile(it, 99, method="higher")),
            "max": int(it.max())},
        "ytm": stats(res.ytm),
        "modified_duration": stats(res.risk["modified"]),
        "convexity": stats(res.risk["convexity"]),
        "dv01_per_100": stats(res.risk["dv01"]),
    }


def write_json(path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
