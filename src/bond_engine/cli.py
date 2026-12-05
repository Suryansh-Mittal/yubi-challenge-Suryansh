"""Command-line interface.

    bond-engine run    [--n N] [--seed S] [--out DIR] [--workers W]   # end-to-end demo (make run)
    bond-engine gen    --universe U --n N [--seed S] --out DIR        # write sample CSVs
    bond-engine price  --terms T.csv --quotes Q.csv --out R.csv       # price your own files
    bond-engine quote  --coupon 0.0725 --maturity 2034-06-15 ...      # one bond -> JSON
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import date
from decimal import Decimal
from pathlib import Path

from . import __version__
from .batch import RISK_FIELDS, price_batch, price_with_errors
from .curve import load_curve_csv, write_curve_csv
from .datagen import DEFAULT_AS_OF, UNIVERSES, generate, sample_curve
from .io import (InputFileError, ResultWriter, Summary, iter_quotes, iter_terms,
                 read_quotes, read_terms, summary, write_json, write_quotes, write_results,
                 write_terms)
from .models import PRESETS, MarketQuote, TermSheet, from_preset


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _workers(arg: int) -> int:
    return arg if arg > 0 else max(1, min(os.cpu_count() or 1, 8))


def cmd_run(a) -> int:
    t_start = time.perf_counter()
    out = Path(a.out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    sizes = {"in_sample": a.n, "out_of_sample": max(1, a.n // 4), "stress": max(1, a.n // 10)}
    workers = _workers(a.workers)
    print(f"bond-engine {__version__} | seed={a.seed} | as-of {DEFAULT_AS_OF} | workers={workers}")
    print(f"{'universe':<14}{'bonds':>9}{'ok':>9}{'errors':>8}{'gen s':>8}{'price s':>9}"
          f"{'bonds/s':>11}{'ytm it(mean/max)':>18}")
    report = {"version": __version__, "seed": a.seed, "as_of": str(DEFAULT_AS_OF), "universes": {}}
    curve = sample_curve(a.seed)
    write_curve_csv(out / "data" / "curve.csv", curve)
    curve = load_curve_csv(out / "data" / "curve.csv")   # price off the file, as a user would
    for u, n in sizes.items():
        t0 = time.perf_counter()
        terms, quotes = generate(n, seed=a.seed, universe=u)
        tp, qp = out / "data" / f"{u}_terms.csv", out / "data" / f"{u}_quotes.csv"
        write_terms(tp, terms)
        write_quotes(qp, quotes)
        t1 = time.perf_counter()
        # price from the CSV files, exactly as a user would
        terms, quotes = read_terms(tp), read_quotes(qp)
        t2 = time.perf_counter()
        res = price_batch(terms, quotes, workers=workers, curve=curve)
        t3 = time.perf_counter()
        rp = out / f"results_{u}.csv"
        write_results(rp, res)
        s = summary(res)
        s["results_sha256"] = _sha256(rp)
        report["universes"][u] = s
        it = s["ytm_iterations"] or {"mean": 0, "max": 0}
        print(f"{u:<14}{s['bonds']:>9}{s['priced_ok']:>9}{s['errors']:>8}{t1 - t0:>8.2f}{t3 - t2:>9.2f}"
              f"{n / max(t3 - t2, 1e-9):>11,.0f}{it['mean']:>11.2f} / {it['max']:<4}")
    write_json(out / "summary.json", report)

    # Determinism self-check: re-price the in-sample file shuffled, single-process.
    terms, quotes = read_terms(out / "data" / "in_sample_terms.csv"), read_quotes(out / "data" / "in_sample_quotes.csv")
    order = sorted(range(len(terms)), key=lambda i: hashlib.sha256(terms[i].bond_id.encode()).hexdigest())
    res = price_batch([terms[i] for i in order], [quotes[i] for i in order], workers=1, curve=curve)
    check = out / "determinism_check.csv"
    write_results(check, res)
    lines = lambda p: sorted(p.read_text().splitlines()[1:])  # noqa: E731
    same = lines(check) == lines(out / "results_in_sample.csv")
    check.unlink()
    print(f"determinism: shuffled single-process re-run == parallel run: {'PASS' if same else 'FAIL'}")
    print(f"results + summary.json written to {out.resolve()}  (total {time.perf_counter() - t_start:.1f}s)")
    _print_sample(out / "results_in_sample.csv")
    return 0 if same else 1


def _print_sample(path: Path, k: int = 3) -> None:
    rows = path.read_text().splitlines()
    head = rows[0].split(",")
    want = ["bond_id", "settle_date", "quote_type", "ytm", "clean_price", "accrued_interest",
            "dirty_price", "modified", "convexity", "dv01"]
    idx = [head.index(w) for w in want]
    print("\nsample (per 100 face):")
    print("  " + " | ".join(want))
    for r in rows[1:1 + k]:
        c = r.split(",")
        print("  " + " | ".join(c[i] for i in idx))


def cmd_gen(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    terms, quotes = generate(a.n, seed=a.seed, universe=a.universe)
    write_terms(out / f"{a.universe}_terms.csv", terms)
    write_quotes(out / f"{a.universe}_quotes.csv", quotes)
    print(f"wrote {len(terms)} bonds to {out}")
    return 0


def cmd_price(a) -> int:
    """Stream quotes in chunks of ``--chunk`` rows: memory stays bounded for any file size.

    Exit codes: 0 = every row priced, 1 = finished but some rows are ERROR rows,
    2 = unusable input (missing file / required columns) or bad arguments.
    """
    t0 = time.perf_counter()
    curve = load_curve_csv(a.curve) if a.curve else None
    terms: dict = {}
    term_errors: dict = {}
    for r in iter_terms(a.terms):
        if not r.bond_id:
            continue  # nothing can reference an id-less row
        if r.bond_id in terms or r.bond_id in term_errors:
            terms.pop(r.bond_id, None)
            term_errors[r.bond_id] = f"duplicate bond_id {r.bond_id!r} in {a.terms} (line {r.line})"
        elif r.value is None:
            term_errors[r.bond_id] = f"invalid term sheet ({a.terms}:{r.line}): {r.error}"
        else:
            terms[r.bond_id] = r.value
    summ = Summary()
    workers = _workers(a.workers)
    with ResultWriter(a.out, a.format) as w:
        chunk = []

        def flush():
            res = price_with_errors(chunk, workers=workers, curve=curve)
            w.write(res)
            summ.update(res)
            chunk.clear()

        for r in iter_quotes(a.quotes):
            if r.value is None:
                chunk.append((r.bond_id, None, None, f"invalid quote ({a.quotes}:{r.line}): {r.error}"))
            elif r.bond_id in term_errors:
                chunk.append((r.bond_id, None, r.value, term_errors[r.bond_id]))
            elif r.bond_id not in terms:
                chunk.append((r.bond_id, None, r.value, f"unknown bond_id {r.bond_id!r} (not in {a.terms})"))
            else:
                chunk.append((r.bond_id, terms[r.bond_id], r.value, ""))
            if len(chunk) >= a.chunk:
                flush()
        if chunk:
            flush()
    s = summ.to_dict()
    s["elapsed_s"] = round(time.perf_counter() - t0, 3)
    if a.summary:
        write_json(a.summary, s)
    print(json.dumps(s, indent=2, sort_keys=True))
    print(f"priced {s['bonds']} quotes ({s['errors']} errors) in {s['elapsed_s']:.2f}s -> {a.out}",
          file=sys.stderr)
    return 0 if s["errors"] == 0 else 1


def cmd_quote(a) -> int:
    fields = dict(bond_id=a.id, face=Decimal(a.face), coupon_rate=Decimal(a.coupon),
                  issue_date=a.issue, maturity_date=a.maturity)
    for k in ("frequency", "day_count", "calendar", "business_day_convention", "first_coupon_date"):
        v = getattr(a, k)
        if v is not None:
            fields[k] = v
    if not a.preset:
        fields.setdefault("frequency", 2)
    term = from_preset(a.preset, **fields) if a.preset else TermSheet(**fields)
    q = MarketQuote(a.id, settle_date=a.settle, trade_date=a.trade,
                    clean_price=a.price, ytm=a.ytm)
    res = price_batch([term], [q], curve=load_curve_csv(a.curve) if a.curve else None)
    if res.status[0] != "OK":
        print(json.dumps({"bond_id": a.id, "status": "ERROR", "error": res.error[0]}, indent=2))
        return 1
    out = {
        "bond_id": a.id, "settle_date": str(res.settle[0]), "status": "OK",
        "ytm": round(float(res.ytm[0]), 12), "clean_price": str(res.clean[0]),
        "accrued_interest": str(res.accrued[0]), "dirty_price": str(res.dirty[0]),
        "accrued_amount": str(res.accrued_amount[0]), "ytm_iterations": int(res.iterations[0]),
        **{k: round(float(res.risk[k][0]), 10) for k in RISK_FIELDS},
    }
    if a.curve:
        out["z_spread"] = round(float(res.risk["z_spread"][0]), 12)
        out["curve_dirty_price"] = round(float(res.risk["curve_dirty"][0]), 10)
        out["curve_dv01"] = round(float(res.risk["curve_dv01"][0]), 10)
    print(json.dumps(out, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bond-engine", description="Deterministic bond pricing engine")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="generate sample data, price it, write results (make run)")
    r.add_argument("--n", type=int, default=20000, help="in-sample bonds (out-of-sample n/4, stress n/10)")
    r.add_argument("--seed", type=int, default=20261206)
    r.add_argument("--out", default="out")
    r.add_argument("--workers", type=int, default=0, help="0 = auto")
    r.set_defaults(fn=cmd_run)

    g = sub.add_parser("gen", help="write seeded sample term sheets and quotes")
    g.add_argument("--universe", choices=UNIVERSES, default="in_sample")
    g.add_argument("--n", type=int, default=1000)
    g.add_argument("--seed", type=int, default=20261206)
    g.add_argument("--out", default="out/data")
    g.set_defaults(fn=cmd_gen)

    pr = sub.add_parser("price", help="price term-sheet and quote CSV files")
    pr.add_argument("--terms", required=True)
    pr.add_argument("--quotes", required=True)
    pr.add_argument("--out", default="results.csv")
    pr.add_argument("--summary", help="optional JSON summary path")
    pr.add_argument("--workers", type=int, default=0, help="processes; 0 = auto (results identical)")
    pr.add_argument("--format", choices=["csv", "jsonl"], default="csv")
    pr.add_argument("--chunk", type=int, default=200_000, help="quotes per streamed chunk")
    pr.add_argument("--curve", help="zero curve CSV (tenor_years,zero_rate): adds Z-spread, curve price, curve DV01")
    pr.set_defaults(fn=cmd_price)

    q = sub.add_parser("quote", help="price one bond, print JSON")
    q.add_argument("--id", default="BOND")
    q.add_argument("--preset", choices=sorted(PRESETS))
    q.add_argument("--face", default="100")
    q.add_argument("--coupon", required=True, help="annual rate as a fraction, e.g. 0.0725")
    q.add_argument("--issue", required=True)
    q.add_argument("--maturity", required=True)
    q.add_argument("--frequency", type=int, help="coupons per year (default 2 without a preset)")
    q.add_argument("--day-count", dest="day_count")
    q.add_argument("--calendar")
    q.add_argument("--bdc", dest="business_day_convention")
    q.add_argument("--first-coupon", dest="first_coupon_date")
    q.add_argument("--settle")
    q.add_argument("--trade")
    q.add_argument("--price", help="clean price per 100 face")
    q.add_argument("--ytm", help="yield as a fraction")
    q.add_argument("--curve", help="zero curve CSV for Z-spread / curve price")
    q.set_defaults(fn=cmd_quote)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if getattr(args, "chunk", 1) < 1 or getattr(args, "n", 1) < 0:
        print("error: --chunk must be >= 1 and --n >= 0", file=sys.stderr)
        return 2
    try:
        return args.fn(args)
    except (InputFileError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
