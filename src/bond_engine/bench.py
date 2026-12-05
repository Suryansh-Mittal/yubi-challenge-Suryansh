"""Benchmarks for `make bench` (``python -m bond_engine.bench``).

Measures, for N in BENCH_SIZES (default 10k, 100k, 1M):
  * end-to-end batch throughput (compile + vectorised kernel + assembly), yield quotes and
    price quotes (YTM solve), single process and all cores;
  * kernel-only throughput on pre-compiled matrices: vectorised vs a naive per-bond loop;
  * p50 / p99 single-bond latency through the scalar API;
  * YTM solver iteration counts.
Writes out/bench_results.json and prints a markdown summary.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

from .batch import blocks as make_blocks, compile_all, price_batch
from .datagen import DEFAULT_AS_OF, generate
from .models import MarketQuote
from .pricing import pack, price_from_yield_matrix, solve_yield_matrix
from .risk import risk_matrix

SIZES = [int(x) for x in os.environ.get("BENCH_SIZES", "10000,100000,1000000").split(",")]
WORKERS = int(os.environ.get("BENCH_WORKERS", "0")) or (os.cpu_count() or 1)
NAIVE_N = 2000  # naive loop is timed on a sample and reported per bond
REPEATS = int(os.environ.get("BENCH_REPEATS", "5"))


def stat(samples):
    """Median and inter-quartile range of repeated throughput measurements (bonds/s)."""
    a = np.asarray(samples, dtype=float)
    q1, med, q3 = np.percentile(a, [25, 50, 75])
    return {"median": round(float(med)), "iqr": [round(float(q1)), round(float(q3))],
            "cv_pct": round(float(a.std(ddof=1) / a.mean() * 100), 1) if len(a) > 1 else 0.0,
            "runs": len(a)}


def fmt(st):
    return f"{st['median']:,} (IQR {st['iqr'][0]:,}-{st['iqr'][1]:,})"


def env() -> dict:
    cpu = platform.processor() or ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    ram = None
    try:
        ram = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (ValueError, OSError, AttributeError):
        pass
    return {"cpu": cpu, "logical_cores": os.cpu_count(), "ram_gib": ram,
            "python": sys.version.split()[0], "numpy": np.__version__, "platform": platform.platform()}


def universe(n: int, seed: int = 99):
    """Mixed workload: 70% in-sample, 20% out-of-sample, 10% stress, all yield-quoted."""
    parts = [("in_sample", int(n * 0.7)), ("out_of_sample", int(n * 0.2))]
    parts.append(("stress", n - sum(k for _, k in parts)))
    terms, quotes = [], []
    for u, k in parts:
        t, q = generate(k, seed=seed, universe=u, price_quote_share=0.0)
        terms += t
        quotes += q
    return terms, quotes


def timed(fn, *a, **kw):
    t = time.perf_counter()
    r = fn(*a, **kw)
    return r, time.perf_counter() - t


def main() -> None:
    out = {"env": env(), "workers": WORKERS, "as_of": str(DEFAULT_AS_OF), "runs": []}
    print(f"environment: {json.dumps(out['env'])}\n")
    for n in SIZES:
        (terms, yq), t_gen = timed(universe, n)
        row = {"n": n, "gen_s": round(t_gen, 2)}
        modes = [1, WORKERS] if n <= 100_000 and WORKERS > 1 else [WORKERS]
        reps = REPEATS if n <= 100_000 else max(3, REPEATS // 2)
        res = None
        for w in modes:
            samples = []
            for _ in range(reps):
                res, dt = timed(price_batch, terms, yq, workers=w)
                samples.append(n / dt)
            row[f"e2e_yield_w{w}_bps"] = stat(samples)
        pq = [MarketQuote(t.bond_id, trade_date=DEFAULT_AS_OF, clean_price=c) for t, c in zip(terms, res.clean)]
        samples = []
        for _ in range(reps):
            res_p, dt = timed(price_batch, terms, pq, workers=WORKERS)
            samples.append(n / dt)
        row[f"e2e_price_w{WORKERS}_bps"] = stat(samples)
        it = res_p.iterations[np.array([s == "OK" for s in res_p.status])]
        row["ytm_iter"] = {"mean": round(float(it.mean()), 3), "p50": int(np.percentile(it, 50)),
                           "p99": int(np.percentile(it, 99, method="higher")), "max": int(it.max())}
        row["errors"] = int(sum(s != "OK" for s in res_p.status))

        # kernel only: compile once, then time the vectorised maths (bucketed like batch.py)
        compiled, _ = compile_all(terms, yq)
        compiled = sorted((b for b in compiled if b is not None), key=lambda b: b.n_flows)
        blocks = [pack(compiled[s:e]) for s, e in make_blocks([b.n_flows for b in compiled])]
        targets = [price_from_yield_matrix(cf, tt, f, np.full(len(f), 0.07)) for cf, tt, f in blocks]
        samples = []
        for _ in range(reps):
            t = time.perf_counter()
            for (cf, tt, f), tg in zip(blocks, targets):
                y, _, _ = solve_yield_matrix(cf, tt, f, tg)
                risk_matrix(cf, tt, f, y)
            samples.append(len(compiled) / (time.perf_counter() - t))
        row["kernel_vectorised_bps"] = stat(samples)
        if n == SIZES[0]:
            sample = compiled[:: max(1, len(compiled) // NAIVE_N)][:NAIVE_N]
            singles = [pack([b]) for b in sample]
            tg1 = [price_from_yield_matrix(cf, tt, f, np.array([0.07])) for cf, tt, f in singles]
            lat = []
            t = time.perf_counter()
            for (cf, tt, f), tg in zip(singles, tg1):
                t0 = time.perf_counter_ns()
                y, _, _ = solve_yield_matrix(cf, tt, f, tg)
                risk_matrix(cf, tt, f, y)
                lat.append(time.perf_counter_ns() - t0)
            row["kernel_naive_loop_bps"] = round(len(sample) / (time.perf_counter() - t))
            row["kernel_latency_us"] = {"p50": round(np.percentile(lat, 50) / 1e3, 1),
                                        "p99": round(np.percentile(lat, 99) / 1e3, 1)}
            # full single-bond path (compile + solve + risk + Decimal assembly) via the batch API
            lat = []
            for i in range(0, n, max(1, n // NAIVE_N)):
                t0 = time.perf_counter_ns()
                price_batch([terms[i]], [pq[i]])
                lat.append(time.perf_counter_ns() - t0)
            row["e2e_single_bond_latency_us"] = {"p50": round(np.percentile(lat, 50) / 1e3, 1),
                                                 "p99": round(np.percentile(lat, 99) / 1e3, 1)}
        out["runs"].append(row)
        print(json.dumps(row))
        del terms, yq, pq, res, res_p, compiled, blocks, targets

    dest = Path(os.environ.get("BENCH_OUT", "out")) / "bench_results.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nthroughput in bonds/s, median of {REPEATS} runs (1M: {max(3, REPEATS // 2)}), IQR in brackets")
    print("| N | e2e yield-quotes 1 core | e2e yield-quotes all cores | e2e price-quotes (YTM solve) all cores "
          "| kernel vectorised | YTM iters mean/p99/max |")
    print("|---|---|---|---|---|---|")
    for r in out["runs"]:
        one = r.get("e2e_yield_w1_bps")
        it = r["ytm_iter"]
        print(f"| {r['n']:,} | {fmt(one) if one else '-'} | {fmt(r[f'e2e_yield_w{WORKERS}_bps'])} "
              f"| {fmt(r[f'e2e_price_w{WORKERS}_bps'])} | {fmt(r['kernel_vectorised_bps'])} "
              f"| {it['mean']}/{it['p99']}/{it['max']} |")
    r0 = out["runs"][0]
    if "kernel_naive_loop_bps" in r0:
        print(f"\nnaive per-bond loop (kernel, N=1 calls): {r0['kernel_naive_loop_bps']:,} bonds/s; "
              f"latency p50 {r0['kernel_latency_us']['p50']} us, p99 {r0['kernel_latency_us']['p99']} us")
        print(f"single bond end-to-end (compile + solve + risk + Decimal): p50 "
              f"{r0['e2e_single_bond_latency_us']['p50']} us, p99 {r0['e2e_single_bond_latency_us']['p99']} us")
    print(f"results written to {dest}")


if __name__ == "__main__":
    main()
