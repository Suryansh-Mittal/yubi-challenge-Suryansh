# High-Precision Bond Pricing Engine

Yubi Engineering Campus Challenge, **Problem 1**. A deterministic, high-throughput pricer for
fixed-rate bullet bonds: term-sheet conventions, day counts, business-day calendars, coupon schedules
with stubs, accrued interest, clean/dirty price, price-to-yield and yield-to-price, and price
sensitivity to yield (Macaulay/modified duration, convexity, DV01, effective duration/convexity).
With a zero-coupon yield curve as market data it also gives the curve price, the Z-spread and the
curve DV01.

## Run it

```bash
make run          # generate seeded sample data, price it, write out/ (about 10 s)
make test         # unit, edge-case, adversarial-input and Hypothesis property tests
make bench        # throughput / latency benchmarks -> out/bench_results.json (about 10 min incl. 1M bonds, 5 repeats)

# or fully containerised (plain Dockerfile, any Docker engine)
docker build -t bond-engine . && docker run --rm bond-engine
make docker-run   # same, with results written to ./out on the host
make docker-test  # test suite inside the container
```

`make` picks the first available toolchain: **uv** (fetches Python 3.11 itself if needed), else
**python3.11**, else **docker**. The first two build `.venv` from the single hash-pinned lockfile
`requirements.lock`; every dependency is pinned with `==`. No network access is needed at runtime.

`make run` writes `out/data/*_{terms,quotes}.csv`, `out/results_<universe>.csv` and
`out/data/curve.csv` (a seeded Nelson-Siegel zero curve, used for every run) and
`out/summary.json` (counts, YTM iterations, risk ranges, top error reasons and a SHA-256 for each
results file). It ends with a determinism self-check: it re-prices the in-sample file in shuffled
order on one process and compares the result with the parallel run.

## For evaluators: pricing your own data

```bash
# local (any make target creates .venv first)
.venv/bin/python -m bond_engine.cli price --terms terms.csv --quotes quotes.csv --out results.csv [--format jsonl] \
    [--workers N] [--chunk ROWS] [--summary summary.json] [--curve curve.csv]
# docker
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/data:/data" bond-engine price \
    --terms /data/terms.csv --quotes /data/quotes.csv --out /data/results.csv --summary /data/summary.json
```

* **Input.** CSV with a header row. Column names are case- and space-insensitive and a UTF-8 BOM is
  fine. `terms.csv` needs `bond_id, face, coupon_rate, frequency, issue_date, maturity_date`; the
  optional columns are `day_count, first_coupon_date, business_day_convention, calendar,
  settlement_lag, currency, eom, stub`. `quotes.csv` needs `bond_id`, one of `trade_date` /
  `settle_date`, and exactly one of `clean_price` (per 100 face) / `ytm` (a fraction: 0.0725 = 7.25%).
  `coupon_rate` is a fraction too. `.venv/bin/python -m bond_engine.cli gen --universe out_of_sample --n 100` writes
  example files.
* **Output.** One row per quote, in quote order. `status` is `OK` or `ERROR`, and `error` gives the
  file, line and reason. Prices and accrued interest are exact decimals per 100 face; `ytm` and the
  risk measures are floats. JSONL output carries the same fields, typed.
* **Yield curve (optional).** `--curve curve.csv` with columns `tenor_years, zero_rate`
  (continuously compounded fractions, tenors strictly increasing). Rates are interpolated linearly
  and held flat outside the pillars; time to each cash flow is ACT/365F from settlement to the
  business-day-adjusted payment date. It fills `z_spread` (constant spread over the curve that
  reprices the bond's dirty price), `curve_clean_price` (price at zero spread, per 100) and
  `curve_dv01` (price change for a 1bp parallel curve shift). Without `--curve` these are blank.
  A bad curve file exits with code `2`.
* **Robustness.** A malformed row (bad number or date, unknown day count, duplicate or unknown
  `bond_id`, unreachable price, binary garbage) becomes an `ERROR` row and the batch continues.
  Quotes are streamed in chunks (`--chunk`, default 200,000), so memory stays bounded for any file
  size.
* **Exit codes.** `0` means every row priced. `1` means the run finished but some rows are `ERROR`.
  `2` means unusable input (missing file, missing required columns, duplicate header) or bad
  arguments.
* **Determinism.** Output bytes do not depend on `--workers`, `--chunk`, input order or machine
  load.

Other commands:

```bash
# one bond, JSON out
.venv/bin/python -m bond_engine.cli quote --preset IN_GSEC --coupon 0.0718 --issue 2023-07-24 \
    --maturity 2033-07-24 --settle 2026-12-07 --price 101.25
# just the sample data
.venv/bin/python -m bond_engine.cli gen --universe stress --n 1000 --out data/
```

## Architecture and execution flow

```
term sheets + quotes (CSV / objects)
        |
        v
 models.py        frozen, strictly validated TermSheet / MarketQuote (Decimal money, ISO dates)
        |
        v
 compile (per bond, exact)                                   pricing.compile_bond
   settlement   = trade date + lag business days            calendar.py
   schedule     = O(1) ScheduleShape rolled back from maturity  schedule.py
   locate       current period; elapsed period-units        daycount.py
   cash flows   Fraction amounts, times t0, t0+1, ...
   accrued      exact Fraction -> Decimal (1e-10 per 100)
        |
        v
 bucket + pack   sort by #cash flows, cache-sized (rows x cols) blocks,   batch.py
                 zero-padded float64 matrices CF[N,M], T[N,M]
        |
        v
 vectorised kernel (NumPy, all bonds of a block at once)    pricing.py / risk.py
   price quotes  -> safeguarded Newton YTM solve (bracket [-50%, 500%], tol 1e-12, <= 100 iter)
   yield quotes  -> dirty price
   both          -> Macaulay, modified, convexity, DV01, effective duration/convexity
        |
        v
 assemble        Decimal clean/dirty/accrued, scatter back to input order       batch.py
        |
        v
 io.py           fixed-format CSV + JSON summary                                cli.py
```

`batch.price_batch(..., workers=W)` splits the input into contiguous chunks, runs the same
pipeline in a process pool, and concatenates the results in order.

| Module | Responsibility |
|---|---|
| `models.py` | `TermSheet`, `MarketQuote`, presets `IN_GSEC`, `IN_CORP`, `US_TSY`, `EUR_CORP` |
| `daycount.py` | 30/360 Bond Basis, 30/360 US (SIA Feb-EOM rules), 30E/360, ACT/360, ACT/365F, ACT/ACT ISDA, ACT/ACT ICMA. Registry: `@register("NAME")` adds a convention |
| `calendar.py` | Weekends, holiday sets (CSV loader) and rule-based fixed-date holidays; Following, Modified Following, Preceding, Modified Preceding; business-day settlement lag |
| `schedule.py` | Backward generation from maturity, short or long first stub, explicit first-coupon date, end-of-month rule, ICMA notional periods. `ScheduleShape` locates the current period without materialising the schedule |
| `pricing.py` | Accrued interest, clean/dirty price, vectorised price and YTM solver, scalar API |
| `risk.py` | Analytic and bump-and-reprice sensitivities |
| `curve.py` | Zero curve (CSV, interpolation, parallel shift), vectorised curve PV, Z-spread solver, curve DV01 |
| `batch.py` | Bucketing, blocking, multiprocessing, error rows |
| `datagen.py` | Seeded `in_sample` / `out_of_sample` / `stress` universes |
| `io.py`, `cli.py` | CSV/JSON in and out, entry points |

## Conventions and maths

* **Time axis.** Cash flow *k* is at `t_k` coupon periods from settlement:
  `t_1 = units(current period) - elapsed`, then `+1` per period. A regular period is exactly
  1 unit. A stub is measured with ICMA notional periods (ACT/ACT ICMA) or as
  `f * DCF(start, end)` for other conventions.
* **Coupons.** `face * rate / f * units`, so a regular coupon is always exactly `face*rate/f`.
* **Accrued interest.** `face * rate / f * elapsed`, where `elapsed` is the bond's day-count share
  of the current period (days/days for ICMA). It is computed as an exact `Fraction` and rounded once
  (banker's rounding) to 1e-10 per 100 face. It is 0 on coupon dates and never more than one coupon.
* **Price.** `dirty = sum CF_k (1 + y/f)^(-t_k)` (street convention, compounding at the coupon
  frequency). `clean = dirty - accrued` is computed in `Decimal`, so `dirty == clean + accrued`
  holds exactly.
* **Accrual vs payment dates.** Accrual uses unadjusted dates and payment dates are business-day
  adjusted, which is the standard for fixed-rate bonds.
* **Curve pricing.** `P(s) = sum CF_k exp(-(z(tau_k) + s) tau_k)`. The Z-spread is the `s` with
  `P(s)` equal to the market dirty price, solved with the same safeguarded vectorised Newton as the
  YTM (bracket -100%..500%, tol 1e-12). Curve DV01 = `sum tau_k PV_k * 1e-4`.
* **Price elasticity of demand** is read as price sensitivity to yield: duration, convexity and DV01.

## Determinism

The same input gives byte-identical output whatever the input order, block size or worker count:

1. Each bond's numbers depend only on its own matrix row. Row sums use `np.cumsum(...)[:, -1]`,
   which is strictly sequential. `ndarray.sum` is not, because its pairwise grouping changes with
   the padded width. Padding cells are exact zeros.
2. Solver state (bracket, iterate, stopping) is per row, and so is the starting point
   (see SUBMISSION.md section 8, determinism bug).
3. Money values go through `Fraction` to a single `Decimal` rounding. Floats are written with fixed
   formats. The seeded data generator uses `PCG64`.

`tests/test_batch.py` checks shuffled input, block sizes 1 to 100,000, and 1 versus 3 worker
processes. `make run` re-checks this on every run. Local and Docker runs produce identical SHA-256
hashes.

## Tests (`tests/`)

These are unit and reference tests: Excel `PRICE`/`YIELD` documentation examples, hand-computed day
counts covering leap years, Feb-28/29 and the 31st, and hand-computed accrued interest. Hypothesis
properties over random valid bonds (1-100y, every day count and frequency, stubs, EOM, negative
yields) check:

price -> yield -> price round trip < 1e-9 per 100 · dirty = clean + accrued exactly · price strictly
decreasing in yield · convexity > 0 · accrued = 0 on coupon dates and <= one coupon · par on a coupon
date at y = coupon · zero-coupon closed form · undiscounted flows = face + sum of coupons · analytic vs
bump duration and convexity · Macaulay <= maturity · O(1) schedule equals a naive reference schedule ·
Z-spread round trip and monotonicity · zero spread at the curve price · curve DV01 vs a bumped
curve · vectorised payment dates equal the scalar calendar · determinism under shuffling, blocking
and multiprocessing · invalid input rejected with a clear error.

**QuantLib cross-check** (`tests/test_quantlib.py`, QuantLib 1.44, a hash-pinned test dependency).
Seeded random bonds (1-30y, every frequency, coupons 0-15%, yields -1%..20%) are priced by both
the engine and QuantLib, an independent C++ library:

| Quantity | Conventions | Tolerance |
|---|---|---|
| Accrued interest | all 7 day counts | 1e-9 per 100 |
| Clean / dirty price, YTM | 30/360, 30E/360, ACT/ACT ICMA | 1e-9 per 100 (YTM in price terms) |
| Macaulay / modified duration, convexity, DV01 | same | 1e-10 relative (DV01 1e-9) |
| Curve price, Z-spread, curve DV01 | weekend-adjusted pay dates, linear zero curve | 1e-9, 1e-10, 1e-6 relative |

One convention differs by design: the engine pays a fixed `face * rate / f` coupon each regular
period, while QuantLib pays `rate * DCF(period)`. The two agree wherever a regular period's DCF is
exactly 1/f. For ACT/360, ACT/365F, ACT/ACT ISDA and 30/360 US, the accrued comparison rescales
QuantLib's amount to a 1/f period, which still checks every day counter against QuantLib's.

Run `HYPOTHESIS_PROFILE=ci make test` for 4x more examples per property.

## Limits and assumptions

These cover fixed-rate, option-free bullet bonds only: no floaters, amortisers, calls/puts or
inflation linkers. Final-period money-market (simple) yield is not applied, and yields always
compound at the coupon frequency. Lunar-calendar holidays must be loaded from the official list
with `load_holidays_csv`. Only fixed-date Indian holidays are built in, because the engine
hardcodes no lookup tables.
