# Problem 1 – High-Precision Bond Pricing Engine

**Suryansh Mittal** · VIT-AP University | 23BCE8732
**Repo:** https://github.com/Suryansh-Mittal/yubi-challenge-Suryansh · **Commit SHA:** `37483de4d976626d5df1ac33c10a5640da227c6c` (code frozen here; the next commit only records this SHA)

## 1. Problem Definition
A deterministic, high-throughput pricer for fixed-rate bonds: term sheets + quotes in; accrued interest, clean/dirty price, YTM and risk out, under real day-count, calendar, stub and end-of-month conventions. I read "price elasticity of demand" as **price sensitivity to yield**: Macaulay/modified duration, convexity, DV01, cross-checked by bump-and-reprice effective duration/convexity.

## 2. Solution Approach with Use Case
A desk analyst holds 100k INR bonds (G-Secs 30/360 semi-annual, corporates ACT/365F annual) and a screen of clean prices or yields:
1. Export term sheets and quotes to CSV (or use presets `IN_GSEC`, `IN_CORP`).
2. `bond-engine price --terms t.csv --quotes q.csv` settles each trade (T+lag business days), solves YTM or price, and returns risk.
3. Bad rows become `ERROR` lines with a reason; the batch continues.

Trade-offs: money is exact (`Fraction`, one `Decimal` rounding); discounting is float64 because exponentials have no exact form and vectorise well. Accrual uses unadjusted dates; payments are business-day adjusted.

## 3. User Interface Design
CLI: `run` (`make run` demo), `gen`, `price`, `quote` (one bond → JSON). Fixed-format CSV (prices 1e-10 per 100, yields 12 dp) plus `summary.json` with SHA-256 per file.

## 4. System Architecture & Technical Approach
`models → daycount/calendar/schedule → compile → bucket+pack → vectorised kernel → assemble → io`.
- **Math:** `dirty = Σ CF_k(1+y/f)^(-t_k)`, with `t_k` in coupon periods (regular period = 1, stubs via ICMA notional periods or `f·DCF`). Accrued = `face·r/f·elapsed`. MacD = `Σ(t/f)PV/P`, ModD = MacD/(1+y/f), convexity = `Σt(t+1)PV/(f²(1+y/f)²P)`, DV01 = ModD·P·1bp.
- **YTM solver:** vectorised safeguarded Newton. Each row keeps a bracket in [−50%, 500%], falls back to bisection, stops at |Δy| ≤ 1e-12 with a 100-iteration cap. It averages 5 iterations (max 9).
- **Data structures:** `ScheduleShape` describes a schedule in O(1) (`g(k)=maturity−k·tenor`), so a 100-year monthly bond compiles as fast as a 1-year bond. Bonds are sorted by cash-flow count into cache-sized zero-padded `float64` blocks.
- **Why Decimal + NumPy:** `Decimal` makes `dirty = clean + accrued` exact; NumPy prices thousands of bonds per call (~60× a per-bond loop).

## 5. Invariants, Concurrency & Edge Conditions
114 tests; Hypothesis draws random valid bonds (1–100y, 7 day counts, 4 frequencies, stubs, EOM, negative yields) and checks: price→yield→price < 1e-9/100, dirty = clean + accrued exactly, price strictly decreasing, convexity > 0, accrued = 0 on coupon dates and ≤ one coupon, par at y = coupon, the zero-coupon closed form, flows sum to face + coupons, analytic ≈ bump duration, and the O(1) schedule equals a naive reference. References: Excel `PRICE`/`YIELD` examples, hand day counts (leap years, Feb-29, 31st).
**Determinism:** row sums use sequential `cumsum` (not width-dependent pairwise `sum`), solver state is per row, and padding is exact zeros. Shuffled input, block sizes 1–100k, 1 vs 3 processes, and local vs Docker give byte-identical output.
**Edges:** settlement on a coupon date or one day before maturity, 100y, zero coupon, short/long stubs, zero-length 30/360 stubs, and invalid input (clear `ValueError`).

## 6. Empirical Benchmarks
Intel Xeon @ 2.10 GHz, 4 logical cores, 15.7 GiB RAM, Linux, Python 3.11.18, NumPy 2.3.5. Workload: 70% in-sample, 20% out-of-sample, 10% stress.

| N | E2E 1 core | E2E 4 cores (yield / price quotes) | Kernel vectorised | YTM iters mean/p99/max |
|---|---|---|---|---|
| 10k | 9.9k bonds/s | 13.9k / 11.5k | 73k | 5.0/8/8 |
| 100k | 9.6k | 23.0k / 22.5k | 108k | 5.0/8/9 |
| 1M | – | 25.2k / 25.6k | 104k | 5.0/8/9 |

Naive per-bond kernel loop: 1.8k bonds/s (p50 473 µs, p99 1.9 ms). Single bond end to end: p50 0.70 ms, p99 2.2 ms. `make run` prices 27k bonds in ~10 s.

## 7. Trade-Off Analysis & Scalability Limits
The bottleneck is per-bond compile in pure Python (`Fraction` arithmetic, ~100 µs), not the kernel. At 10× (10M bonds) Python objects (~1 KB/bond) and pickling to workers dominate. Remedies: cache `CompiledBond` per (bond, settle date), since books re-price the same bonds every tick; compile in Numba/Cython with integer day arithmetic; columnar Arrow input; shared memory; horizontal sharding (rows are independent). Out of scope: floaters, amortisers, embedded options.

## 8. AI Assistance Audit Log
Tool: Claude Code (Claude Opus 5.5); four bugs in `AI_LOG.md`. Example: the AI built ICMA notional periods by rolling back from each period end instead of from maturity. With maturity on 31-May and EOM off, the notional date became 30-May, so on the 31-May coupon date accrued interest was 1/184 of a coupon instead of 0. Hypothesis (`test_accrued_zero_on_coupon_dates`) found it. Fix: anchor notional periods to maturity; regular periods use themselves as reference. Another: a strict bracket test rejected sub-ulp Newton steps, so the solver crawled by bisection (49 iterations); spotted in the iteration histogram, fixed (max 9).
