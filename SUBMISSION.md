# SUBMISSION

**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine  
**Candidate Name:** Suryansh Mittal  
**Institution & Roll Identifier:** VIT-AP University | 23BCE8732  
**GitHub Repository Link:** https://github.com/Suryansh-Mittal/yubi-challenge-Suryansh  
**Target Commit Hash:** `86c0bb4d947f9572750def0706eebf84a50d553f` (code; later commits edit only this file)

## 1. Problem Definition
A deterministic, high-throughput pricer for fixed-rate bonds: term sheets + quotes in; accrued interest, clean/dirty price, YTM and risk out, under real day-count, calendar, stub and end-of-month conventions. I read "price elasticity of demand" as **price sensitivity to yield**: Macaulay/modified duration, convexity, DV01, cross-checked by bump-and-reprice effective duration/convexity.

## 2. Solution Approach with Use Case
An analyst with 100k INR bonds and a screen of prices or yields:
1. Export term sheets and quotes to CSV (presets `IN_GSEC`, `IN_CORP`).
2. `bond-engine price --terms t.csv --quotes q.csv` settles each trade (T+lag business days), solves YTM or price, returns risk.
3. Malformed rows become `ERROR` rows with file:line and reason; the batch continues.

Trade-offs: money is exact (`Fraction`, one `Decimal` rounding); discounting is float64 because exponentials vectorise. Accrual uses unadjusted dates; payments are business-day adjusted.

## 3. User Interface Design
CLI: `run`, `gen`, `price` (CSV or JSONL, streamed in chunks), `quote` (one bond → JSON). Exit codes 0 / 1 (some ERROR rows) / 2 (unusable input). `summary.json` holds SHA-256 per output.

## 4. System Architecture & Technical Approach
`models → schedule → compile → bucket+pack → vectorised kernel → assemble → io`.
- **Math:** `dirty = Σ CF_k(1+y/f)^(-t_k)`, `t_k` in coupon periods (stubs via ICMA notional periods or `f·DCF`). Accrued = `face·r/f·elapsed`. ModD = MacD/(1+y/f), convexity = `Σt(t+1)PV/(f²(1+y/f)²P)`, DV01 = ModD·P·1bp.
- **YTM:** vectorised safeguarded Newton, per-row bracket [−50%, 500%], bisection fallback, |Δy| ≤ 1e-12, 100-iteration cap.
- **Data structures:** O(1) `ScheduleShape` (`g(k)=maturity−k·tenor`): a 100y monthly bond compiles like a 1y bond. Bonds are bucketed by cash-flow count into cache-sized zero-padded `float64` blocks.

## 5. Invariants, Concurrency & Edge Conditions
122 tests. Hypothesis draws random valid bonds (1–100y, 7 day counts, 4 frequencies, stubs, EOM, negative yields) and checks: price→yield→price < 1e-9/100, dirty = clean + accrued exactly, price strictly decreasing, convexity > 0, accrued = 0 on coupon dates and ≤ one coupon, par at y = coupon, zero-coupon closed form, flows = face + coupons, analytic ≈ bump duration, O(1) schedule = naive reference. Plus Excel `PRICE`/`YIELD` references and hand day counts (leap years, Feb-29, 31st).
**Determinism:** sequential `cumsum` row sums, per-row solver state, exact-zero padding: shuffled input, any block size, chunk size or worker count, and local vs Docker give byte-identical output.
**Adversarial/edges:** malformed or binary CSV, duplicate/unknown ids, unreachable prices, year-9999 maturities, settlement on a coupon date or a day before maturity.

## 6. Empirical Benchmarks & Performance Metrics
Intel Xeon @ 2.10 GHz, 4 cores, 15.7 GiB, Python 3.11.18, NumPy 2.3.5; mix 70% in-sample, 20% out-of-sample, 10% stress.

| N | E2E 1 core | E2E 4 cores (yield / price quotes) | Kernel | YTM iters mean/p99/max |
|---|---|---|---|---|
| 10k | 12.8k/s | 31.6k / 23.2k | 87k | 5.0/8/8 |
| 100k | 13.0k | 39.6k / 37.3k | 115k | 5.0/8/9 |
| 1M | – | 38.0k / 36.8k | 110k | 5.0/8/9 |

Naive per-bond loop 2.2k/s (p50 413 µs, p99 1.3 ms). `make run` (27k bonds) ~9 s.

## 7. Trade-Off Analysis & Scalability Limits
Bottleneck: per-bond compile in Python (`Fraction` arithmetic), not the kernel (110k/s vs 13k/s end to end). At 10× (10M bonds) Python objects and pickling results dominate. Remedies: cache `CompiledBond` per (bond, settle); Numba/Cython compile with integer day arithmetic; columnar Arrow I/O; horizontal sharding (rows independent).

## 8. AI Assistance Audit Log
**Tools:** Claude Code (Claude Opus 5.5) wrote the code. **My role:** I wrote the spec (`CLAUDE.md`: architecture, the yield-sensitivity reading, every invariant, determinism and benchmark mandates), set the test-first order with Hypothesis and a running `AI_LOG.md` and directed the template audit and grader-hardening passes. I caught the AI's bugs through those invariants, not by reading code:

| Category | Bug the AI introduced | How I caught it | Fix |
|---|---|---|---|
| Domain convention | ICMA notional periods rolled back from each period end, not maturity: 31-May coupon date showed 1/184 coupon accrued | My invariant "accrued = 0 on coupon dates" → Hypothesis counterexample | Anchor notional grid to maturity |
| Edge case | 30-Jan→31-Jan stub is 0 days under 30/360 → `Fraction(0,0)` crash | My invariant "dirty = clean + accrued exactly" → Hypothesis crash | Fold zero-length stub into next period |
| Numerical / performance | Strict bracket rejected sub-ulp Newton steps; solver crawled by bisection (49 iterations) | My mandate to report YTM iteration counts exposed the outliers | Accept sub-tolerance steps; max 9 |
| Determinism | Newton start used `ndarray.sum`, whose rounding varies with batch padding | My byte-identical mandate forced the review; my shuffle invariant now guards it | Sequential sums |

Details: `AI_LOG.md`.
