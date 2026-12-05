# SUBMISSION

**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine  
**Candidate Name:** Suryansh Mittal  
**Institution & Roll Identifier:** VIT-AP University | 23BCE8732  
**GitHub Repository Link:** https://github.com/Suryansh-Mittal/yubi-challenge-Suryansh  
**Target Commit Hash:** `84ad9c2395af76351424a11db298a3ad6bb0e4c4` (the one later commit edits only this line)

## 1. Problem Definition
A deterministic, high-throughput pricer for fixed-rate bonds: term sheets + quotes in; accrued interest, clean/dirty price, YTM and risk out, under real day-count, calendar, stub and EOM conventions. I read "price elasticity of demand" as **price sensitivity to yield**: Macaulay/modified duration, convexity, DV01, cross-checked by bump-and-reprice. A zero curve adds curve price, Z-spread and curve DV01.

## 2. Solution Approach with Use Case
An analyst with 100k INR bonds and screen prices or yields:
1. Export term sheets and quotes to CSV.
2. `bond-engine price --terms t.csv --quotes q.csv [--curve c.csv]` settles each trade (T+lag business days), solves YTM or price, returns risk and Z-spread.
3. Bad rows become `ERROR` rows (file:line, reason); the rest price.

Trade-off: exact money (`Fraction`, one `Decimal` rounding); vectorised float64 discounting.

## 3. User Interface Design
CLI: `run`, `gen`, `price` (CSV/JSONL, streamed in chunks), `quote` (one bond → JSON). Exit codes 0 / 1 (some ERROR rows) / 2 (bad input). `summary.json` holds SHA-256 per output.

## 4. System Architecture & Technical Approach
`models → schedule → compile → bucket+pack → kernel → assemble → io`.
- **Math:** `dirty = Σ CF_k(1+y/f)^(-t_k)`, `t_k` in coupon periods (stubs via ICMA notional periods or `f·DCF`). ModD = MacD/(1+y/f), convexity = `Σt(t+1)PV/(f²(1+y/f)²P)`, DV01 = ModD·P·1bp.
- **YTM:** vectorised safeguarded Newton, per-row bracket [−50%, 500%], bisection fallback, |Δy| ≤ 1e-12, 100-iteration cap.
- **Curve:** `P(s) = Σ CF_k e^{−(z(τ_k)+s)τ_k}`, linear zero interpolation, τ = ACT/365F to the adjusted pay date; Z-spread by the same Newton; curve DV01 = Σ τ·PV·1bp.
- **Data structures:** O(1) `ScheduleShape` (`g(k)=maturity−k·tenor`): a 100y monthly bond compiles like a 1y bond. Bonds are bucketed by cash-flow count into cache-sized zero-padded `float64` blocks.

## 5. Invariants, Concurrency & Edge Conditions
150 tests. Hypothesis checks, over random valid bonds (1–100y, 7 day counts, 4 frequencies, stubs, EOM, negative yields): price→yield→price < 1e-9/100, dirty = clean + accrued exactly, price strictly decreasing, accrued = 0 on coupon dates and ≤ one coupon, par at y = coupon, zero-coupon closed form, O(1) schedule = naive reference, Z-spread round trip, curve DV01 ≈ bumped curve. **QuantLib 1.44 cross-check:** accrued (all 7 day counts), clean/dirty price, YTM, durations, convexity, curve price, Z-spread, curve DV01 agree within 1e-9/100. Plus Excel and hand references.
**Determinism:** sequential `cumsum` row sums, per-row solver state, exact-zero padding: output is byte-identical under shuffling, any block/chunk size or worker count, local or Docker.
**Adversarial/edges:** binary/malformed CSV, duplicate ids, unreachable prices, year-9999 maturities, settlement on coupon dates or the day before maturity.

## 6. Empirical Benchmarks & Performance Metrics
Intel Xeon @ 2.10 GHz, 4 cores, 15.7 GiB, Python 3.11.18, NumPy 2.3.5; mix 70/20/10 in-sample/out-of-sample/stress. Bonds/s, median of 5 runs (1M: 3); IQRs: `out/bench_results.json`.

| N | E2E 1 core | E2E 4 cores (yield / price quotes) | Kernel | YTM iters mean/p99/max |
|---|---|---|---|---|
| 10k | 11.4k | 27.5k / 27.3k | 72k | 5.0/8/8 |
| 100k | 11.0k | 30.2k / 28.9k | 109k | 5.0/8/9 |
| 1M | – | 35.6k / 31.9k | 103k | 5.0/8/9 |

Naive per-bond loop 2.0k/s. `make run` (27k bonds) ~10 s.

## 7. Trade-Off Analysis & Scalability Limits
Bottleneck: per-bond compile in Python (`Fraction` arithmetic), not the kernel (~105k/s vs 11k/s end to end). At 10M bonds, objects and pickling dominate. Remedies: cache `CompiledBond` per (bond, settle); Numba compile with integer days; Arrow I/O; sharding (independent rows).

## 8. AI Assistance Audit Log
**Tools:** Claude Code (Claude Opus 5.5) wrote the code. **My role:** I wrote the AI's spec (architecture, the yield-sensitivity reading, every invariant, determinism and benchmark mandates), set the test-first order with Hypothesis and an AI-bug log, and directed the audit and hardening passes. I caught the AI's bugs through those invariants, not by reading code:

| Category | Bug the AI introduced | How I caught it | Fix |
|---|---|---|---|
| Domain convention | ICMA notional periods rolled back from each period end, not maturity: 31-May coupon date showed 1/184 coupon accrued | My invariant "accrued = 0 on coupon dates" → Hypothesis counterexample | Anchor notional grid to maturity |
| Edge case | 30-Jan→31-Jan stub is 0 days under 30/360 → `Fraction(0,0)` crash | My invariant "dirty = clean + accrued exactly" → Hypothesis crash | Fold zero-length stub into next period |
| Numerical / performance | Strict bracket rejected sub-ulp Newton steps; solver crawled by bisection (49 iterations) | My iteration-count reporting mandate exposed outliers | Accept sub-tolerance steps; max 9 |
| Determinism | Newton start used `ndarray.sum`, whose rounding varies with batch padding | My byte-identical mandate forced the review; my shuffle invariant now guards it | Sequential sums |

