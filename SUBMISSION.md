**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine
**Candidate Name:** KODURU VENKATACHANDRIKA
**Institution & Roll Identifier:** VIT AP AMARAVATI | 23BCE20203
**GitHub Repository Link:** https://github.com/koduruvenkatachandrika2006-cell/yubi-challenge-1
**Target Commit Hash:** f1b7f9cef3f57c90f189e882ac07c82b61e53e64

## 1. Problem Definition
Institutional fixed-income platforms like Yubi require a deterministic pricing engine handling diverse term-sheet conventions, complex cash-flow schedules, zero-coupon curve analytics, and demand-elasticity clearing without floating-point drift. Standard `float64` arithmetic introduces penny-level rounding discrepancies across accrued interest and amortizing schedules, while naive Newton-Raphson YTM solvers diverge on ultra-long or distressed bonds.

## 2. Solution Approach with Use Case
**User Flow (Primary Issuance & Secondary Desk):**
1. **Ingest:** Validate `BondTermSheet` and `MarketSnapshot` inputs via strict Pydantic v2 models (`models.py`).
2. **Schedule:** Generate adjusted cash flows using holiday calendars, stub rules, step-up coupons, amortizing principal, and ex-dividend windows.
3. **Price & Risk:** Compute 34-digit `Decimal` clean/dirty prices, accrued interest, YTM, Z-spread, Macaulay/Modified duration, convexity, DV01, and Key-Rate DV01.
4. **Elasticity Clearing:** Sweep yields against demand curves to compute price/yield elasticities ($E_d, E_y$) and unique clearing price $P^*$ ($Q(P^*)=S$).
5. **Batch & Audit:** Run vectorized NumPy sweeps verified against `Decimal` truth and render `output/dashboard.html`.

**Decision Trade-Off & Rationale:**
We engineered a **dual-path architecture**: a 34-digit `Decimal` core for auditable settlement pricing paired with a vectorized `float64` NumPy kernel for high-throughput risk sweeps, avoiding both `float64` drift and pure-Python portfolio bottlenecks.

## 3. User Interface Design
- **Offline Interactive Dashboard (`output/dashboard.html`):** Auto-generated via `python run.py`, displaying KPI cards, SVG zero-coupon curves, price-yield convexity plots, demand curves, and invariant checks.
- **Live Pricing Workbench (`python run.py ui`):** Starlette/Uvicorn web UI (`GET /`) and JSON API (`POST /api/price`, `/api/schedule`, `/api/elasticity`) for interactive term-sheet evaluation.

## 4. System Architecture & Technical Approach
- **Exact Fixed-Point Math:** `DECIMAL_CTX` enforces 34-digit decimal128 precision (`ROUND_HALF_EVEN`). Day-count fractions (`ACT/365F`, `ACT/360`, `ACT/ACT ISDA`, `ACT/ACT ICMA` with notional stub sub-periods, `30/360 US`, `30E/360`) execute exactly in `daycount.py`.
- **Curve & Spread Pricing:** `ZeroCurve` (`curve.py`) applies 34-digit Decimal log-linear discount interpolation ($DF(t)=\exp(-r(t)t)$), guaranteeing positive discount factors and piecewise constant forwards. Z-spread solves $\sum CF_i \exp(-(r(t_i)+z)t_i) = P_{\text{dirty}}$.
- **Well-Conditioned Solver:** `solve_ytm` transforms $P(y)=P_{\text{target}}$ into log-price space $\ln P(y)=\ln P_{\text{target}}$ via bracketed safeguarded Newton-Raphson with bisection fallback.
- **Elasticity Model:** Supports isoelastic ($Q=A(P/P_0)^{\varepsilon}$) and logistic ($Q=Q_{\max}/(1+e^{k(P-P_0)})$) demand curves, linking duration to yield elasticity via $E_y = -E_d \cdot y \cdot D_{\text{mod}}$.
- **Data Structures:** Frozen immutable Pydantic schemas (`frozen=True`), unadjusted accrual dates paired with rolled payment dates, algorithmic US/TARGET movable holidays plus `extra_holidays` overrides, and padded `(N, M)` `float64` NumPy tensors.

## 5. Invariants, Concurrency & Edge Conditions
**Guaranteed System Invariants:**
- **Clean-Dirty Parity:** $|P_{\text{dirty}} - (P_{\text{clean}} + AI)| \le 10^{-10}$.
- **Round-Trip Exactness:** `Price -> solve_ytm -> Price` YTM error $\le 10^{-12}$.
- **Monotonicity & Convexity:** Strictly decreasing $\partial P/\partial y < 0$ and positive convexity for option-free bonds.
- **Principal Conservation:** $\sum \text{Principal}_i = \text{FaceValue}$ exact across amortizing schedules.
- **Deterministic Concurrency:** `ThreadPoolExecutor` batch results match sequential execution bit-for-bit.

**Edge Cases Tested (`tests/`):** 100-year bonds at `-2%` and `+95%` yields, leap-day maturities, short/long stubs, `MODIFIED_FOLLOWING` month-end rollbacks, ex-dividend negative accrued interest, and 100 randomized unseen bonds.

## 6. Empirical Benchmarks & Performance Metrics
Measured on Windows 11, Python 3.13.14, NumPy 2.5.2, 4 worker threads, evaluating 25,000 bonds from the 6-bond portfolio (`data/sample_bonds.json`, including curve Z-spread & Key-Rate DV01):
- **Decimal Latency:** `p50 = 14,815.20 µs`, `p95 = 37,773.50 µs`, `p99 = 44,964.25 µs`.
- **Vectorized Throughput:** `0.36955 s` for 25,000 bonds (**67,650 bonds/sec**, **1,222.8x speedup**).
- **Numerical Parity:** Max clean-price divergence `5.00e-11`; dirty `4.99e-11`.
- **Tests:** 24/24 automated unit, edge, and invariant tests passing (`24.15 s`).

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-Offs:** `Decimal` trades single-thread speed (~14.8 ms/bond including Z-spread & 10-node Key-Rate DV01) for audit-grade exactness; vectorization pads schedules to max maturity length $M$, trading $O(N \cdot M)$ memory for SIMD throughput. Fixed-income lunar holidays require `extra_holidays` input.
- **10x Scale Bottlenecks & Remediation:** At 250k+ bonds, Python schedule construction in `_build_vectorized_tensors` and GIL contention become bottlenecks. Remediation: cache static schedules by `(bond_id, settlement_date)`, offload tensor packing to Rust/Cython, and shard `Decimal` verification across `ProcessPoolExecutor`.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Utilized:** Gemini 4 Hydrogen (Antigravity) for architecture, implementation, and test scaffolding.
- **Flawed Logic Diagnosed & Fixed:**
  1. **Zero-Coupon Period Scaling:** Initial `pricer.py` treated a zero-coupon bond's `[issue, maturity]` span as one coupon period, dividing `rem_dcf / total_dcf` by `frequency=2`, collapsing a 1.9-year bond's duration to `0.1836` years (`98.61` vs `86.98`). **Fix:** Handled `Frequency.ZERO` explicitly via `year_fraction * freq`.
  2. **100Y Negative-Yield Conditioning:** Price-space Newton-Raphson stalled past 100 iterations on 100Y bonds at `-2%` yield due to $10^{200}$ cliffs. **Fix:** Reformulated `solve_ytm` in log-price space ($\ln P(y)$), converging in `<10` iterations.
