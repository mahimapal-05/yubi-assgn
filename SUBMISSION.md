**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine
**Candidate Name:** Mahima Pal
**Institution & Roll Identifier:** VIT Bhopal University | 23BCE10867
**GitHub Repository Link:** https://github.com/mahimapal-05/Yubi-assgn
**Target Commit Hash:** a72b99634909e816145ab6991ab0bbf79da318cd

## 1. Problem Definition
Institutional fixed-income platforms require deterministic valuation alongside sub-millisecond portfolio risk throughput. Floating-point drift or naive calendar logic corrupts accrued interest, stubs, and yield inversions. The engine must process yield curves, complex term sheets (fixed, zero-coupon, FRN, step-up, amortizing, callable/putable), eight day-count conventions, business-day schedules, and primary demand books to output exact valuations, risk sensitivities, and price elasticity of demand.

## 2. Solution Approach with Usecase
**User Workflow:**
1. Supply market quotes (`DEPOSIT`/`PAR`/`ZERO`), term sheets, and demand bids via JSON (`data/sample_evaluation.json`) or Python API.
2. Execute `python run.py` (or `make run` / `docker run`) to bootstrap curves, build cash-flow schedules, compute valuations/YTM/YTW/OAS/KRDs, clear auctions with elasticity metrics, and emit an HTML tearsheet and benchmarks.
3. Verify invariants automatically via `pytest`.

**Decision Trade-Off:** Implemented a **dual-path architecture**—a 34-digit `Decimal` reference engine paired with a contiguous Structure-of-Arrays (SoA) NumPy batch engine—avoiding slow pure `Decimal` scenario grids and unverified `float64` drift.

## 3. User Interface Design
Features a Rich terminal dashboard rendering aligned valuation, elasticity, and benchmark tables, plus a standalone interactive HTML tearsheet (`artifacts/tearsheet.html`) containing KPI cards, Key-Rate Duration SVG bar charts, and throughput comparison charts.

## 4. System Architecture & Technical Approach
- **Calendars & Day-Counts (`calendar.py`, `daycount.py`, `schedule.py`):** Supports `IN_MUMBAI`, `US_FED`, `TARGET`, `WEEKEND_ONLY`; five ISDA rolling rules; four stub types; EOM preservation; ex-coupon negative accrued windows; and exact `Decimal` year fractions across `ACT/ACT_ICMA` (Rule 251), `ACT/ACT_ISDA`, `ACT/365F`, `ACT/360`, `30/360_US`, `30E/360`, `30E/360_ISDA`, and `BUS/252`.
- **Curves & Lattice (`curves.py`, `lattice.py`):** Bootstraps par pillars via `brentq` over log-linear discount factors; interpolates via Monotone Convex (PCHIP on $t \cdot r(t)$), Log-Linear DF, Cubic Spline, or fitted Nelson-Siegel-Svensson. Callable/putable OAS uses a Black-Derman-Toy lognormal binomial lattice calibrated via Arrow-Debreu forward induction.
- **Dual Pricers (`exact_pricer.py`, `batch_pricer.py`):** Exact engine computes 34-digit `Decimal` PV, analytical Macaulay/Modified Duration, Convexity, DV01, and safeguarded Newton-Bisection YTM/YTW. Batch engine packs $N$ heterogeneous schedules into contiguous `(N, M)` float64 arrays (`BatchBondMatrix`) for SIMD pricing, `(N, K)` scenario grids, vectorized YTM/Z-spread solvers, and triangular-tent KRDs.
- **Demand Elasticity (`elasticity.py`):** Converts yield/price bids, clears `UNIFORM_PRICE` or `DISCRIMINATORY` books deterministically, fits $Q(P)=A e^{-\beta(P-P_{\text{ref}})}$ via log-linear OLS, and computes point elasticity $E_d=-\beta P$, arc elasticity, chain-rule yield elasticity, Kyle's lambda impact, and bounded revenue-maximizing clearing price.

## 5. Invariants, Concurrency & Edge Conditions
- **System Invariants:** `Clean + Accrued == Dirty` ($<10^{-24}$); Decimal-vs-Batch parity ($<10^{-10}$); YTM round-trip ($<10^{-12}$); par-on-coupon identity; option bounds $P_{\text{call}} \le P_{\text{straight}} \le P_{\text{put}}$; day-count partition of unity; demand law ($E_d < 0$, $E_y > 0$); supply/reserve caps.
- **Concurrency & Determinism:** Pricers are stateless pure functions over immutable Pydantic models and read-only contiguous NumPy buffers, guaranteeing thread safety and bitwise reproducibility.
- **Edge Cases:** Leap Feb 29 EOM transitions, Modified Following month-boundary reversals, negative (`-1.2%`) and distressed (`+32%`) yields, ex-coupon negative accrued, short/long stubs, and zero-volatility lattice convergence.

## 6. Empirical Benchmarks & Performance Metrics
**Environment:** Windows 11, Python 3.13.5, NumPy 2.3.4, SciPy 1.17.1; 500 synthetic heterogeneous bonds (4–18Y maturities, 5 day-counts), 200 yield scenarios, 30 repeats:
- **Exact Scalar Decimal:** `1,252.6 bonds/s`
- **Vectorized Batch Matrix:** Compile `260.68 ms`; Pricing `p50 = 0.388 ms`, `p95 = 0.439 ms`, `p99 = 0.690 ms` (`1,289,324 bonds/s`, >1,000x speedup)
- **Scenario Grid (500×200):** `1,150,658 evals/s`
- **Batch YTM (500 bonds):** `2.044 ms`; **7-Tenor KRD Suite:** `12.21 ms`
- **Parity:** Decimal-vs-Batch max price diff `5.684e-13`; Decimal YTM round-trip error `6.939e-18`.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-Offs:** Padding `(N, M)` SoA arrays wastes memory across mixed maturities (2Y annual vs 30Y monthly) to gain branchless SIMD speed. Runtime Python schedule generation favors term-sheet flexibility over compile-time codegen.
- **10x Bottlenecks & Remediation:** At 5,000+ bonds × 2,000 scenarios, Python schedule compilation (`~2.6 s`) and `(N, K, M)` 3D memory bandwidth dominate. **Remediation:** Move schedule compilation to Cython/PyO3 Rust kernels, length-bucket bonds to cut padding, and tile `K` scenarios into L2-cache-sized chunks across worker processes.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Antigravity AI assistant (Gemini 4 Hydrogen) for scaffolding, module drafting, and test synthesis.
- **Diagnosed Flaw & Fix:** In initial `bootstrap_par_curve`, the AI used `np.interp` to discount intermediate coupons of sparse `PAR` pillars (5Y/10Y) before solving `DF(t_i)`. Because `np.interp` clamps flat past the previous pillar (`2Y`), intermediate coupons used `DF(2Y)` instead of interpolating toward `DF(5Y)`, causing `11.2 bps` repricing error (`0.99888` vs `1.0`). **Fix:** Replaced direct inversion with per-pillar `brentq` root-finding that log-linearly interpolates over `(t_{i-1}, t_i]` using candidate `DF(t_i)`, restoring `<1e-10` par parity.
