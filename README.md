# Yubi Engineering Campus Challenge — Problem 1: High-Precision Bond Pricing Engine

A deterministic, dual-path (arbitrary-precision `Decimal` + vectorized NumPy SoA) fixed-income pricing, term-sheet analytics, calibrated binomial lattice OAS, and price elasticity of demand engine.

## Repository Layout

```text
yubi-challenge-bond-pricing/
├── README.md                  # Architecture, execution flow, and one-command run instructions
├── SUBMISSION.md              # Concise technical engineering report (<= 800 words)
├── Dockerfile                 # Reproducible container build (Python 3.13-slim + pinned lockfile)
├── Makefile                   # Convenience targets (run, test, bench, docker-build, docker-run)
├── pyproject.toml             # Package metadata and pinned project dependencies
├── requirements.lock          # Exact pinned transitive runtime & verification dependency versions
├── run.py                     # One-command cross-platform end-to-end execution entrypoint
├── data/
│   └── sample_evaluation.json # Sovereign & corporate term sheets, par curve, and demand books
├── src/bond_engine/
│   ├── calendar.py            # Holiday calendars (IN_MUMBAI, US_FED, TARGET) & ISDA rolling rules
│   ├── daycount.py            # 8 exact Decimal day-count conventions (ICMA, ISDA, 30/360, BUS/252)
│   ├── schedule.py            # Stubs, EOM preservation, step-ups, amortizing, FRN, ex-coupon logic
│   ├── curves.py              # Par bootstrapping, Log-Linear DF, Monotone Convex, Cubic, NSS, KRD bumps
│   ├── exact_pricer.py        # 34-digit Decimal reference pricer, safeguarded YTM, and YTW engine
│   ├── batch_pricer.py        # Contiguous SoA NumPy batch pricer, scenario grid, Z-spread, and KRD
│   ├── lattice.py             # Arrow-Debreu calibrated BDT short-rate lattice for callable/putable OAS
│   ├── elasticity.py          # Order-book clearing (uniform/discriminatory) & price/yield elasticity
│   ├── benchmarks.py          # Reproducible throughput, latency percentile, and parity benchmarks
│   ├── report.py              # Self-contained interactive HTML tearsheet generator
│   └── cli.py                 # CLI runner orchestrating valuation, elasticity, and reporting
└── tests/
    ├── test_daycount.py       # Day-count exactness, leap-year splits, and partition-of-unity tests
    ├── test_schedule.py       # Stubs, EOM, modified following, amortizing, step-ups, ex-coupon tests
    ├── test_curves.py         # Par bootstrapping repricing, DF monotonicity, NSS fit, KRD sum tests
    ├── test_pricing_invariants.py # Parity, YTM round-trip, monotonicity, convexity, option bounds
    ├── test_elasticity.py     # Clearing bounds, reserve rules, elasticity signs, revenue max tests
    └── test_adversarial.py    # 100-bond randomized adversarial fuzzing across extreme regimes
```

## Architectural Execution Flow

1. **Input Ingestion & Validation (`models.py`)**: Validates term sheets (fixed, zero-coupon, FRN, step-up, amortizing, callable/putable), market curves, and primary issuance demand books via strict Pydantic v2 schemas.
2. **Schedule & Accrual Compilation (`calendar.py`, `daycount.py`, `schedule.py`)**: Resolves unadjusted/adjusted dates, stubs (`SHORT_FRONT`, `LONG_FRONT`, `SHORT_BACK`, `LONG_BACK`), EOM rules, ex-coupon negative accrued windows, and exact `Decimal` year fractions.
3. **Curve Calibration (`curves.py`)**: Bootstraps mixed `DEPOSIT`/`PAR`/`ZERO` market quotes via root-found log-linear discount factors and constructs `MONOTONE_CONVEX` (PCHIP), `CUBIC_SPLINE`, or `NELSON_SIEGEL_SVENSSON` curves.
4. **Dual-Path Valuation (`exact_pricer.py`, `batch_pricer.py`, `lattice.py`)**:
   - `ExactDecimalEngine` evaluates 34-digit `Decimal` prices, YTM, YTW, Macaulay/Modified duration, convexity, and DV01.
   - `BatchBondMatrix` packs heterogeneous schedules into contiguous `(N, M)` float64 arrays for SIMD-vectorized pricing, scenario stress grids, Z-spread, and Key-Rate Durations.
   - `ShortRateLattice` calibrates a lognormal BDT binomial tree via Arrow-Debreu forward induction to price callable/putable bonds and solve OAS.
5. **Demand Elasticity & Auction Clearing (`elasticity.py`)**: Converts yield/price bids, executes deterministic uniform or discriminatory clearing, fits smooth exponential demand $Q(P)$, and computes point/arc/yield elasticity and revenue-maximizing clearing targets.
6. **Reporting & Verification (`report.py`, `benchmarks.py`, `tests/`)**: Emits CLI summary tables, `artifacts/tearsheet.html`, latency/throughput percentiles, and runs the full `pytest` invariant suite.

## One-Command Execution Routine

Run the complete end-to-end pipeline (valuation, demand elasticity, interactive HTML tearsheet, 500-bond benchmarks, and all automated unit/invariant/adversarial tests) in ~15 seconds:

```bash
python run.py
```

Or via `make` / `docker`:

```bash
make run
# or
docker build -t yubi-bond-engine:latest . && docker run --rm yubi-bond-engine:latest
```

### Targeted Commands

```bash
python -m pytest tests/            # Run unit, invariant, and adversarial fuzz tests only
python run.py --bench-only         # Run 500-bond throughput & parity benchmarks only
```
