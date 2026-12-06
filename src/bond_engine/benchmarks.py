"""Reproducible performance benchmarks comparing Exact Decimal vs Vectorized NumPy batch engines."""

from __future__ import annotations

import platform
import time
from datetime import date
from decimal import Decimal

import numpy as np

from .batch_pricer import BatchBondMatrix
from .curves import YieldCurve
from .exact_pricer import price_from_ytm_exact, solve_ytm_exact
from .models import (
    BondTermSheet,
    BondType,
    BusinessDayConvention,
    DayCountConvention,
    InterpolationMethod,
    MarketCurveSpec,
    YieldCurvePoint,
)


def _generate_synthetic_portfolio(n_bonds: int, seed: int = 42) -> list[BondTermSheet]:
    rng = np.random.default_rng(seed)
    day_counts = [
        DayCountConvention.ACT_ACT_ICMA,
        DayCountConvention.ACT_365F,
        DayCountConvention.ACT_360,
        DayCountConvention.THIRTY_360_US,
        DayCountConvention.THIRTY_E_360,
    ]
    freqs = [1, 2, 4]
    portfolio: list[BondTermSheet] = []
    for i in range(n_bonds):
        years = int(rng.integers(4, 18))
        issue_year = 2023 + int(rng.integers(0, 3))
        issue_month = int(rng.integers(1, 13))
        issue_day = int(rng.integers(1, 28))
        issue_dt = date(issue_year, issue_month, issue_day)
        mat_dt = date(issue_year + years, issue_month, issue_day)
        cpn = Decimal(str(round(float(rng.uniform(0.045, 0.105)), 4)))
        portfolio.append(
            BondTermSheet(
                isin=f"INE{100000 + i}A01",
                issuer=f"Synthetic Issuer {i % 20}",
                bond_type=BondType.FIXED,
                face_value=Decimal("100"),
                issue_date=issue_dt,
                maturity_date=mat_dt,
                coupon_rate=cpn,
                frequency=int(freqs[i % len(freqs)]),
                day_count=day_counts[i % len(day_counts)],
                business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
                calendar_name="IN_MUMBAI",
            )
        )
    return portfolio


def run_benchmarks(n_bonds: int = 500, n_scenarios: int = 200, n_repeats: int = 30) -> dict[str, object]:
    """Measure latency percentiles (p50/p95/p99), throughput, and Decimal parity."""
    settlement = date(2026, 6, 15)
    portfolio = _generate_synthetic_portfolio(n_bonds=n_bonds, seed=42)
    ytms = np.linspace(0.05, 0.095, n_bonds, dtype=np.float64)

    # 1. Scalar Exact Decimal baseline on first 100 bonds
    n_scalar = min(100, n_bonds)
    t0 = time.perf_counter()
    exact_dirty = []
    for i in range(n_scalar):
        res = price_from_ytm_exact(portfolio[i], settlement, Decimal(str(ytms[i])))
        exact_dirty.append(float(res["dirty_price"]))
    t_scalar = time.perf_counter() - t0
    scalar_per_bond_ms = (t_scalar / n_scalar) * 1000.0
    scalar_throughput = n_scalar / max(t_scalar, 1e-9)

    # 2. Vectorized Matrix Compilation + Batch Evaluation
    t_build0 = time.perf_counter()
    matrix = BatchBondMatrix.from_term_sheets(portfolio, settlement)
    t_build_ms = (time.perf_counter() - t_build0) * 1000.0

    # Warm-up
    _ = matrix.price_yield_batch(ytms)

    latencies_ms: list[float] = []
    for _ in range(n_repeats):
        ts = time.perf_counter()
        batch_out = matrix.price_yield_batch(ytms)
        latencies_ms.append((time.perf_counter() - ts) * 1000.0)

    # Parity check against Exact Decimal Engine
    max_abs_err = float(np.max(np.abs(batch_out["dirty_price"][:n_scalar] - np.array(exact_dirty))))

    # 3. Scenario matrix throughput: N bonds x K scenarios = N*K valuations
    grid = np.linspace(0.04, 0.11, n_scenarios, dtype=np.float64)
    scen_latencies_ms: list[float] = []
    for _ in range(10):
        ts = time.perf_counter()
        _ = matrix.price_yield_scenarios(grid)
        scen_latencies_ms.append((time.perf_counter() - ts) * 1000.0)
    scen_median_s = float(np.median(scen_latencies_ms)) / 1000.0
    scenario_throughput = (n_bonds * n_scenarios) / max(scen_median_s, 1e-9)

    # 4. Vectorized YTM inversion throughput
    t_ytm0 = time.perf_counter()
    solved_ytms = matrix.solve_ytm_batch(batch_out["dirty_price"])
    t_ytm_ms = (time.perf_counter() - t_ytm0) * 1000.0
    ytm_roundtrip_err = float(np.max(np.abs(solved_ytms - ytms)))

    # 5. Curve KRD throughput
    curve_spec = MarketCurveSpec(
        curve_id="IN_GOV_BMK",
        as_of_date=settlement,
        interpolation=InterpolationMethod.MONOTONE_CONVEX,
        points=[
            YieldCurvePoint(tenor_years=0.5, rate=0.064, instrument_type="ZERO"),
            YieldCurvePoint(tenor_years=1.0, rate=0.066, instrument_type="ZERO"),
            YieldCurvePoint(tenor_years=2.0, rate=0.068, instrument_type="ZERO"),
            YieldCurvePoint(tenor_years=5.0, rate=0.0705, instrument_type="ZERO"),
            YieldCurvePoint(tenor_years=10.0, rate=0.0725, instrument_type="ZERO"),
            YieldCurvePoint(tenor_years=20.0, rate=0.074, instrument_type="ZERO"),
            YieldCurvePoint(tenor_years=30.0, rate=0.0745, instrument_type="ZERO"),
        ],
    )
    curve = YieldCurve.from_spec(curve_spec)
    t_krd0 = time.perf_counter()
    _, _ = matrix.key_rate_durations(curve)
    t_krd_ms = (time.perf_counter() - t_krd0) * 1000.0

    # Reference Decimal YTM round-trip check on first bond
    dec_ytm_rt = solve_ytm_exact(portfolio[0], settlement, Decimal(str(exact_dirty[0])))
    dec_ytm_err = abs(float(dec_ytm_rt) - float(ytms[0]))

    return {
        "environment": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "platform": platform.platform(),
            "cpu_count": platform.os.cpu_count() if hasattr(platform, "os") else None,
            "n_bonds": n_bonds,
            "n_scenarios": n_scenarios,
        },
        "scalar_exact_per_bond_ms": scalar_per_bond_ms,
        "scalar_throughput_bonds_per_sec": scalar_throughput,
        "matrix_compile_ms": t_build_ms,
        "batch_latency_p50_ms": float(np.percentile(latencies_ms, 50)),
        "batch_latency_p95_ms": float(np.percentile(latencies_ms, 95)),
        "batch_latency_p99_ms": float(np.percentile(latencies_ms, 99)),
        "batch_throughput_bonds_per_sec": n_bonds / (float(np.percentile(latencies_ms, 50)) / 1000.0),
        "scenario_matrix_p50_ms": float(np.median(scen_latencies_ms)),
        "scenario_throughput_evals_per_sec": scenario_throughput,
        "batch_ytm_solve_ms": t_ytm_ms,
        "krd_500_bonds_ms": t_krd_ms,
        "decimal_vs_batch_max_price_diff": max_abs_err,
        "batch_ytm_roundtrip_max_err": ytm_roundtrip_err,
        "decimal_ytm_roundtrip_err": dec_ytm_err,
    }
