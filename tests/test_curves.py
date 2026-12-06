"""Tests for yield curve bootstrapping, interpolation monotonicity, NSS fitting, and KRD sum."""

from datetime import date
from decimal import Decimal

import numpy as np
import pytest

from bond_engine.batch_pricer import BatchBondMatrix
from bond_engine.curves import YieldCurve, fit_nss_parameters, nss_zero_rate
from bond_engine.models import (
    BondTermSheet,
    DayCountConvention,
    InterpolationMethod,
    MarketCurveSpec,
    YieldCurvePoint,
)


def _sample_par_spec(method: InterpolationMethod = InterpolationMethod.MONOTONE_CONVEX) -> MarketCurveSpec:
    return MarketCurveSpec(
        curve_id="TEST_PAR",
        as_of_date=date(2026, 6, 15),
        interpolation=method,
        points=[
            YieldCurvePoint(tenor_years=0.5, rate=0.062, instrument_type="DEPOSIT"),
            YieldCurvePoint(tenor_years=1.0, rate=0.065, instrument_type="PAR"),
            YieldCurvePoint(tenor_years=2.0, rate=0.068, instrument_type="PAR"),
            YieldCurvePoint(tenor_years=5.0, rate=0.072, instrument_type="PAR"),
            YieldCurvePoint(tenor_years=10.0, rate=0.075, instrument_type="PAR"),
        ],
    )


def test_par_curve_bootstrapping_reprices_to_par() -> None:
    curve = YieldCurve.from_spec(_sample_par_spec(InterpolationMethod.LOG_LINEAR_DF))
    par_points = [p for p in _sample_par_spec().points if p.instrument_type == "PAR"]
    for pt in par_points:
        times = np.arange(0.5, pt.tenor_years + 1e-9, 0.5)
        dfs = curve.discount_factor(times)
        pv = np.sum((pt.rate / 2.0) * dfs) + dfs[-1]
        assert abs(pv - 1.0) < 1e-10


@pytest.mark.parametrize(
    "method",
    [
        InterpolationMethod.LOG_LINEAR_DF,
        InterpolationMethod.MONOTONE_CONVEX,
        InterpolationMethod.CUBIC_SPLINE,
    ],
)
def test_discount_factor_positivity_and_monotonicity(method: InterpolationMethod) -> None:
    curve = YieldCurve.from_spec(_sample_par_spec(method))
    t_grid = np.linspace(0.0, 20.0, 200)
    dfs = curve.discount_factor(t_grid)
    assert np.isclose(dfs[0], 1.0)
    assert np.all(dfs > 0.0)
    assert np.all(np.diff(dfs) < 0.0)


def test_nss_parameter_recovery() -> None:
    tenors = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0])
    true_rates = nss_zero_rate(tenors, 0.078, -0.018, 0.012, -0.008, 1.6, 5.5)
    fitted = fit_nss_parameters(tenors, true_rates)
    recon = nss_zero_rate(tenors, **fitted)
    assert np.max(np.abs(recon - true_rates)) < 1e-5


def test_krd_sum_matches_parallel_effective_duration() -> None:
    curve = YieldCurve.from_spec(_sample_par_spec(InterpolationMethod.MONOTONE_CONVEX))
    settlement = date(2026, 6, 15)
    ts = BondTermSheet(
        isin="KRD_SUM_TEST",
        issue_date=date(2025, 6, 15),
        maturity_date=date(2035, 6, 15),
        coupon_rate=Decimal("0.075"),
        frequency=2,
        day_count=DayCountConvention.ACT_365F,
    )
    matrix = BatchBondMatrix.from_term_sheets([ts], settlement, curve=curve)
    _, krds = matrix.key_rate_durations(curve, bump_bps=1.0)
    krd_sum = float(np.sum(krds[0]))

    p0 = float(matrix.price_curve_batch(curve)[0])
    p_up = float(matrix.price_curve_batch(curve.parallel_shifted(+1.0))[0])
    p_dn = float(matrix.price_curve_batch(curve.parallel_shifted(-1.0))[0])
    eff_dur = (p_dn - p_up) / (p0 * 2.0 * 1e-4)

    assert abs(krd_sum - eff_dur) < 0.02
