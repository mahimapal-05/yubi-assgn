"""Core financial math invariants: parity, round-trip YTM, convexity, and option arbitrage bounds."""

from datetime import date
from decimal import Decimal

import numpy as np

from bond_engine.batch_pricer import BatchBondMatrix
from bond_engine.curves import YieldCurve
from bond_engine.exact_pricer import price_from_curve_exact, price_from_ytm_exact, solve_ytm_exact
from bond_engine.lattice import ShortRateLattice
from bond_engine.models import (
    BondTermSheet,
    BondType,
    BusinessDayConvention,
    DayCountConvention,
    EmbeddedOption,
    InterpolationMethod,
    MarketCurveSpec,
    OptionType,
    YieldCurvePoint,
)


def _sample_curve(vol: float = 0.012) -> YieldCurve:
    return YieldCurve.from_spec(
        MarketCurveSpec(
            curve_id="INV_CURVE",
            as_of_date=date(2026, 6, 15),
            interpolation=InterpolationMethod.MONOTONE_CONVEX,
            short_rate_vol=vol,
            points=[
                YieldCurvePoint(tenor_years=0.5, rate=0.064, instrument_type="ZERO"),
                YieldCurvePoint(tenor_years=1.0, rate=0.066, instrument_type="ZERO"),
                YieldCurvePoint(tenor_years=3.0, rate=0.070, instrument_type="ZERO"),
                YieldCurvePoint(tenor_years=5.0, rate=0.072, instrument_type="ZERO"),
                YieldCurvePoint(tenor_years=10.0, rate=0.075, instrument_type="ZERO"),
            ],
        )
    )


def test_clean_plus_accrued_equals_dirty_and_par_bond_identity() -> None:
    # On coupon date with unadjusted payment dates, YTM == coupon_rate => clean == face_value and accrued == 0
    ts = BondTermSheet(
        isin="PAR_ON_COUPON",
        issue_date=date(2024, 6, 15),
        maturity_date=date(2034, 6, 15),
        coupon_rate=Decimal("0.075"),
        frequency=2,
        day_count=DayCountConvention.THIRTY_360_US,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
    )
    res = price_from_ytm_exact(ts, date(2026, 6, 15), Decimal("0.075"))
    assert abs(res["clean_price"] + res["accrued_interest"] - res["dirty_price"]) < Decimal("1e-25")
    assert res["accrued_interest"] == Decimal("0")
    assert abs(res["clean_price"] - Decimal("100")) < Decimal("1e-12")


def test_ytm_roundtrip_inversion_and_monotonicity_convexity() -> None:
    ts = BondTermSheet(
        isin="MONOTONE_CONVEX",
        issue_date=date(2025, 1, 31),
        maturity_date=date(2035, 1, 31),
        coupon_rate=Decimal("0.0725"),
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    settle = date(2026, 6, 15)
    grid = [Decimal("0.02"), Decimal("0.05"), Decimal("0.0725"), Decimal("0.10"), Decimal("0.15")]
    prices = []
    for y in grid:
        out = price_from_ytm_exact(ts, settle, y)
        prices.append(out["dirty_price"])
        y_back = solve_ytm_exact(ts, settle, out["dirty_price"])
        assert abs(y_back - y) < Decimal("1e-13")
        assert out["modified_duration"] > Decimal("0")
        assert out["convexity"] > Decimal("0")

    # Strictly decreasing price with increasing yield
    for i in range(len(prices) - 1):
        assert prices[i] > prices[i + 1]


def test_decimal_vs_vectorized_batch_parity() -> None:
    settle = date(2026, 6, 15)
    curve = _sample_curve()
    bonds = [
        BondTermSheet(
            isin="B1_FIXED",
            issue_date=date(2024, 3, 15),
            maturity_date=date(2032, 3, 15),
            coupon_rate=Decimal("0.075"),
            frequency=2,
            day_count=DayCountConvention.ACT_ACT_ICMA,
        ),
        BondTermSheet(
            isin="B2_ZCB",
            bond_type=BondType.ZERO_COUPON,
            issue_date=date(2025, 6, 15),
            maturity_date=date(2031, 6, 15),
            coupon_rate=Decimal("0"),
            frequency=0,
            day_count=DayCountConvention.ACT_365F,
        ),
        BondTermSheet(
            isin="B3_FRN",
            bond_type=BondType.FLOATING,
            issue_date=date(2025, 6, 15),
            maturity_date=date(2029, 6, 15),
            coupon_rate=Decimal("0.068"),
            frequency=4,
            day_count=DayCountConvention.ACT_360,
            spread_bps=Decimal("85"),
        ),
    ]
    ytms = np.array([0.0712, 0.0825, 0.0775])
    matrix = BatchBondMatrix.from_term_sheets(bonds, settle, curve=curve)
    batch_res = matrix.price_yield_batch(ytms)

    for idx, ts in enumerate(bonds):
        exact = price_from_ytm_exact(ts, settle, Decimal(str(ytms[idx])), curve=curve)
        assert abs(float(exact["clean_price"]) - batch_res["clean_price"][idx]) < 1e-10
        assert abs(float(exact["dirty_price"]) - batch_res["dirty_price"][idx]) < 1e-10
        assert abs(float(exact["modified_duration"]) - batch_res["modified_duration"][idx]) < 1e-10
        assert abs(float(exact["convexity"]) - batch_res["convexity"][idx]) < 1e-10

    # Also verify vectorized YTM and Z-spread solvers
    solved_ytms = matrix.solve_ytm_batch(batch_res["dirty_price"])
    assert np.max(np.abs(solved_ytms - ytms)) < 1e-11

    curve_prices = matrix.price_curve_batch(curve, z_spread_bps=45.0)
    solved_z = matrix.solve_z_spread_batch(curve, curve_prices)
    assert np.max(np.abs(solved_z - 45.0)) < 1e-7


def test_callable_and_putable_arbitrage_bounds_on_lattice() -> None:
    settle = date(2026, 6, 15)
    curve = _sample_curve(vol=0.015)
    straight = BondTermSheet(
        isin="STRAIGHT",
        issue_date=date(2025, 6, 15),
        maturity_date=date(2031, 6, 15),
        coupon_rate=Decimal("0.085"),
        frequency=2,
        day_count=DayCountConvention.ACT_365F,
    )
    callable_ts = straight.model_copy(
        update={
            "isin": "CALLABLE",
            "embedded_options": [
                EmbeddedOption(option_type=OptionType.CALL, exercise_date=date(2028, 6, 15), strike_price=Decimal("100.5"))
            ],
        }
    )
    putable_ts = straight.model_copy(
        update={
            "isin": "PUTABLE",
            "embedded_options": [
                EmbeddedOption(option_type=OptionType.PUT, exercise_date=date(2028, 6, 15), strike_price=Decimal("102.0"))
            ],
        }
    )

    lattice = ShortRateLattice(curve=curve, maturity_years=5.0, steps_per_year=12)
    p_straight = lattice.price_bond(straight, settle)["dirty_price"]
    p_call = lattice.price_bond(callable_ts, settle)["dirty_price"]
    p_put = lattice.price_bond(putable_ts, settle)["dirty_price"]

    assert p_call <= p_straight + 1e-9
    assert p_put >= p_straight - 1e-9

    # Zero-volatility lattice straight price must closely match exact curve DCF price
    zero_vol_lattice = ShortRateLattice(curve=_sample_curve(vol=0.0), maturity_years=5.0, steps_per_year=24)
    p_lat_0 = zero_vol_lattice.price_bond(straight, settle)["dirty_price"]
    p_exact = float(price_from_curve_exact(straight, settle, _sample_curve(vol=0.0)).dirty_price)
    assert abs(p_lat_0 - p_exact) < 0.08
