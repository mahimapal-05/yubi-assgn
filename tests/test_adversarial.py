"""Adversarial & property-based randomized fuzz testing over 100 unseen synthetic term sheets."""

from datetime import date, timedelta
from decimal import Decimal

import numpy as np

from bond_engine.batch_pricer import BatchBondMatrix
from bond_engine.exact_pricer import price_from_ytm_exact, solve_ytm_exact
from bond_engine.models import (
    AmortizationEntry,
    BondTermSheet,
    BondType,
    BusinessDayConvention,
    DayCountConvention,
    StubType,
)


def test_randomized_adversarial_term_sheets_invariants() -> None:
    """Fuzz 100 unseen heterogeneous bonds (negative yields, distressed yields, stubs, leap years, amortizing)."""
    rng = np.random.default_rng(2026)
    day_counts = list(DayCountConvention)
    stubs = list(StubType)
    bdcs = list(BusinessDayConvention)
    freqs = [1, 2, 4, 12]

    settle = date(2026, 6, 15)
    bonds: list[BondTermSheet] = []
    ytms: list[float] = []

    for i in range(100):
        # Mix leap-year Feb 29, 31st-of-month EOM, and standard issue dates
        if i % 5 == 0:
            issue_dt = date(2024, 2, 29)
        elif i % 5 == 1:
            issue_dt = date(2024, 1, 31)
        else:
            issue_dt = date(2024, 1, 1) + timedelta(days=int(rng.integers(0, 700)))

        years = int(rng.integers(2, 12))
        mat_dt = date(issue_dt.year + years, issue_dt.month, min(issue_dt.day, 28))
        if mat_dt <= settle:
            mat_dt = settle + timedelta(days=365 * 2)

        is_zcb = (i % 10 == 0)
        is_amort = (i % 10 == 3)
        freq = 0 if is_zcb else int(freqs[i % len(freqs)])
        cpn = Decimal("0") if is_zcb else Decimal(str(round(float(rng.uniform(0.0, 0.16)), 4)))

        amort = []
        if is_amort:
            mid_dt = settle + timedelta(days=365)
            if mid_dt < mat_dt:
                amort = [
                    AmortizationEntry(payment_date=mid_dt, principal_pct=Decimal("0.40")),
                    AmortizationEntry(payment_date=mat_dt, principal_pct=Decimal("0.60")),
                ]

        ts = BondTermSheet(
            isin=f"ADV_{i:03d}",
            bond_type=BondType.ZERO_COUPON if is_zcb else (BondType.AMORTIZING if is_amort else BondType.FIXED),
            face_value=Decimal("100"),
            issue_date=issue_dt,
            maturity_date=mat_dt,
            coupon_rate=cpn,
            frequency=freq,
            day_count=day_counts[i % len(day_counts)],
            business_day_convention=bdcs[i % len(bdcs)],
            calendar_name="IN_MUMBAI" if i % 2 == 0 else "US_FED",
            end_of_month=(i % 2 == 0),
            stub_type=stubs[i % len(stubs)],
            ex_coupon_days=5 if (not is_zcb and i % 7 == 0) else 0,
            amortization_schedule=amort,
        )
        bonds.append(ts)

        # Include negative yield (-1.2%) and distressed high yield (+32%) edge cases
        if i % 15 == 0:
            y = -0.012
        elif i % 15 == 1:
            y = 0.32
        else:
            y = round(float(rng.uniform(0.01, 0.18)), 4)
        ytms.append(y)

    ytm_arr = np.asarray(ytms, dtype=np.float64)
    matrix = BatchBondMatrix.from_term_sheets(bonds, settle)
    batch_res = matrix.price_yield_batch(ytm_arr)
    solved_ytms = matrix.solve_ytm_batch(batch_res["dirty_price"])

    assert np.all(np.isfinite(batch_res["dirty_price"]))
    assert np.all(batch_res["dirty_price"] > 0.0)
    assert np.max(np.abs(solved_ytms - ytm_arr)) < 1e-10

    # Cross-check every 4th adversarial bond against arbitrary-precision Decimal engine
    for idx in range(0, len(bonds), 4):
        exact = price_from_ytm_exact(bonds[idx], settle, Decimal(str(ytms[idx])))
        assert abs(exact["clean_price"] + exact["accrued_interest"] - exact["dirty_price"]) < Decimal("1e-24")
        assert abs(float(exact["dirty_price"]) - batch_res["dirty_price"][idx]) < 1e-9
        y_exact = solve_ytm_exact(bonds[idx], settle, exact["dirty_price"])
        assert abs(float(y_exact) - ytms[idx]) < 1e-11
