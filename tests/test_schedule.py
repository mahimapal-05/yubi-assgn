"""Tests for cash-flow schedules, stubs, EOM preservation, amortizing, step-ups, and ex-coupon."""

from datetime import date
from decimal import Decimal

from bond_engine.calendar import get_calendar
from bond_engine.models import (
    AmortizationEntry,
    BondTermSheet,
    BondType,
    BusinessDayConvention,
    CouponStep,
    DayCountConvention,
    StubType,
)
from bond_engine.schedule import compute_accrued_interest, generate_cash_flows, generate_coupon_dates


def test_eom_preservation_across_february() -> None:
    ts = BondTermSheet(
        isin="EOM_TEST",
        issue_date=date(2024, 1, 31),
        maturity_date=date(2025, 1, 31),
        coupon_rate=Decimal("0.06"),
        frequency=12,
        end_of_month=True,
    )
    boundaries, _ = generate_coupon_dates(ts)
    assert boundaries[0] == date(2024, 1, 31)
    assert boundaries[1] == date(2024, 2, 29)  # Leap year EOM preserved
    assert boundaries[2] == date(2024, 3, 31)
    assert boundaries[3] == date(2024, 4, 30)


def test_short_vs_long_front_stubs() -> None:
    common = dict(
        isin="STUB_TEST",
        issue_date=date(2025, 2, 10),
        maturity_date=date(2027, 6, 15),
        coupon_rate=Decimal("0.07"),
        frequency=2,
    )
    short_b, _ = generate_coupon_dates(BondTermSheet(**common, stub_type=StubType.SHORT_FRONT))
    long_b, _ = generate_coupon_dates(BondTermSheet(**common, stub_type=StubType.LONG_FRONT))
    assert short_b[:3] == [date(2025, 2, 10), date(2025, 6, 15), date(2025, 12, 15)]
    assert long_b[:2] == [date(2025, 2, 10), date(2025, 12, 15)]


def test_modified_following_month_boundary_roll() -> None:
    cal = get_calendar("WEEKEND_ONLY")
    # 2026-01-31 is Saturday; Following is 2026-02-02 (next month), so Modified Following rolls back to Fri 2026-01-30
    rolled = cal.adjust(date(2026, 1, 31), BusinessDayConvention.MODIFIED_FOLLOWING)
    assert rolled == date(2026, 1, 30)


def test_amortizing_principal_conservation_invariant() -> None:
    ts = BondTermSheet(
        isin="AMORT_INV",
        bond_type=BondType.AMORTIZING,
        face_value=Decimal("1000"),
        issue_date=date(2025, 6, 15),
        maturity_date=date(2028, 6, 15),
        coupon_rate=Decimal("0.08"),
        frequency=2,
        day_count=DayCountConvention.THIRTY_360_US,
        amortization_schedule=[
            AmortizationEntry(payment_date=date(2026, 6, 15), principal_pct=Decimal("0.20")),
            AmortizationEntry(payment_date=date(2027, 6, 15), principal_pct=Decimal("0.30")),
            AmortizationEntry(payment_date=date(2028, 6, 15), principal_pct=Decimal("0.50")),
        ],
    )
    flows = generate_cash_flows(ts)
    assert sum(cf.principal_amount for cf in flows) == ts.face_value
    assert flows[-1].notional_outstanding == Decimal("500")


def test_ex_coupon_negative_accrued_invariant() -> None:
    ts = BondTermSheet(
        isin="EX_CPN",
        issue_date=date(2025, 1, 15),
        maturity_date=date(2028, 1, 15),
        coupon_rate=Decimal("0.08"),
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        ex_coupon_days=5,
        calendar_name="WEEKEND_ONLY",
    )
    # 2026-07-15 is Wednesday; 1 business day before is 2026-07-14 (inside 5-day ex-coupon window)
    acc_ex, cf_ex = compute_accrued_interest(ts, date(2026, 7, 14))
    acc_cum, cf_cum = compute_accrued_interest(ts, date(2026, 7, 1))
    assert cf_ex is not None and cf_ex.is_ex_coupon is True
    assert acc_ex < Decimal("0")
    assert cf_cum is not None and cf_cum.is_ex_coupon is False
    assert acc_cum > Decimal("0")


def test_step_up_coupon_schedule() -> None:
    ts = BondTermSheet(
        isin="STEP_UP",
        bond_type=BondType.STEP_UP,
        issue_date=date(2025, 1, 15),
        maturity_date=date(2028, 1, 15),
        coupon_rate=Decimal("0.06"),
        frequency=1,
        step_schedule=[
            CouponStep(effective_date=date(2026, 1, 15), coupon_rate=Decimal("0.075")),
            CouponStep(effective_date=date(2027, 1, 15), coupon_rate=Decimal("0.09")),
        ],
    )
    flows = generate_cash_flows(ts)
    assert [cf.coupon_rate for cf in flows] == [Decimal("0.06"), Decimal("0.075"), Decimal("0.09")]
