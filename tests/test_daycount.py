"""Unit, edge-case, and invariant tests for all 8 day-count conventions."""

from datetime import date, timedelta
from decimal import Decimal

import pytest

from bond_engine.calendar import get_calendar
from bond_engine.daycount import year_fraction
from bond_engine.models import DayCountConvention


def test_known_day_count_values() -> None:
    d1, d2 = date(2024, 1, 31), date(2024, 7, 31)
    assert year_fraction(d1, d2, DayCountConvention.ACT_365F) == Decimal(182) / Decimal(365)
    assert year_fraction(d1, d2, DayCountConvention.ACT_360) == Decimal(182) / Decimal(360)
    assert year_fraction(d1, d2, DayCountConvention.THIRTY_E_360) == Decimal(180) / Decimal(360)
    assert year_fraction(d1, d2, DayCountConvention.THIRTY_360_US) == Decimal(180) / Decimal(360)
    assert year_fraction(
        d1, d2, DayCountConvention.ACT_ACT_ICMA, ref_start=d1, ref_end=d2, frequency=2
    ) == Decimal("0.5")


def test_act_act_isda_leap_year_split() -> None:
    d1, d2 = date(2024, 7, 1), date(2025, 7, 1)
    # 184 days in leap year 2024 (/366) + 181 days in 2025 (/365)
    expected = Decimal(184) / Decimal(366) + Decimal(181) / Decimal(365)
    assert year_fraction(d1, d2, DayCountConvention.ACT_ACT_ISDA) == expected


def test_february_eom_30_360_us_edge_case() -> None:
    # Leap Feb 29 -> Mar 31 under 30/360 US EOM: D1 becomes 30, then D2=31 with D1=30 -> D2=30 => 30/360
    d1, d2 = date(2024, 2, 29), date(2024, 3, 31)
    assert year_fraction(d1, d2, DayCountConvention.THIRTY_360_US, end_of_month=True) == Decimal(30) / Decimal(360)
    # 30E/360 ISDA: Feb 29 EOM -> 30, Mar 31 EOM -> 30
    assert year_fraction(d1, d2, DayCountConvention.THIRTY_E_360_ISDA) == Decimal(30) / Decimal(360)


@pytest.mark.parametrize(
    "convention",
    [
        DayCountConvention.ACT_365F,
        DayCountConvention.ACT_360,
        DayCountConvention.ACT_ACT_ISDA,
        DayCountConvention.THIRTY_E_360,
        DayCountConvention.BUS_252,
    ],
)
def test_partition_of_unity_additivity_invariant(convention: DayCountConvention) -> None:
    """Invariant: dcf(d1, dm) + dcf(dm, d2) == dcf(d1, d2) for additive conventions."""
    cal = get_calendar("IN_MUMBAI")
    d1, dm, d2 = date(2024, 2, 15), date(2024, 11, 20), date(2025, 6, 30)
    lhs = year_fraction(d1, dm, convention, calendar=cal) + year_fraction(dm, d2, convention, calendar=cal)
    rhs = year_fraction(d1, d2, convention, calendar=cal)
    assert abs(lhs - rhs) < Decimal("1e-26")


def test_icma_additivity_within_reference_period() -> None:
    ref_s, ref_e = date(2026, 1, 31), date(2026, 7, 31)
    mid = date(2026, 4, 15)
    f1 = year_fraction(ref_s, mid, DayCountConvention.ACT_ACT_ICMA, ref_start=ref_s, ref_end=ref_e, frequency=2)
    f2 = year_fraction(mid, ref_e, DayCountConvention.ACT_ACT_ICMA, ref_start=ref_s, ref_end=ref_e, frequency=2)
    assert f1 + f2 == Decimal("0.5")


@pytest.mark.parametrize("convention", list(DayCountConvention))
def test_antisymmetry_and_zero_diagonal_invariant(convention: DayCountConvention) -> None:
    d1, d2 = date(2025, 3, 10), date(2025, 9, 10)
    assert year_fraction(d1, d1, convention) == Decimal("0")
    assert year_fraction(d1, d2, convention) == -year_fraction(d2, d1, convention)
    assert year_fraction(d1, d1 + timedelta(days=1), convention) >= Decimal("0")
