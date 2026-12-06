"""Exact Decimal day-count fraction implementations for fixed-income conventions."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Optional

from .calendar import HolidayCalendar, add_months, get_calendar, is_end_of_month, is_leap_year
from .models import DayCountConvention


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention,
    *,
    ref_start: Optional[date] = None,
    ref_end: Optional[date] = None,
    frequency: int = 2,
    maturity_date: Optional[date] = None,
    calendar: Optional[HolidayCalendar] = None,
    end_of_month: bool = True,
) -> Decimal:
    """Compute exact Decimal year fraction for [start, end) under the given convention."""
    if end < start:
        return -year_fraction(
            end,
            start,
            convention,
            ref_start=ref_start,
            ref_end=ref_end,
            frequency=frequency,
            maturity_date=maturity_date,
            calendar=calendar,
            end_of_month=end_of_month,
        )
    if end == start:
        return Decimal("0")

    actual_days = Decimal((end - start).days)

    if convention == DayCountConvention.ACT_365F:
        return actual_days / Decimal("365")

    if convention == DayCountConvention.ACT_360:
        return actual_days / Decimal("360")

    if convention == DayCountConvention.ACT_ACT_ISDA:
        return _act_act_isda(start, end)

    if convention == DayCountConvention.ACT_ACT_ICMA:
        return _act_act_icma(start, end, ref_start=ref_start, ref_end=ref_end, frequency=frequency)

    if convention == DayCountConvention.THIRTY_360_US:
        return _thirty_360_us(start, end, end_of_month=end_of_month)

    if convention == DayCountConvention.THIRTY_E_360:
        return _thirty_e_360(start, end)

    if convention == DayCountConvention.THIRTY_E_360_ISDA:
        return _thirty_e_360_isda(start, end, maturity_date=maturity_date)

    if convention == DayCountConvention.BUS_252:
        cal = calendar or get_calendar("IN_MUMBAI")
        return Decimal(cal.business_days_between(start, end)) / Decimal("252")

    raise ValueError(f"Unsupported day-count convention: {convention}")


def _act_act_isda(start: date, end: date) -> Decimal:
    total = Decimal("0")
    cur = start
    while cur.year < end.year:
        year_end = date(cur.year + 1, 1, 1)
        denom = Decimal("366") if is_leap_year(cur.year) else Decimal("365")
        total += Decimal((year_end - cur).days) / denom
        cur = year_end
    denom = Decimal("366") if is_leap_year(end.year) else Decimal("365")
    total += Decimal((end - cur).days) / denom
    return total


def _act_act_icma(
    start: date,
    end: date,
    *,
    ref_start: Optional[date],
    ref_end: Optional[date],
    frequency: int,
) -> Decimal:
    if frequency <= 0:
        return _act_act_isda(start, end)

    months_step = 12 // frequency
    freq_dec = Decimal(frequency)

    # If a valid single reference period contains [start, end], apply ICMA Rule 251 directly.
    if ref_start is not None and ref_end is not None and ref_end > ref_start:
        if start >= ref_start and end <= ref_end:
            denom = freq_dec * Decimal((ref_end - ref_start).days)
            return Decimal((end - start).days) / denom

    # Otherwise decompose into quasi-coupon periods stepping backward from `end`.
    total = Decimal("0")
    cur_end = end
    while cur_end > start:
        cur_ref_start = add_months(cur_end, -months_step, preserve_eom=True)
        seg_start = max(start, cur_ref_start)
        period_days = Decimal((cur_end - cur_ref_start).days)
        total += Decimal((cur_end - seg_start).days) / (freq_dec * period_days)
        cur_end = seg_start
    return total


def _thirty_360_us(start: date, end: date, *, end_of_month: bool) -> Decimal:
    d1, m1, y1 = start.day, start.month, start.year
    d2, m2, y2 = end.day, end.month, end.year

    feb_last_1 = start.month == 2 and is_end_of_month(start)
    feb_last_2 = end.month == 2 and is_end_of_month(end)

    if end_of_month and feb_last_1 and feb_last_2:
        d2 = 30
    if end_of_month and feb_last_1:
        d1 = 30
    if d2 == 31 and d1 in (30, 31):
        d2 = 30
    if d1 == 31:
        d1 = 30

    numerator = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
    return Decimal(numerator) / Decimal("360")


def _thirty_e_360(start: date, end: date) -> Decimal:
    d1 = 30 if start.day == 31 else start.day
    d2 = 30 if end.day == 31 else end.day
    numerator = 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)
    return Decimal(numerator) / Decimal("360")


def _thirty_e_360_isda(start: date, end: date, *, maturity_date: Optional[date]) -> Decimal:
    d1 = 30 if is_end_of_month(start) else start.day
    if is_end_of_month(end) and not (maturity_date == end and end.month == 2):
        d2 = 30
    else:
        d2 = end.day
    numerator = 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)
    return Decimal(numerator) / Decimal("360")
