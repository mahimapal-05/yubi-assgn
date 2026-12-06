"""Holiday calendars, date arithmetic, and ISDA business day conventions."""

from __future__ import annotations

import calendar as py_calendar
from datetime import date, timedelta
from functools import lru_cache
from typing import Iterable

from .models import BusinessDayConvention

# Fixed/representative institutional market holidays (2024-2030) for deterministic offline runs.
_BASE_HOLIDAYS: dict[str, set[tuple[int, int]]] = {
    "IN_MUMBAI": {
        (1, 26),   # Republic Day
        (5, 1),    # Maharashtra Day
        (8, 15),   # Independence Day
        (10, 2),   # Gandhi Jayanti
        (12, 25),  # Christmas
    },
    "US_FED": {
        (1, 1),    # New Year's Day
        (6, 19),   # Juneteenth
        (7, 4),    # Independence Day
        (11, 11),  # Veterans Day
        (12, 25),  # Christmas
    },
    "TARGET": {
        (1, 1),    # New Year's Day
        (5, 1),    # Labour Day
        (12, 25),  # Christmas
        (12, 26),  # Boxing Day
    },
    "WEEKEND_ONLY": set(),
}


def is_leap_year(year: int) -> bool:
    return py_calendar.isleap(year)


def days_in_month(year: int, month: int) -> int:
    return py_calendar.monthrange(year, month)[1]


def is_end_of_month(d: date) -> bool:
    return d.day == days_in_month(d.year, d.month)


def add_months(d: date, months: int, preserve_eom: bool = True) -> date:
    """Add signed months to a date with optional End-of-Month (EOM) preservation."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    target_year = total_months // 12
    target_month = (total_months % 12) + 1
    max_day = days_in_month(target_year, target_month)
    if preserve_eom and is_end_of_month(d):
        target_day = max_day
    else:
        target_day = min(d.day, max_day)
    return date(target_year, target_month, target_day)


class HolidayCalendar:
    """Deterministic business day calendar with weekend and market holiday support."""

    def __init__(self, name: str = "IN_MUMBAI", extra_holidays: Iterable[date] = ()) -> None:
        self.name = name.upper()
        if self.name not in _BASE_HOLIDAYS:
            raise ValueError(f"Unknown calendar '{name}'. Supported: {sorted(_BASE_HOLIDAYS)}")
        self._fixed_md = _BASE_HOLIDAYS[self.name]
        self._extra_holidays: frozenset[date] = frozenset(extra_holidays)

    def is_holiday(self, d: date) -> bool:
        if d.weekday() >= 5:  # Saturday=5, Sunday=6
            return True
        if (d.month, d.day) in self._fixed_md:
            return True
        return d in self._extra_holidays

    def is_business_day(self, d: date) -> bool:
        return not self.is_holiday(d)

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        """Roll a date according to the specified ISDA Business Day Convention."""
        if convention == BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d

        if convention == BusinessDayConvention.FOLLOWING:
            cur = d
            while self.is_holiday(cur):
                cur += timedelta(days=1)
            return cur

        if convention == BusinessDayConvention.PRECEDING:
            cur = d
            while self.is_holiday(cur):
                cur -= timedelta(days=1)
            return cur

        if convention == BusinessDayConvention.MODIFIED_FOLLOWING:
            cur = d
            while self.is_holiday(cur):
                cur += timedelta(days=1)
            if cur.month != d.month:
                cur = d
                while self.is_holiday(cur):
                    cur -= timedelta(days=1)
            return cur

        if convention == BusinessDayConvention.MODIFIED_PRECEDING:
            cur = d
            while self.is_holiday(cur):
                cur -= timedelta(days=1)
            if cur.month != d.month:
                cur = d
                while self.is_holiday(cur):
                    cur += timedelta(days=1)
            return cur

        raise ValueError(f"Unsupported convention: {convention}")

    def add_business_days(self, d: date, n: int) -> date:
        """Shift date by signed integer n business days."""
        if n == 0:
            return d
        step = 1 if n > 0 else -1
        remaining = abs(n)
        cur = d
        while remaining > 0:
            cur += timedelta(days=step)
            if self.is_business_day(cur):
                remaining -= 1
        return cur

    def business_days_between(self, start: date, end: date) -> int:
        """Count business days in half-open interval [start, end)."""
        if end <= start:
            return 0
        count = 0
        cur = start
        while cur < end:
            if self.is_business_day(cur):
                count += 1
            cur += timedelta(days=1)
        return count


@lru_cache(maxsize=16)
def get_calendar(name: str = "IN_MUMBAI") -> HolidayCalendar:
    return HolidayCalendar(name=name)
