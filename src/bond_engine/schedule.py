"""Deterministic cash-flow schedule generator supporting stubs, EOM, step-ups, amortizing, FRN, and ex-coupon."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Callable, Optional

from .calendar import add_months, get_calendar
from .daycount import year_fraction
from .models import BondTermSheet, BondType, CashFlow, StubType


def generate_coupon_dates(term_sheet: BondTermSheet) -> tuple[list[date], list[tuple[date, date]]]:
    """Generate unadjusted accrual boundaries and notional ICMA reference periods.

    Returns:
        boundaries: sorted list of accrual boundary dates [dated_date, ..., maturity_date]
        ref_periods: matching list of (ref_start, ref_end) for each accrual period
    """
    dated = term_sheet.dated_date or term_sheet.issue_date
    maturity = term_sheet.maturity_date

    if term_sheet.frequency == 0 or term_sheet.bond_type == BondType.ZERO_COUPON:
        return [dated, maturity], [(dated, maturity)]

    step_months = 12 // term_sheet.frequency
    preserve_eom = term_sheet.end_of_month

    # Explicit front/back stub overrides take priority when provided
    if term_sheet.first_coupon_date is not None:
        boundaries = [dated]
        cur = term_sheet.first_coupon_date
        if cur <= dated or cur > maturity:
            raise ValueError("first_coupon_date must lie in (dated_date, maturity_date]")
        while cur < maturity:
            boundaries.append(cur)
            cur = add_months(cur, step_months, preserve_eom=preserve_eom)
        if boundaries[-1] != maturity:
            boundaries.append(maturity)
    elif term_sheet.stub_type in (StubType.SHORT_FRONT, StubType.LONG_FRONT):
        # Generate backward from maturity
        rev_dates = [maturity]
        k = 1
        while True:
            prev = add_months(maturity, -k * step_months, preserve_eom=preserve_eom)
            if prev <= dated:
                break
            rev_dates.append(prev)
            k += 1
        dates = list(reversed(rev_dates))
        if term_sheet.stub_type == StubType.LONG_FRONT and len(dates) >= 2:
            # Merge the short front stub into the first full period
            dates = [dated] + dates[1:]
        else:
            dates = [dated] + dates
        boundaries = dates
    else:
        # SHORT_BACK or LONG_BACK: generate forward from dated_date
        dates = [dated]
        k = 1
        while True:
            nxt = add_months(dated, k * step_months, preserve_eom=preserve_eom)
            if nxt >= maturity:
                break
            dates.append(nxt)
            k += 1
        if term_sheet.stub_type == StubType.LONG_BACK and len(dates) >= 2:
            dates = dates[:-1] + [maturity]
        else:
            dates = dates + [maturity]
        boundaries = dates

    # Compute exact ICMA reference period (ref_start, ref_end) for each accrual period
    ref_periods: list[tuple[date, date]] = []
    n_periods = len(boundaries) - 1
    for i in range(n_periods):
        p_start, p_end = boundaries[i], boundaries[i + 1]
        if i == 0 and term_sheet.stub_type in (StubType.SHORT_FRONT, StubType.LONG_FRONT):
            r_end = p_end
            r_start = add_months(r_end, -step_months, preserve_eom=preserve_eom)
        elif i == n_periods - 1 and term_sheet.stub_type in (StubType.SHORT_BACK, StubType.LONG_BACK):
            r_start = p_start
            r_end = add_months(r_start, step_months, preserve_eom=preserve_eom)
        else:
            r_start, r_end = p_start, p_end
        ref_periods.append((r_start, r_end))

    return boundaries, ref_periods


def _resolve_coupon_rate(
    term_sheet: BondTermSheet,
    accrual_start: date,
    forward_rate_fn: Optional[Callable[[date, date], Decimal]] = None,
) -> Decimal:
    """Determine annual coupon rate for a given period, handling step-ups and FRNs."""
    if term_sheet.bond_type == BondType.ZERO_COUPON:
        return Decimal("0")

    if term_sheet.bond_type == BondType.FLOATING:
        if forward_rate_fn is None:
            base = term_sheet.coupon_rate
        else:
            # Forward rate will be passed by caller on [accrual_start, accrual_end]
            base = forward_rate_fn(accrual_start, accrual_start)
        spread = term_sheet.spread_bps / Decimal("10000")
        rate = base + spread
        if term_sheet.cap_rate is not None:
            rate = min(rate, term_sheet.cap_rate)
        if term_sheet.floor_rate is not None:
            rate = max(rate, term_sheet.floor_rate)
        return rate

    rate = term_sheet.coupon_rate
    if term_sheet.step_schedule:
        # Apply the latest step whose effective_date <= accrual_start
        eligible = [s for s in term_sheet.step_schedule if s.effective_date <= accrual_start]
        if eligible:
            eligible.sort(key=lambda s: s.effective_date)
            rate = eligible[-1].coupon_rate
    return rate


def generate_cash_flows(
    term_sheet: BondTermSheet,
    settlement_date: Optional[date] = None,
    forward_rate_fn: Optional[Callable[[date, date], Decimal]] = None,
) -> list[CashFlow]:
    """Build deterministic cash-flow schedule with exact accrual fractions and amortizations."""
    cal = get_calendar(term_sheet.calendar_name)
    boundaries, ref_periods = generate_coupon_dates(term_sheet)

    # Map amortization redemptions onto period payment dates
    amort_sorted = sorted(term_sheet.amortization_schedule, key=lambda a: a.payment_date)
    face = term_sheet.face_value
    outstanding = face
    redeemed_total = Decimal("0")

    flows: list[CashFlow] = []
    n_periods = len(boundaries) - 1

    for idx in range(n_periods):
        acc_start = boundaries[idx]
        acc_end = boundaries[idx + 1]
        ref_start, ref_end = ref_periods[idx]
        pay_date = cal.adjust(acc_end, term_sheet.business_day_convention)

        dcf = year_fraction(
            acc_start,
            acc_end,
            term_sheet.day_count,
            ref_start=ref_start,
            ref_end=ref_end,
            frequency=term_sheet.frequency,
            maturity_date=term_sheet.maturity_date,
            calendar=cal,
            end_of_month=term_sheet.end_of_month,
        )

        if term_sheet.bond_type == BondType.FLOATING and forward_rate_fn is not None:
            base_fwd = forward_rate_fn(acc_start, acc_end)
            spread = term_sheet.spread_bps / Decimal("10000")
            c_rate = base_fwd + spread
            if term_sheet.cap_rate is not None:
                c_rate = min(c_rate, term_sheet.cap_rate)
            if term_sheet.floor_rate is not None:
                c_rate = max(c_rate, term_sheet.floor_rate)
        else:
            c_rate = _resolve_coupon_rate(term_sheet, acc_start)

        coupon_amt = outstanding * c_rate * dcf

        # Principal amortization on this period
        if idx == n_periods - 1:
            principal_amt = face - redeemed_total
        else:
            pct = sum(
                (a.principal_pct for a in amort_sorted if acc_start < a.payment_date <= acc_end),
                Decimal("0"),
            )
            principal_amt = face * pct
            if redeemed_total + principal_amt > face:
                principal_amt = face - redeemed_total

        is_ex = False
        if settlement_date is not None and term_sheet.ex_coupon_days > 0:
            ex_cutoff = cal.add_business_days(pay_date, -term_sheet.ex_coupon_days)
            if acc_start <= settlement_date < pay_date and settlement_date >= ex_cutoff:
                is_ex = True

        flows.append(
            CashFlow(
                period_index=idx + 1,
                accrual_start=acc_start,
                accrual_end=acc_end,
                payment_date=pay_date,
                ref_start=ref_start,
                ref_end=ref_end,
                accrual_fraction=dcf,
                coupon_rate=c_rate,
                notional_outstanding=outstanding,
                coupon_amount=coupon_amt,
                principal_amount=principal_amt,
                total_amount=coupon_amt + principal_amt,
                is_ex_coupon=is_ex,
            )
        )

        redeemed_total += principal_amt
        outstanding = face - redeemed_total

    return flows


def compute_accrued_interest(
    term_sheet: BondTermSheet,
    settlement_date: date,
    flows: Optional[list[CashFlow]] = None,
) -> tuple[Decimal, Optional[CashFlow]]:
    """Compute exact accrued interest (supporting cum- and ex-coupon periods)."""
    if term_sheet.bond_type == BondType.ZERO_COUPON or term_sheet.frequency == 0:
        return Decimal("0"), None

    cal = get_calendar(term_sheet.calendar_name)
    if flows is None:
        flows = generate_cash_flows(term_sheet, settlement_date=settlement_date)

    dated = term_sheet.dated_date or term_sheet.issue_date
    if settlement_date <= dated or settlement_date >= term_sheet.maturity_date:
        return Decimal("0"), None

    # Locate the active accrual period containing settlement_date
    active: Optional[CashFlow] = None
    for cf in flows:
        if cf.accrual_start <= settlement_date < cf.accrual_end:
            active = cf
            break
    if active is None:
        return Decimal("0"), None

    if active.is_ex_coupon:
        # Ex-coupon period: buyer forfeits upcoming coupon, so accrued is negative
        dcf_rem = year_fraction(
            settlement_date,
            active.accrual_end,
            term_sheet.day_count,
            ref_start=active.ref_start,
            ref_end=active.ref_end,
            frequency=term_sheet.frequency,
            maturity_date=term_sheet.maturity_date,
            calendar=cal,
            end_of_month=term_sheet.end_of_month,
        )
        accrued = -active.notional_outstanding * active.coupon_rate * dcf_rem
        return accrued, active

    dcf_accrued = year_fraction(
        active.accrual_start,
        settlement_date,
        term_sheet.day_count,
        ref_start=active.ref_start,
        ref_end=active.ref_end,
        frequency=term_sheet.frequency,
        maturity_date=term_sheet.maturity_date,
        calendar=cal,
        end_of_month=term_sheet.end_of_month,
    )
    accrued = active.notional_outstanding * active.coupon_rate * dcf_accrued
    return accrued, active
