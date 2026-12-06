"""Arbitrary-precision Decimal reference bond pricing, YTM, Z-spread, and risk engine."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext
from typing import Optional

from .calendar import get_calendar
from .curves import YieldCurve
from .daycount import year_fraction
from .models import BondTermSheet, BondType, CashFlow, OptionType, ValuationResult
from .schedule import compute_accrued_interest, generate_cash_flows

DECIMAL_PREC = 34


def _future_flows_and_times(
    term_sheet: BondTermSheet,
    settlement_date: date,
    curve: Optional[YieldCurve] = None,
) -> tuple[list[tuple[Decimal, Decimal]], Decimal, int]:
    """Return list of (time_in_years, cashflow_amount), accrued_interest, total_flow_count."""
    cal = get_calendar(term_sheet.calendar_name)

    def fwd_fn(d1: date, d2: date) -> Decimal:
        if curve is None:
            return term_sheet.coupon_rate
        t1 = float(year_fraction(curve.as_of_date, d1, term_sheet.day_count, calendar=cal))
        t2 = float(year_fraction(curve.as_of_date, d2, term_sheet.day_count, calendar=cal))
        return Decimal(str(curve.forward_rate(max(t1, 0.0), max(t2, max(t1, 0.0) + 1e-4))))

    flows = generate_cash_flows(
        term_sheet,
        settlement_date=settlement_date,
        forward_rate_fn=fwd_fn if term_sheet.bond_type == BondType.FLOATING else None,
    )
    accrued, active_cf = compute_accrued_interest(term_sheet, settlement_date, flows=flows)

    items: list[tuple[Decimal, Decimal]] = []
    for cf in flows:
        if cf.payment_date <= settlement_date:
            continue
        # If settlement is inside ex-coupon window of this flow, buyer forfeits its coupon
        amt = cf.principal_amount if (active_cf is not None and cf.period_index == active_cf.period_index and cf.is_ex_coupon) else cf.total_amount
        if amt == Decimal("0"):
            continue
        t_yr = year_fraction(
            settlement_date,
            cf.payment_date,
            term_sheet.day_count,
            ref_start=cf.ref_start,
            ref_end=cf.ref_end,
            frequency=term_sheet.frequency if term_sheet.frequency > 0 else 2,
            maturity_date=term_sheet.maturity_date,
            calendar=cal,
            end_of_month=term_sheet.end_of_month,
        )
        items.append((t_yr, amt))
    return items, accrued, len(flows)


def price_from_ytm_exact(
    term_sheet: BondTermSheet,
    settlement_date: date,
    ytm: Decimal,
    curve: Optional[YieldCurve] = None,
) -> dict[str, Decimal]:
    """Compute exact Decimal clean/dirty price, accrued, durations, convexity, and DV01 from YTM."""
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        items, accrued, cf_count = _future_flows_and_times(term_sheet, settlement_date, curve=curve)
        freq = Decimal(term_sheet.frequency if term_sheet.frequency > 0 else 2)
        base = Decimal("1") + ytm / freq
        if base <= Decimal("0"):
            raise ValueError(f"Invalid YTM={ytm} yields non-positive compounding base for freq={freq}")

        ln_base = base.ln()
        dirty = Decimal("0")
        d1 = Decimal("0")  # sum t * PV
        d2 = Decimal("0")  # sum t * (t + 1/f) * PV

        for t_yr, amt in items:
            df = (-freq * t_yr * ln_base).exp()
            pv = amt * df
            dirty += pv
            d1 += t_yr * pv
            d2 += t_yr * (t_yr + Decimal("1") / freq) * pv

        clean = dirty - accrued
        if dirty > Decimal("0"):
            mac_dur = d1 / dirty
            mod_dur = mac_dur / base
            convexity = d2 / (dirty * base * base)
            dv01 = (dirty * mod_dur) * Decimal("0.0001")
        else:
            mac_dur = mod_dur = convexity = dv01 = Decimal("0")

        return {
            "clean_price": clean,
            "dirty_price": dirty,
            "accrued_interest": accrued,
            "macaulay_duration": mac_dur,
            "modified_duration": mod_dur,
            "convexity": convexity,
            "dv01": dv01,
            "cash_flows_count": Decimal(cf_count),
        }


def solve_ytm_exact(
    term_sheet: BondTermSheet,
    settlement_date: date,
    target_dirty_price: Decimal,
    curve: Optional[YieldCurve] = None,
    tol: Decimal = Decimal("1e-14"),
) -> Decimal:
    """Safeguarded bracketed Newton-Raphson solver for exact Decimal YTM."""
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        items, _, _ = _future_flows_and_times(term_sheet, settlement_date, curve=curve)
        if not items:
            return Decimal("0")

        freq = Decimal(term_sheet.frequency if term_sheet.frequency > 0 else 2)

        def f_and_df(y: Decimal) -> tuple[Decimal, Decimal]:
            base = Decimal("1") + y / freq
            ln_b = base.ln()
            val = Decimal("0")
            deriv = Decimal("0")
            for t_yr, amt in items:
                df = (-freq * t_yr * ln_b).exp()
                pv = amt * df
                val += pv
                deriv -= t_yr * pv / base
            return val - target_dirty_price, deriv

        low = -freq + Decimal("0.005")
        high = Decimal("2.5")
        f_low, _ = f_and_df(low)
        f_high, _ = f_and_df(high)

        while f_high > Decimal("0") and high < Decimal("20"):
            high *= Decimal("2")
            f_high, _ = f_and_df(high)

        if f_low * f_high > Decimal("0"):
            raise ValueError("Target dirty price outside solvable YTM bracket")

        y = term_sheet.coupon_rate if low < term_sheet.coupon_rate < high else (low + high) / Decimal("2")
        for _ in range(100):
            f_val, df_val = f_and_df(y)
            if abs(f_val) < tol:
                return y
            if f_val > Decimal("0"):
                low = y
            else:
                high = y

            if df_val != Decimal("0"):
                y_new = y - f_val / df_val
                if low < y_new < high:
                    y = y_new
                else:
                    y = (low + high) / Decimal("2")
            else:
                y = (low + high) / Decimal("2")
            if abs(high - low) < tol:
                return y
        return y


def price_from_curve_exact(
    term_sheet: BondTermSheet,
    settlement_date: date,
    curve: YieldCurve,
    z_spread_bps: Decimal = Decimal("0"),
) -> ValuationResult:
    """Price a bond against a YieldCurve in Decimal arithmetic and derive YTM, YTW, and risk metrics."""
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PREC
        items, accrued, cf_count = _future_flows_and_times(term_sheet, settlement_date, curve=curve)
        spread = z_spread_bps / Decimal("10000")

        dirty = Decimal("0")
        for t_yr, amt in items:
            df_curve = Decimal(str(float(curve.discount_factor(float(t_yr)))))
            df_spread = (-spread * t_yr).exp()
            dirty += amt * df_curve * df_spread

        clean = dirty - accrued
        ytm = solve_ytm_exact(term_sheet, settlement_date, dirty, curve=curve)
        ytm_metrics = price_from_ytm_exact(term_sheet, settlement_date, ytm, curve=curve)

        # Compute Yield-to-Worst across maturity and call schedules
        ytw = ytm
        for opt in term_sheet.embedded_options:
            if opt.option_type == OptionType.CALL and opt.exercise_date > settlement_date:
                first_cpn = (
                    term_sheet.first_coupon_date
                    if (term_sheet.first_coupon_date is not None and term_sheet.first_coupon_date <= opt.exercise_date)
                    else None
                )
                truncated = term_sheet.model_copy(
                    update={
                        "maturity_date": opt.exercise_date,
                        "face_value": term_sheet.face_value * (opt.strike_price / Decimal("100")),
                        "first_coupon_date": first_cpn,
                        "embedded_options": [],
                        "amortization_schedule": [
                            a for a in term_sheet.amortization_schedule if a.payment_date <= opt.exercise_date
                        ],
                    }
                )
                try:
                    opt_accrued, _ = compute_accrued_interest(truncated, settlement_date)
                    ytc = solve_ytm_exact(truncated, settlement_date, clean + opt_accrued, curve=curve)
                    if ytc < ytw:
                        ytw = ytc
                except ValueError:
                    pass

        return ValuationResult(
            isin=term_sheet.isin,
            settlement_date=settlement_date,
            clean_price=clean,
            dirty_price=dirty,
            accrued_interest=accrued,
            ytm=ytm,
            ytw=ytw,
            macaulay_duration=ytm_metrics["macaulay_duration"],
            modified_duration=ytm_metrics["modified_duration"],
            convexity=ytm_metrics["convexity"],
            dv01=ytm_metrics["dv01"],
            z_spread_bps=z_spread_bps,
            cash_flows_count=cf_count,
        )
