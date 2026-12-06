"""Calibrated Black-Derman-Toy (lognormal) binomial short-rate lattice for callable/putable OAS pricing."""

from __future__ import annotations

from datetime import date
from typing import Optional

import numpy as np
from scipy.optimize import brentq

from .calendar import get_calendar
from .curves import YieldCurve
from .daycount import year_fraction
from .models import BondTermSheet, BondType, OptionType
from .schedule import compute_accrued_interest, generate_cash_flows


class ShortRateLattice:
    """Arbitrage-free BDT binomial lattice calibrated via forward Arrow-Debreu induction."""

    def __init__(
        self,
        curve: YieldCurve,
        maturity_years: float,
        steps_per_year: int = 12,
        sigma: Optional[float] = None,
    ) -> None:
        self.curve = curve
        self.maturity_years = max(float(maturity_years), 1.0 / steps_per_year)
        self.steps = max(2, int(round(self.maturity_years * steps_per_year)))
        self.dt = self.maturity_years / self.steps
        self.sigma = float(curve.short_rate_vol if sigma is None else sigma)
        self.rates = self._calibrate_bdt()

    def _calibrate_bdt(self) -> list[np.ndarray]:
        """Calibrate node short rates r_{i,j} = u_i * exp(2*sigma*sqrt(dt)*j) to match DF(t_{i+1})."""
        n = self.steps
        dt = self.dt
        vol_step = 2.0 * self.sigma * np.sqrt(dt)
        rates: list[np.ndarray] = []

        # Arrow-Debreu state prices at step i
        q = np.array([1.0], dtype=np.float64)

        for i in range(n):
            t_next = (i + 1) * dt
            target_df = float(self.curve.discount_factor(t_next))
            j_idx = np.arange(i + 1, dtype=np.float64)
            # Center state index around 0 so median rate ~ u_i
            exponents = np.exp(vol_step * (j_idx - 0.5 * i))

            def price_err(u: float) -> float:
                r_vec = u * exponents
                return float(np.sum(q * np.exp(-r_vec * dt))) - target_df

            # Solve median short rate u_i > 0 using Brent's method
            lo, hi = 1e-6, 0.50
            while price_err(hi) > 0.0 and hi < 5.0:
                hi *= 2.0
            u_i = float(brentq(price_err, lo, hi, xtol=1e-12, rtol=1e-12))
            r_i = u_i * exponents
            rates.append(r_i)

            # Propagate Arrow-Debreu state prices to step i+1
            q_next = np.zeros(i + 2, dtype=np.float64)
            disc = q * np.exp(-r_i * dt)
            q_next[:-1] += 0.5 * disc
            q_next[1:] += 0.5 * disc
            q = q_next

        return rates

    def price_bond(
        self,
        term_sheet: BondTermSheet,
        settlement_date: date,
        oas_bps: float = 0.0,
        include_options: bool = True,
    ) -> dict[str, float]:
        """Price a bond (straight or callable/putable) on the calibrated lattice."""
        cal = get_calendar(term_sheet.calendar_name)
        flows = generate_cash_flows(term_sheet, settlement_date=settlement_date)
        accrued, active_cf = compute_accrued_interest(term_sheet, settlement_date, flows=flows)
        accrued_f = float(accrued)

        n = self.steps
        dt = self.dt
        spread = oas_bps / 10_000.0

        # Map cash flows onto nearest lattice time step i in [1..n]
        step_cfs = np.zeros(n + 1, dtype=np.float64)
        for cf in flows:
            if cf.payment_date <= settlement_date:
                continue
            amt = float(
                cf.principal_amount
                if (active_cf is not None and cf.period_index == active_cf.period_index and cf.is_ex_coupon)
                else cf.total_amount
            )
            t_yr = float(
                year_fraction(
                    settlement_date,
                    cf.payment_date,
                    term_sheet.day_count,
                    ref_start=cf.ref_start,
                    ref_end=cf.ref_end,
                    frequency=term_sheet.frequency if term_sheet.frequency > 0 else 2,
                    maturity_date=term_sheet.maturity_date,
                    calendar=cal,
                )
            )
            step_idx = min(n, max(1, int(round(t_yr / dt))))
            step_cfs[step_idx] += amt

        # Map embedded options onto lattice steps
        call_strikes: dict[int, float] = {}
        put_strikes: dict[int, float] = {}
        if include_options and term_sheet.embedded_options:
            for opt in term_sheet.embedded_options:
                if opt.exercise_date <= settlement_date or opt.exercise_date >= term_sheet.maturity_date:
                    continue
                t_opt = float(year_fraction(settlement_date, opt.exercise_date, term_sheet.day_count, calendar=cal))
                step_idx = min(n - 1, max(1, int(round(t_opt / dt))))
                opt_accrued, _ = compute_accrued_interest(term_sheet, opt.exercise_date, flows=flows)
                dirty_strike = float(term_sheet.face_value * opt.strike_price / 100) + float(opt_accrued)
                if opt.option_type == OptionType.CALL:
                    call_strikes[step_idx] = min(call_strikes.get(step_idx, np.inf), dirty_strike)
                else:
                    put_strikes[step_idx] = max(put_strikes.get(step_idx, -np.inf), dirty_strike)

        # Terminal value at step n (already includes principal + final coupon)
        v = np.full(n + 1, step_cfs[n], dtype=np.float64)

        for i in range(n - 1, -1, -1):
            r_i = self.rates[i] + spread
            disc = np.exp(-r_i * dt)
            cont = 0.5 * (v[:-1] + v[1:]) * disc
            v_i = cont + step_cfs[i]

            if i in call_strikes:
                # Issuer calls at min(continuation_ex_coupon, strike) + coupon due at step i
                v_i = np.minimum(cont, call_strikes[i]) + step_cfs[i]
            if i in put_strikes:
                v_i = np.maximum(cont, put_strikes[i]) + step_cfs[i]

            v = v_i

        dirty_price = float(v[0])
        return {
            "dirty_price": dirty_price,
            "clean_price": dirty_price - accrued_f,
            "accrued_interest": accrued_f,
        }


def solve_oas_bps(
    term_sheet: BondTermSheet,
    settlement_date: date,
    curve: YieldCurve,
    market_dirty_price: float,
    steps_per_year: int = 12,
) -> float:
    """Solve Option-Adjusted Spread (bps) on the calibrated BDT lattice."""
    cal = get_calendar(term_sheet.calendar_name)
    mat_t = float(year_fraction(settlement_date, term_sheet.maturity_date, term_sheet.day_count, calendar=cal))
    lattice = ShortRateLattice(curve=curve, maturity_years=mat_t, steps_per_year=steps_per_year)

    def err(oas: float) -> float:
        return lattice.price_bond(term_sheet, settlement_date, oas_bps=oas)["dirty_price"] - market_dirty_price

    return float(brentq(err, -500.0, 2000.0, xtol=1e-6, rtol=1e-6))
