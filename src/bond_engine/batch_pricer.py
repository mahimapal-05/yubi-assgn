"""High-throughput vectorized NumPy batch bond pricing, YTM solver, Z-spread, and KRD engine."""

from __future__ import annotations

from datetime import date
from typing import Optional, Sequence

import numpy as np

from .calendar import get_calendar
from .curves import YieldCurve
from .daycount import year_fraction
from .models import BondTermSheet, BondType
from .schedule import compute_accrued_interest, generate_cash_flows


class BatchBondMatrix:
    """Contiguous SoA (Structure-of-Arrays) matrix layout for SIMD-friendly vectorized pricing."""

    def __init__(
        self,
        isins: list[str],
        cf_amounts: np.ndarray,  # (N, M)
        cf_times: np.ndarray,    # (N, M)
        cf_mask: np.ndarray,     # (N, M) bool
        accrued: np.ndarray,     # (N,)
        freqs: np.ndarray,       # (N,)
        init_ytms: np.ndarray,   # (N,)
    ) -> None:
        self.isins = isins
        self.cf_amounts = np.ascontiguousarray(cf_amounts, dtype=np.float64)
        self.cf_times = np.ascontiguousarray(cf_times, dtype=np.float64)
        self.cf_mask = np.ascontiguousarray(cf_mask, dtype=bool)
        self.accrued = np.ascontiguousarray(accrued, dtype=np.float64)
        self.freqs = np.ascontiguousarray(freqs, dtype=np.float64)
        self.init_ytms = np.ascontiguousarray(init_ytms, dtype=np.float64)
        self.n_bonds, self.max_flows = self.cf_amounts.shape

    @classmethod
    def from_term_sheets(
        cls,
        term_sheets: Sequence[BondTermSheet],
        settlement_date: date,
        curve: Optional[YieldCurve] = None,
    ) -> "BatchBondMatrix":
        """Compile heterogeneous bond term sheets into padded contiguous NumPy matrices."""
        n = len(term_sheets)
        if n == 0:
            raise ValueError("BatchBondMatrix requires at least one term sheet")

        per_bond_items: list[list[tuple[float, float]]] = []
        accrued_arr = np.zeros(n, dtype=np.float64)
        freq_arr = np.zeros(n, dtype=np.float64)
        init_y = np.zeros(n, dtype=np.float64)
        isins: list[str] = []
        max_len = 1

        for idx, ts in enumerate(term_sheets):
            cal = get_calendar(ts.calendar_name)

            def fwd_fn(d1: date, d2: date, _ts=ts, _cal=cal):
                from decimal import Decimal
                if curve is None:
                    return _ts.coupon_rate
                t1 = float(year_fraction(curve.as_of_date, d1, _ts.day_count, calendar=_cal))
                t2 = float(year_fraction(curve.as_of_date, d2, _ts.day_count, calendar=_cal))
                return Decimal(str(curve.forward_rate(max(t1, 0.0), max(t2, max(t1, 0.0) + 1e-4))))

            flows = generate_cash_flows(
                ts,
                settlement_date=settlement_date,
                forward_rate_fn=fwd_fn if ts.bond_type == BondType.FLOATING else None,
            )
            acc, active_cf = compute_accrued_interest(ts, settlement_date, flows=flows)
            accrued_arr[idx] = float(acc)
            freq_arr[idx] = float(ts.frequency if ts.frequency > 0 else 2)
            init_y[idx] = float(ts.coupon_rate) if ts.coupon_rate > 0 else 0.06
            isins.append(ts.isin)

            items: list[tuple[float, float]] = []
            for cf in flows:
                if cf.payment_date <= settlement_date:
                    continue
                amt = float(
                    cf.principal_amount
                    if (active_cf is not None and cf.period_index == active_cf.period_index and cf.is_ex_coupon)
                    else cf.total_amount
                )
                if amt == 0.0:
                    continue
                t_yr = float(
                    year_fraction(
                        settlement_date,
                        cf.payment_date,
                        ts.day_count,
                        ref_start=cf.ref_start,
                        ref_end=cf.ref_end,
                        frequency=ts.frequency if ts.frequency > 0 else 2,
                        maturity_date=ts.maturity_date,
                        calendar=cal,
                        end_of_month=ts.end_of_month,
                    )
                )
                items.append((t_yr, amt))

            max_len = max(max_len, len(items))
            per_bond_items.append(items)

        cf_amounts = np.zeros((n, max_len), dtype=np.float64)
        cf_times = np.zeros((n, max_len), dtype=np.float64)
        cf_mask = np.zeros((n, max_len), dtype=bool)

        for idx, items in enumerate(per_bond_items):
            for j, (t_yr, amt) in enumerate(items):
                cf_times[idx, j] = t_yr
                cf_amounts[idx, j] = amt
                cf_mask[idx, j] = True

        return cls(
            isins=isins,
            cf_amounts=cf_amounts,
            cf_times=cf_times,
            cf_mask=cf_mask,
            accrued=accrued_arr,
            freqs=freq_arr,
            init_ytms=init_y,
        )

    def price_yield_batch(self, ytms: np.ndarray) -> dict[str, np.ndarray]:
        """Vectorized dirty/clean price, Macaulay/Modified duration, convexity, and DV01."""
        y = np.asarray(ytms, dtype=np.float64)[:, None]  # (N, 1)
        f = self.freqs[:, None]
        base = 1.0 + y / f
        ln_base = np.log(base)

        dfs = np.where(self.cf_mask, np.exp(-f * self.cf_times * ln_base), 0.0)
        pvs = self.cf_amounts * dfs
        dirty = np.sum(pvs, axis=1)
        clean = dirty - self.accrued

        d1 = np.sum(self.cf_times * pvs, axis=1)
        d2 = np.sum(self.cf_times * (self.cf_times + 1.0 / f) * pvs, axis=1)

        base_1d = base[:, 0]
        safe_dirty = np.where(dirty > 0.0, dirty, 1.0)
        mac_dur = np.where(dirty > 0.0, d1 / safe_dirty, 0.0)
        mod_dur = mac_dur / base_1d
        convexity = np.where(dirty > 0.0, d2 / (safe_dirty * base_1d * base_1d), 0.0)
        dv01 = dirty * mod_dur * 1e-4

        return {
            "clean_price": clean,
            "dirty_price": dirty,
            "accrued_interest": self.accrued,
            "macaulay_duration": mac_dur,
            "modified_duration": mod_dur,
            "convexity": convexity,
            "dv01": dv01,
        }

    def price_yield_scenarios(self, yield_grid: np.ndarray) -> np.ndarray:
        """Evaluate (N, K) dirty price matrix across K parallel yield scenarios in one pass."""
        # yield_grid: (K,) -> broadcast (N, K, M) or loop over K when K is small
        y = np.asarray(yield_grid, dtype=np.float64)[None, :, None]  # (1, K, 1)
        f = self.freqs[:, None, None]                                # (N, 1, 1)
        base = 1.0 + y / f
        ln_base = np.log(base)
        t = self.cf_times[:, None, :]                                # (N, 1, M)
        amt = self.cf_amounts[:, None, :]                            # (N, 1, M)
        mask = self.cf_mask[:, None, :]
        dfs = np.where(mask, np.exp(-f * t * ln_base), 0.0)
        return np.sum(amt * dfs, axis=2)                             # (N, K)

    def price_curve_batch(self, curve: YieldCurve, z_spread_bps: float | np.ndarray = 0.0) -> np.ndarray:
        """Vectorized dirty prices against a YieldCurve with optional per-bond Z-spreads (bps)."""
        spread = np.asarray(z_spread_bps, dtype=np.float64) / 10_000.0
        if spread.ndim == 0:
            spread = np.full(self.n_bonds, float(spread), dtype=np.float64)
        dfs_curve = curve.discount_factor(self.cf_times)
        dfs_spread = np.exp(-spread[:, None] * self.cf_times)
        pvs = np.where(self.cf_mask, self.cf_amounts * dfs_curve * dfs_spread, 0.0)
        return np.sum(pvs, axis=1)

    def solve_ytm_batch(self, target_dirty_prices: np.ndarray, tol: float = 1e-12) -> np.ndarray:
        """Vectorized safeguarded Newton-Raphson solver for YTM across N bonds simultaneously."""
        targets = np.asarray(target_dirty_prices, dtype=np.float64)
        f = self.freqs
        low = -f + 0.005
        high = np.full(self.n_bonds, 2.5, dtype=np.float64)
        y = np.clip(self.init_ytms.copy(), low + 1e-4, high - 1e-4)

        for _ in range(50):
            base = (1.0 + y / f)[:, None]
            ln_b = np.log(base)
            dfs = np.where(self.cf_mask, np.exp(-f[:, None] * self.cf_times * ln_b), 0.0)
            pvs = self.cf_amounts * dfs
            val = np.sum(pvs, axis=1) - targets
            deriv = -np.sum(self.cf_times * pvs, axis=1) / base[:, 0]

            active = np.abs(val) > tol
            if not np.any(active):
                break

            low = np.where(active & (val > 0.0), y, low)
            high = np.where(active & (val < 0.0), y, high)

            step_ok = active & (np.abs(deriv) > 1e-18)
            y_newton = np.where(step_ok, y - val / np.where(step_ok, deriv, 1.0), 0.5 * (low + high))
            in_bracket = (y_newton > low) & (y_newton < high)
            y = np.where(active, np.where(in_bracket, y_newton, 0.5 * (low + high)), y)

        return y

    def solve_z_spread_batch(self, curve: YieldCurve, target_dirty_prices: np.ndarray, tol: float = 1e-12) -> np.ndarray:
        """Solve Z-spread in basis points for N bonds simultaneously."""
        targets = np.asarray(target_dirty_prices, dtype=np.float64)
        dfs_curve = curve.discount_factor(self.cf_times)
        low = np.full(self.n_bonds, -0.20, dtype=np.float64)
        high = np.full(self.n_bonds, 2.0, dtype=np.float64)
        s = np.zeros(self.n_bonds, dtype=np.float64)

        for _ in range(50):
            dfs_s = np.exp(-s[:, None] * self.cf_times)
            pvs = np.where(self.cf_mask, self.cf_amounts * dfs_curve * dfs_s, 0.0)
            val = np.sum(pvs, axis=1) - targets
            deriv = -np.sum(self.cf_times * pvs, axis=1)
            active = np.abs(val) > tol
            if not np.any(active):
                break
            low = np.where(active & (val > 0.0), s, low)
            high = np.where(active & (val < 0.0), s, high)
            y_new = np.where(np.abs(deriv) > 1e-18, s - val / np.where(np.abs(deriv) > 1e-18, deriv, 1.0), 0.5 * (low + high))
            in_b = (y_new > low) & (y_new < high)
            s = np.where(active, np.where(in_b, y_new, 0.5 * (low + high)), s)

        return s * 10_000.0

    def key_rate_durations(
        self,
        curve: YieldCurve,
        z_spread_bps: float | np.ndarray = 0.0,
        key_tenors: Optional[np.ndarray] = None,
        bump_bps: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute Key-Rate Durations (N, K_tenors) via symmetric +/- bump_bps tent shocks."""
        if key_tenors is None:
            key_tenors = np.array([0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0], dtype=np.float64)

        base_prices = self.price_curve_batch(curve, z_spread_bps=z_spread_bps)
        krds = np.zeros((self.n_bonds, len(key_tenors)), dtype=np.float64)
        dy = 2.0 * (bump_bps / 10_000.0)

        for idx in range(len(key_tenors)):
            c_up = curve.key_rate_shifted(key_tenors, idx, bump_bps=+bump_bps)
            c_dn = curve.key_rate_shifted(key_tenors, idx, bump_bps=-bump_bps)
            p_up = self.price_curve_batch(c_up, z_spread_bps=z_spread_bps)
            p_dn = self.price_curve_batch(c_dn, z_spread_bps=z_spread_bps)
            safe_denom = np.where(base_prices > 0.0, base_prices * dy, 1.0)
            krds[:, idx] = np.where(base_prices > 0.0, (p_dn - p_up) / safe_denom, 0.0)

        return key_tenors, krds
