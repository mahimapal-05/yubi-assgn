"""Yield curve bootstrapping, interpolation (Monotone Convex, Log-Linear DF, Cubic, NSS), and KRD bumps."""

from __future__ import annotations

from datetime import date
from typing import Iterable, Optional

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import brentq, least_squares

from .models import InterpolationMethod, MarketCurveSpec, YieldCurvePoint


def nss_zero_rate(
    t: np.ndarray | float,
    beta0: float,
    beta1: float,
    beta2: float,
    beta3: float,
    tau1: float,
    tau2: float,
) -> np.ndarray:
    """Evaluate Nelson-Siegel-Svensson continuous zero rate at tenor(s) t."""
    t_arr = np.asarray(t, dtype=np.float64)
    safe_t = np.maximum(t_arr, 1e-8)
    x1 = safe_t / max(tau1, 1e-4)
    x2 = safe_t / max(tau2, 1e-4)
    f1 = (1.0 - np.exp(-x1)) / x1
    f2 = f1 - np.exp(-x1)
    f3 = (1.0 - np.exp(-x2)) / x2 - np.exp(-x2)
    return beta0 + beta1 * f1 + beta2 * f2 + beta3 * f3


def fit_nss_parameters(tenors: np.ndarray, zero_rates: np.ndarray) -> dict[str, float]:
    """Fit Nelson-Siegel-Svensson parameters to observed zero rates via bounded least squares."""
    x0 = np.array([float(zero_rates[-1]), -0.01, 0.01, 0.01, 1.5, 5.0], dtype=np.float64)
    bounds = (
        np.array([-0.05, -0.30, -0.30, -0.30, 0.05, 0.05]),
        np.array([0.50, 0.30, 0.30, 0.30, 30.0, 50.0]),
    )

    def residuals(p: np.ndarray) -> np.ndarray:
        return nss_zero_rate(tenors, p[0], p[1], p[2], p[3], p[4], p[5]) - zero_rates

    res = least_squares(residuals, x0, bounds=bounds, method="trf", ftol=1e-12, xtol=1e-12)
    p = res.x
    return {
        "beta0": float(p[0]),
        "beta1": float(p[1]),
        "beta2": float(p[2]),
        "beta3": float(p[3]),
        "tau1": float(p[4]),
        "tau2": float(p[5]),
    }


def bootstrap_par_curve(points: Iterable[YieldCurvePoint], par_freq: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap continuous zero rates from mixed DEPOSIT, PAR, and ZERO market quotes."""
    sorted_pts = sorted(points, key=lambda p: p.tenor_years)
    if not sorted_pts:
        raise ValueError("Cannot bootstrap empty curve points")

    tenors: list[float] = []
    dfs: list[float] = []

    def interp_df_with_candidate(t_query: float, cand_t: float, cand_df: float) -> float:
        if t_query <= 0.0:
            return 1.0
        t_ext = np.concatenate([[0.0], np.asarray(tenors, dtype=np.float64), [cand_t]])
        l_ext = np.concatenate([[0.0], np.log(np.asarray(dfs, dtype=np.float64)), [np.log(cand_df)]])
        return float(np.exp(np.interp(t_query, t_ext, l_ext)))

    dt = 1.0 / par_freq
    for pt in sorted_pts:
        t = float(pt.tenor_years)
        r = float(pt.rate)
        if pt.instrument_type == "ZERO":
            df = float(np.exp(-r * t))
        elif pt.instrument_type == "DEPOSIT":
            df = 1.0 / (1.0 + r * t)
        elif pt.instrument_type == "PAR":
            # Par bond: sum_{k=1..m} (r/f) * DF(t_k) + DF(T) = 1
            coupon_times = []
            cur = t
            while cur > 1e-9:
                coupon_times.append(cur)
                cur -= dt
            coupon_times.sort()

            def par_residual(cand_df: float) -> float:
                pv = sum((r / par_freq) * interp_df_with_candidate(tk, t, cand_df) for tk in coupon_times)
                return pv + cand_df - 1.0

            df = float(brentq(par_residual, 1e-6, 1.5, xtol=1e-14, rtol=1e-14))
        else:
            raise ValueError(f"Unsupported instrument_type: {pt.instrument_type}")
        tenors.append(t)
        dfs.append(df)

    t_arr = np.asarray(tenors, dtype=np.float64)
    zero_rates = -np.log(np.asarray(dfs, dtype=np.float64)) / t_arr
    return t_arr, zero_rates


class YieldCurve:
    """Deterministic yield curve supporting vectorized discount factors, forwards, and KRD shocks."""

    def __init__(
        self,
        curve_id: str,
        as_of_date: date,
        tenors: np.ndarray,
        zero_rates: np.ndarray,
        interpolation: InterpolationMethod = InterpolationMethod.MONOTONE_CONVEX,
        nss_params: Optional[dict[str, float]] = None,
        short_rate_vol: float = 0.012,
    ) -> None:
        self.curve_id = curve_id
        self.as_of_date = as_of_date
        self.tenors = np.asarray(tenors, dtype=np.float64)
        self.zero_rates = np.asarray(zero_rates, dtype=np.float64)
        self.interpolation = interpolation
        self.nss_params = nss_params
        self.short_rate_vol = float(short_rate_vol)

        if self.interpolation == InterpolationMethod.NELSON_SIEGEL_SVENSSON:
            if self.nss_params is None:
                self.nss_params = fit_nss_parameters(self.tenors, self.zero_rates)
            self._interp = None
        else:
            # Build cumulative yield curve Y(t) = t * r(t) = -ln(DF(t)) anchored at (0, 0)
            t_ext = np.concatenate([[0.0], self.tenors])
            y_ext = np.concatenate([[0.0], self.tenors * self.zero_rates])
            if self.interpolation == InterpolationMethod.MONOTONE_CONVEX:
                self._interp = PchipInterpolator(t_ext, y_ext, extrapolate=True)
            elif self.interpolation == InterpolationMethod.CUBIC_SPLINE:
                self._interp = CubicSpline(t_ext, y_ext, bc_type="natural", extrapolate=True)
            elif self.interpolation == InterpolationMethod.LOG_LINEAR_DF:
                self._interp = None
                self._t_ext = t_ext
                self._y_ext = y_ext
            else:
                raise ValueError(f"Unsupported interpolation: {self.interpolation}")

    @classmethod
    def from_spec(cls, spec: MarketCurveSpec) -> "YieldCurve":
        if spec.interpolation == InterpolationMethod.NELSON_SIEGEL_SVENSSON and spec.nss_params:
            t_grid = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0])
            p = spec.nss_params
            z_grid = nss_zero_rate(
                t_grid,
                p["beta0"],
                p["beta1"],
                p["beta2"],
                p.get("beta3", 0.0),
                p["tau1"],
                p.get("tau2", 5.0),
            )
            return cls(
                curve_id=spec.curve_id,
                as_of_date=spec.as_of_date,
                tenors=t_grid,
                zero_rates=z_grid,
                interpolation=spec.interpolation,
                nss_params=spec.nss_params,
                short_rate_vol=spec.short_rate_vol,
            )

        tenors, zeros = bootstrap_par_curve(spec.points)
        if spec.compounding_freq > 0 and all(pt.instrument_type == "ZERO" for pt in spec.points):
            f = float(spec.compounding_freq)
            raw = np.array([pt.rate for pt in sorted(spec.points, key=lambda p: p.tenor_years)])
            zeros = f * np.log(1.0 + raw / f)
        return cls(
            curve_id=spec.curve_id,
            as_of_date=spec.as_of_date,
            tenors=tenors,
            zero_rates=zeros,
            interpolation=spec.interpolation,
            nss_params=spec.nss_params,
            short_rate_vol=spec.short_rate_vol,
        )

    def zero_rate(self, t: np.ndarray | float) -> np.ndarray:
        """Return continuously compounded zero rate r(t) for scalar or array t."""
        t_arr = np.asarray(t, dtype=np.float64)
        scalar = t_arr.ndim == 0
        t_safe = np.maximum(t_arr, 1e-8)

        if self.interpolation == InterpolationMethod.NELSON_SIEGEL_SVENSSON:
            assert self.nss_params is not None
            p = self.nss_params
            r = nss_zero_rate(
                t_safe,
                p["beta0"],
                p["beta1"],
                p["beta2"],
                p.get("beta3", 0.0),
                p["tau1"],
                p.get("tau2", 5.0),
            )
        elif self.interpolation == InterpolationMethod.LOG_LINEAR_DF:
            # Flat extrapolation beyond last tenor using last zero rate slope
            y = np.interp(t_safe, self._t_ext, self._y_ext)
            beyond = t_safe > self._t_ext[-1]
            if np.any(beyond):
                y = np.where(beyond, t_safe * self.zero_rates[-1], y)
            r = y / t_safe
        else:
            assert self._interp is not None
            y = self._interp(t_safe)
            r = y / t_safe

        return np.asarray(r, dtype=np.float64) if not scalar else r.reshape(())

    def discount_factor(self, t: np.ndarray | float) -> np.ndarray:
        """Compute continuous discount factor exp(-r(t) * t), clamping DF(<=0)=1."""
        t_arr = np.asarray(t, dtype=np.float64)
        scalar = t_arr.ndim == 0
        r = self.zero_rate(np.maximum(t_arr, 0.0))
        df = np.where(t_arr <= 0.0, 1.0, np.exp(-r * np.maximum(t_arr, 0.0)))
        return df if not scalar else df.reshape(())

    def forward_rate(self, t1: float, t2: float) -> float:
        """Simply compounded forward rate over [t1, t2]."""
        if t2 <= t1:
            return float(self.zero_rate(max(t1, 1e-4)))
        df1 = float(self.discount_factor(t1))
        df2 = float(self.discount_factor(t2))
        return (df1 / df2 - 1.0) / (t2 - t1)

    def parallel_shifted(self, bump_bps: float) -> "YieldCurve":
        """Return a new YieldCurve shifted parallel by bump_bps basis points."""
        shift = bump_bps / 10_000.0
        new_nss = None
        if self.nss_params is not None:
            new_nss = dict(self.nss_params)
            new_nss["beta0"] = new_nss["beta0"] + shift
        return YieldCurve(
            curve_id=f"{self.curve_id}_shift_{bump_bps:+.2f}bp",
            as_of_date=self.as_of_date,
            tenors=self.tenors.copy(),
            zero_rates=self.zero_rates + shift,
            interpolation=self.interpolation,
            nss_params=new_nss,
            short_rate_vol=self.short_rate_vol,
        )

    def key_rate_shifted(self, key_tenors: np.ndarray, idx: int, bump_bps: float = 1.0) -> "YieldCurve":
        """Apply a triangular tent shock centered at key_tenors[idx] for KRD computation."""
        shift = bump_bps / 10_000.0
        eval_tenors = np.unique(np.concatenate([self.tenors, key_tenors]))
        base_zeros = self.zero_rate(eval_tenors)

        weights = np.zeros_like(eval_tenors)
        k_t = key_tenors[idx]
        left_t = key_tenors[idx - 1] if idx > 0 else 0.0
        right_t = key_tenors[idx + 1] if idx < len(key_tenors) - 1 else np.inf

        for j, t in enumerate(eval_tenors):
            if idx == 0 and t <= k_t:
                weights[j] = 1.0
            elif idx == len(key_tenors) - 1 and t >= k_t:
                weights[j] = 1.0
            elif left_t < t <= k_t:
                weights[j] = (t - left_t) / (k_t - left_t)
            elif k_t < t < right_t:
                weights[j] = (right_t - t) / (right_t - k_t)

        interp_mode = (
            InterpolationMethod.MONOTONE_CONVEX
            if self.interpolation == InterpolationMethod.NELSON_SIEGEL_SVENSSON
            else self.interpolation
        )
        return YieldCurve(
            curve_id=f"{self.curve_id}_krd_{k_t}y",
            as_of_date=self.as_of_date,
            tenors=eval_tenors,
            zero_rates=base_zeros + shift * weights,
            interpolation=interp_mode,
            short_rate_vol=self.short_rate_vol,
        )
