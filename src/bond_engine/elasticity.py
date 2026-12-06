"""Price elasticity of demand, order-book demand modeling, and auction clearing engine."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Optional

import numpy as np
from scipy.optimize import minimize_scalar

from .exact_pricer import price_from_ytm_exact, solve_ytm_exact
from .models import AuctionFormat, BondTermSheet, ElasticityResult, ElasticitySpec


def _resolve_bid_prices(
    spec: ElasticitySpec,
    term_sheet: BondTermSheet,
    settlement_date: date,
) -> list[tuple[str, float, float]]:
    """Return sorted [(bidder_id, limit_price, quantity)] descending by limit_price."""
    resolved: list[tuple[str, float, float]] = []
    for bid in spec.bids:
        if bid.limit_price is not None:
            p = float(bid.limit_price)
        else:
            assert bid.limit_yield is not None
            metrics = price_from_ytm_exact(
                term_sheet, settlement_date, Decimal(str(bid.limit_yield))
            )
            p = float(metrics["clean_price"])
        resolved.append((bid.bidder_id, p, float(bid.quantity_notional)))

    # Deterministic tie-breaking by bidder_id after price
    resolved.sort(key=lambda row: (-row[1], row[0]))
    return resolved


def _fit_exponential_demand(
    prices: np.ndarray,
    cum_quantities: np.ndarray,
    p_ref: float,
) -> tuple[float, float]:
    """Fit Q(P) = A * exp(-beta * (P - P_ref)) with beta >= 1e-6 via log-linear OLS."""
    valid = cum_quantities > 0.0
    p_v = prices[valid]
    q_v = cum_quantities[valid]
    if len(p_v) < 2 or np.ptp(p_v) < 1e-9:
        return float(np.max(cum_quantities) if len(cum_quantities) else 100.0), 0.05

    x = p_v - p_ref
    y = np.log(q_v)
    # Closed-form OLS slope: y = ln(A) - beta * x
    x_mean = np.mean(x)
    y_mean = np.mean(y)
    denom = float(np.sum((x - x_mean) ** 2))
    slope = float(np.sum((x - x_mean) * (y - y_mean)) / denom) if denom > 1e-12 else -0.05
    beta = max(1e-4, -slope)  # Enforce downward-sloping demand law
    ln_a = y_mean + beta * x_mean
    return float(np.exp(ln_a)), float(beta)


def analyze_demand_elasticity(
    spec: ElasticitySpec,
    term_sheet: BondTermSheet,
    settlement_date: date,
) -> ElasticityResult:
    """Clear the primary/secondary demand book and compute exact point, arc, and yield elasticities."""
    resolved = _resolve_bid_prices(spec, term_sheet, settlement_date)
    eligible = [b for b in resolved if b[1] >= spec.reserve_price]
    total_eligible_demand = sum(b[2] for b in eligible)

    # Clear auction deterministically across price levels
    allocations: list[tuple[str, float, float]] = []
    remaining = float(spec.issue_size_notional)
    clearing_price = float(spec.reserve_price)

    # Group eligible bids by exact limit_price to handle pro-rata tie allocation cleanly
    idx = 0
    while idx < len(eligible) and remaining > 1e-12:
        p_tick = eligible[idx][1]
        tick_bids = []
        while idx < len(eligible) and abs(eligible[idx][1] - p_tick) < 1e-12:
            tick_bids.append(eligible[idx])
            idx += 1

        tick_qty = sum(b[2] for b in tick_bids)
        if tick_qty <= remaining + 1e-12:
            for bid_id, p, q in tick_bids:
                allocations.append((bid_id, p, q))
            remaining -= tick_qty
            clearing_price = p_tick
        else:
            # Marginal tick: pro-rata allocation
            ratio = remaining / tick_qty
            for bid_id, p, q in tick_bids:
                allocations.append((bid_id, p, q * ratio))
            clearing_price = p_tick
            remaining = 0.0
            break

    allocated_notional = sum(a[2] for a in allocations)
    if allocated_notional == 0.0 and spec.parametric_alpha is None:
        clearing_price = float(spec.reserve_price)

    if spec.auction_format == AuctionFormat.UNIFORM_PRICE:
        issuer_proceeds = allocated_notional * (clearing_price / 100.0)
    else:
        issuer_proceeds = sum(q * (p / 100.0) for _, p, q in allocations)

    # Build empirical cumulative demand schedule Q(P) across unique price ticks
    if resolved:
        unique_prices = np.array(sorted({b[1] for b in resolved}), dtype=np.float64)
        cum_q = np.array([sum(b[2] for b in resolved if b[1] >= p) for p in unique_prices], dtype=np.float64)
        p_ref = float(spec.reference_price if spec.reference_price is not None else clearing_price)
        if spec.parametric_alpha is not None and spec.parametric_beta is not None:
            alpha = float(spec.parametric_alpha)
            beta = float(spec.parametric_beta)
        else:
            alpha, beta = _fit_exponential_demand(unique_prices, cum_q, p_ref)
    else:
        p_ref = float(spec.reference_price if spec.reference_price is not None else spec.reserve_price)
        alpha = float(spec.parametric_alpha or spec.issue_size_notional)
        beta = float(spec.parametric_beta or 0.05)

    def q_smooth(p: float) -> float:
        return float(alpha * np.exp(-beta * (p - p_ref)))

    def dq_dp(p: float) -> float:
        return float(-beta * q_smooth(p))

    # Point Price Elasticity: E_d = (P / Q) * (dQ / dP) = -beta * P
    q_at_clear = max(q_smooth(clearing_price), 1e-9)
    point_elasticity = float((clearing_price / q_at_clear) * dq_dp(clearing_price))

    # Arc Elasticity across [P* - 0.25, P* + 0.25]
    dp = max(0.25, 0.0025 * clearing_price)
    p_lo, p_hi = max(1e-3, clearing_price - dp), clearing_price + dp
    q_lo, q_hi = q_smooth(p_lo), q_smooth(p_hi)
    arc_elasticity = float(((q_hi - q_lo) / (0.5 * (q_hi + q_lo))) / ((p_hi - p_lo) / (0.5 * (p_hi + p_lo))))

    # Convert clearing clean price to YTM and compute yield elasticity via dP/dy
    acc_res = price_from_ytm_exact(term_sheet, settlement_date, term_sheet.coupon_rate)
    accrued_f = float(acc_res["accrued_interest"])
    clearing_dirty = Decimal(str(clearing_price + accrued_f))
    clearing_ytm_dec = solve_ytm_exact(term_sheet, settlement_date, clearing_dirty)
    clearing_ytm = float(clearing_ytm_dec)
    risk_at_clear = price_from_ytm_exact(term_sheet, settlement_date, clearing_ytm_dec)
    dp_dy = -float(risk_at_clear["dirty_price"]) * float(risk_at_clear["modified_duration"])
    yield_elasticity = float((clearing_ytm / q_at_clear) * dq_dp(clearing_price) * dp_dy)

    # Marginal price impact per 100 notional units (Kyle's lambda = -1 / (dQ/dP))
    marginal_impact = float(100.0 / max(abs(dq_dp(clearing_price)), 1e-9))

    # Issuer Proceeds Maximization under smooth demand curve capped by issue_size
    p_search_hi = max(clearing_price * 1.25, p_ref + 10.0)
    opt = minimize_scalar(
        lambda p: -min(q_smooth(p), spec.issue_size_notional) * (p / 100.0),
        bounds=(float(spec.reserve_price), p_search_hi),
        method="bounded",
    )
    rev_max_price = float(opt.x)
    max_proceeds = float(-opt.fun)
    rev_max_dirty = Decimal(str(rev_max_price + accrued_f))
    rev_max_ytm = float(solve_ytm_exact(term_sheet, settlement_date, rev_max_dirty))

    bid_to_cover = float(total_eligible_demand / spec.issue_size_notional)

    return ElasticityResult(
        isin=spec.isin,
        clearing_price=clearing_price,
        clearing_yield=clearing_ytm,
        total_demand_at_clearing=total_eligible_demand,
        allocated_notional=allocated_notional,
        bid_to_cover=bid_to_cover,
        point_price_elasticity=point_elasticity,
        yield_elasticity=yield_elasticity,
        arc_elasticity_band=arc_elasticity,
        marginal_price_impact_per_100cr=marginal_impact,
        issuer_proceeds=issuer_proceeds,
        revenue_maximizing_price=rev_max_price,
        revenue_maximizing_yield=rev_max_ytm,
        max_issuer_proceeds=max_proceeds,
    )
