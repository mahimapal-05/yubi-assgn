"""Tests and invariants for price elasticity of demand and auction clearing."""

from datetime import date
from decimal import Decimal

from bond_engine.elasticity import analyze_demand_elasticity
from bond_engine.models import AuctionFormat, BondTermSheet, DayCountConvention, DemandBid, ElasticitySpec


def _sample_bond() -> BondTermSheet:
    return BondTermSheet(
        isin="ELAS_BOND",
        issue_date=date(2025, 6, 15),
        maturity_date=date(2032, 6, 15),
        coupon_rate=Decimal("0.075"),
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )


def test_auction_clearing_and_elasticity_sign_invariants() -> None:
    ts = _sample_bond()
    settle = date(2026, 6, 15)
    bids = [
        DemandBid(bidder_id="B1", limit_price=102.0, quantity_notional=300.0),
        DemandBid(bidder_id="B2", limit_price=101.0, quantity_notional=400.0),
        DemandBid(bidder_id="B3", limit_price=100.0, quantity_notional=500.0),
        DemandBid(bidder_id="B4", limit_price=99.0, quantity_notional=600.0),
        DemandBid(bidder_id="B5", limit_price=97.0, quantity_notional=500.0),  # Below reserve
    ]
    uniform_spec = ElasticitySpec(
        isin="ELAS_BOND",
        issue_size_notional=1000.0,
        auction_format=AuctionFormat.UNIFORM_PRICE,
        reserve_price=98.5,
        bids=bids,
    )
    discrim_spec = uniform_spec.model_copy(update={"auction_format": AuctionFormat.DISCRIMINATORY})

    u_res = analyze_demand_elasticity(uniform_spec, ts, settle)
    d_res = analyze_demand_elasticity(discrim_spec, ts, settle)

    # Supply cap & reserve invariants
    assert u_res.allocated_notional <= uniform_spec.issue_size_notional + 1e-9
    assert u_res.allocated_notional <= u_res.total_demand_at_clearing + 1e-9
    assert u_res.clearing_price >= uniform_spec.reserve_price
    assert abs(u_res.clearing_price - 100.0) < 1e-9

    # Law of demand: price elasticity negative, yield elasticity positive
    assert u_res.point_price_elasticity < 0.0
    assert u_res.arc_elasticity_band < 0.0
    assert u_res.yield_elasticity > 0.0

    # Discriminatory proceeds >= uniform proceeds for identical winning book
    assert d_res.issuer_proceeds >= u_res.issuer_proceeds - 1e-9
    assert u_res.max_issuer_proceeds >= 0.0
