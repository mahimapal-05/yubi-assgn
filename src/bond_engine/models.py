"""Domain models and strict validation schemas for bond term sheets, curves, and elasticity."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, model_validator


class DayCountConvention(str, Enum):
    ACT_ACT_ICMA = "ACT/ACT_ICMA"
    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    THIRTY_360_US = "30/360_US"
    THIRTY_E_360 = "30E/360"
    THIRTY_E_360_ISDA = "30E/360_ISDA"
    BUS_252 = "BUS/252"


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"


class StubType(str, Enum):
    SHORT_FRONT = "SHORT_FRONT"
    LONG_FRONT = "LONG_FRONT"
    SHORT_BACK = "SHORT_BACK"
    LONG_BACK = "LONG_BACK"


class BondType(str, Enum):
    FIXED = "FIXED"
    ZERO_COUPON = "ZERO_COUPON"
    FLOATING = "FLOATING"
    STEP_UP = "STEP_UP"
    AMORTIZING = "AMORTIZING"


class OptionType(str, Enum):
    CALL = "CALL"
    PUT = "PUT"


class InterpolationMethod(str, Enum):
    LOG_LINEAR_DF = "LOG_LINEAR_DF"
    MONOTONE_CONVEX = "MONOTONE_CONVEX"
    CUBIC_SPLINE = "CUBIC_SPLINE"
    NELSON_SIEGEL_SVENSSON = "NELSON_SIEGEL_SVENSSON"


class AuctionFormat(str, Enum):
    UNIFORM_PRICE = "UNIFORM_PRICE"
    DISCRIMINATORY = "DISCRIMINATORY"


class CouponStep(BaseModel):
    """Scheduled coupon rate change effective on or after effective_date."""

    effective_date: date
    coupon_rate: Decimal = Field(..., ge=Decimal("-0.05"), le=Decimal("1.0"))


class AmortizationEntry(BaseModel):
    """Scheduled principal redemption as a fraction of initial face value."""

    payment_date: date
    principal_pct: Decimal = Field(..., gt=Decimal("0"), le=Decimal("1"))


class EmbeddedOption(BaseModel):
    """Call or put exercise schedule entry with clean strike price per 100 face."""

    option_type: OptionType
    exercise_date: date
    strike_price: Decimal = Field(..., gt=Decimal("0"))


class BondTermSheet(BaseModel):
    """Complete fixed-income instrument specification supporting complex conventions."""

    isin: str
    issuer: str = "Yubi Corporate"
    bond_type: BondType = BondType.FIXED
    currency: str = "INR"
    face_value: Decimal = Field(default=Decimal("100"), gt=Decimal("0"))
    issue_date: date
    dated_date: Optional[date] = None
    maturity_date: date
    coupon_rate: Decimal = Field(default=Decimal("0"), ge=Decimal("-0.05"), le=Decimal("1.0"))
    frequency: int = Field(default=2)
    day_count: DayCountConvention = DayCountConvention.ACT_ACT_ICMA
    business_day_convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    calendar_name: str = "IN_MUMBAI"
    end_of_month: bool = True
    stub_type: StubType = StubType.SHORT_FRONT
    first_coupon_date: Optional[date] = None
    penultimate_coupon_date: Optional[date] = None
    settlement_days: int = Field(default=1, ge=0, le=10)
    ex_coupon_days: int = Field(default=0, ge=0, le=30)
    spread_bps: Decimal = Field(default=Decimal("0"))
    cap_rate: Optional[Decimal] = None
    floor_rate: Optional[Decimal] = None
    step_schedule: list[CouponStep] = Field(default_factory=list)
    amortization_schedule: list[AmortizationEntry] = Field(default_factory=list)
    embedded_options: list[EmbeddedOption] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_term_sheet(self) -> "BondTermSheet":
        if self.dated_date is None:
            self.dated_date = self.issue_date
        if self.maturity_date <= self.dated_date:
            raise ValueError("maturity_date must be strictly after dated_date")
        if self.frequency not in (0, 1, 2, 4, 12):
            raise ValueError("frequency must be one of 0, 1, 2, 4, 12")
        if self.bond_type == BondType.ZERO_COUPON and self.frequency != 0:
            raise ValueError("ZERO_COUPON bonds must use frequency=0")
        if self.bond_type != BondType.ZERO_COUPON and self.frequency == 0:
            raise ValueError("Coupon-bearing bonds must use frequency in {1, 2, 4, 12}")
        if self.cap_rate is not None and self.floor_rate is not None and self.cap_rate < self.floor_rate:
            raise ValueError("cap_rate cannot be less than floor_rate")
        if self.amortization_schedule:
            total_pct = sum(item.principal_pct for item in self.amortization_schedule)
            if total_pct > Decimal("1.0000001"):
                raise ValueError("Sum of amortization principal_pct cannot exceed 1.0")
        return self


class YieldCurvePoint(BaseModel):
    """Single tenor/rate observation on a yield or par curve."""

    tenor_years: float = Field(..., gt=0.0, le=100.0)
    rate: float = Field(..., ge=-0.10, le=1.0)
    instrument_type: str = Field(default="ZERO", pattern="^(ZERO|PAR|DEPOSIT)$")


class MarketCurveSpec(BaseModel):
    """Market curve definition including optional NSS parameters or discrete quotes."""

    curve_id: str
    as_of_date: date
    interpolation: InterpolationMethod = InterpolationMethod.MONOTONE_CONVEX
    compounding_freq: int = Field(default=0, ge=0, le=12)  # 0 = continuous
    points: list[YieldCurvePoint] = Field(default_factory=list)
    nss_params: Optional[dict[str, float]] = None
    short_rate_vol: float = Field(default=0.012, ge=0.0, le=0.5)


class CashFlow(BaseModel):
    """Single deterministic cash flow generated from a bond term sheet."""

    period_index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    ref_start: date
    ref_end: date
    accrual_fraction: Decimal
    coupon_rate: Decimal
    notional_outstanding: Decimal
    coupon_amount: Decimal
    principal_amount: Decimal
    total_amount: Decimal
    is_ex_coupon: bool = False


class ValuationResult(BaseModel):
    """Complete deterministic valuation and risk output for a bond."""

    isin: str
    settlement_date: date
    clean_price: Decimal
    dirty_price: Decimal
    accrued_interest: Decimal
    ytm: Decimal
    ytw: Optional[Decimal] = None
    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal
    z_spread_bps: Optional[Decimal] = None
    oas_bps: Optional[Decimal] = None
    option_adjusted_price: Optional[Decimal] = None
    key_rate_durations: dict[str, float] = Field(default_factory=dict)
    cash_flows_count: int


class DemandBid(BaseModel):
    """Investor bid in a primary issuance book or secondary depth ladder."""

    bidder_id: str
    limit_yield: Optional[float] = None
    limit_price: Optional[float] = None
    quantity_notional: float = Field(..., gt=0.0)

    @model_validator(mode="after")
    def _validate_limit(self) -> "DemandBid":
        if self.limit_yield is None and self.limit_price is None:
            raise ValueError("DemandBid must specify limit_yield or limit_price")
        return self


class ElasticitySpec(BaseModel):
    """Configuration for order-book demand curve fitting and auction clearing."""

    isin: str
    issue_size_notional: float = Field(..., gt=0.0)
    auction_format: AuctionFormat = AuctionFormat.UNIFORM_PRICE
    reserve_price: float = Field(..., gt=0.0)
    bids: list[DemandBid] = Field(default_factory=list)
    parametric_alpha: Optional[float] = None  # Q(P) = A * exp(-beta * (P - P_ref)) or CES
    parametric_beta: Optional[float] = None
    reference_price: Optional[float] = None


class ElasticityResult(BaseModel):
    """Output of price elasticity analysis and market-clearing optimization."""

    isin: str
    clearing_price: float
    clearing_yield: float
    total_demand_at_clearing: float
    allocated_notional: float
    bid_to_cover: float
    point_price_elasticity: float
    yield_elasticity: float
    arc_elasticity_band: float
    marginal_price_impact_per_100cr: float
    issuer_proceeds: float
    revenue_maximizing_price: float
    revenue_maximizing_yield: float
    max_issuer_proceeds: float
