"""Strict domain models and financial term-sheet schemas."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, Context, ROUND_HALF_EVEN
from enum import Enum
from types import MappingProxyType
from typing import Annotated, Mapping, Optional

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    model_validator,
)

# 34-digit IEEE-754 decimal128 precision context for deterministic financial math
DECIMAL_CTX = Context(prec=34, rounding=ROUND_HALF_EVEN)
ZERO = Decimal("0")
ONE = Decimal("1")
HUNDRED = Decimal("100")


def _freeze_key_rate_map(value: object) -> Mapping[str, Decimal]:
    if isinstance(value, MappingProxyType):
        return value
    if isinstance(value, Mapping):
        return MappingProxyType({str(k): v if isinstance(v, Decimal) else Decimal(str(v)) for k, v in value.items()})
    raise TypeError("key_rate_dv01 must be a mapping")


ImmutableKeyRateMap = Annotated[
    Mapping[str, Decimal],
    AfterValidator(_freeze_key_rate_map),
    PlainSerializer(lambda m: dict(m), return_type=dict[str, Decimal]),
]


class FrozenModel(BaseModel):
    """Immutable base model guaranteeing thread-safe deterministic value semantics."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)


class DayCountConvention(str, Enum):
    """Supported institutional day-count conventions."""

    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"
    THIRTY_360_US = "30/360 US"
    THIRTY_E_360 = "30E/360"


class BusinessDayConvention(str, Enum):
    """Business day adjustment rules for non-business coupon/maturity dates."""

    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"


class HolidayCalendarName(str, Enum):
    """Built-in market holiday calendars."""

    NONE = "NONE"
    WEEKEND_ONLY = "WEEKEND_ONLY"
    IN_MUMBAI = "IN_MUMBAI"
    US_NYSE = "US_NYSE"
    TARGET = "TARGET"


class Frequency(int, Enum):
    """Annual coupon payment frequencies."""

    ZERO = 0
    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12


class CouponType(str, Enum):
    """Bond coupon structure types."""

    FIXED = "FIXED"
    ZERO_COUPON = "ZERO_COUPON"
    STEP_UP = "STEP_UP"
    AMORTIZING = "AMORTIZING"


class StubConvention(str, Enum):
    """Schedule generation and odd-stub handling rules."""

    SHORT_FIRST = "SHORT_FIRST"
    LONG_FIRST = "LONG_FIRST"
    SHORT_LAST = "SHORT_LAST"
    LONG_LAST = "LONG_LAST"


class StepUpRate(FrozenModel):
    """Effective coupon rate starting on a given date."""

    effective_date: date
    coupon_rate: Decimal = Field(..., ge=Decimal("-0.5"), le=Decimal("2.0"))


class AmortizationStep(FrozenModel):
    """Principal redemption fraction (percentage of original face value) on a payment date."""

    payment_date: date
    redemption_pct: Decimal = Field(..., gt=ZERO, le=ONE)


class BondTermSheet(FrozenModel):
    """Complete fixed-income instrument specification."""

    bond_id: str = Field(..., min_length=1, max_length=64)
    issuer: str = Field(..., min_length=1, max_length=128)
    currency: str = Field(default="INR", min_length=3, max_length=3)
    face_value: Decimal = Field(default=HUNDRED, gt=ZERO)
    issue_date: date
    maturity_date: date
    coupon_type: CouponType = CouponType.FIXED
    coupon_rate: Decimal = Field(default=ZERO, ge=Decimal("-0.5"), le=Decimal("2.0"))
    frequency: Frequency = Frequency.SEMI_ANNUAL
    day_count: DayCountConvention = DayCountConvention.ACT_ACT_ICMA
    business_day_convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    calendar: HolidayCalendarName = HolidayCalendarName.IN_MUMBAI
    stub_convention: StubConvention = StubConvention.SHORT_FIRST
    end_of_month: bool = True
    adjust_accrual_dates: bool = False
    ex_dividend_days: int = Field(default=0, ge=0, le=30)
    step_up_schedule: tuple[StepUpRate, ...] = ()
    amortization_schedule: tuple[AmortizationStep, ...] = ()

    @model_validator(mode="after")
    def validate_term_sheet(self) -> "BondTermSheet":
        if self.maturity_date <= self.issue_date:
            raise ValueError("maturity_date must be strictly after issue_date")
        if self.coupon_type == CouponType.ZERO_COUPON:
            if self.coupon_rate != ZERO:
                raise ValueError("ZERO_COUPON bonds must have coupon_rate == 0")
        elif self.frequency == Frequency.ZERO:
            raise ValueError("Non-zero-coupon bonds must have frequency > 0")

        if self.coupon_type == CouponType.STEP_UP and not self.step_up_schedule:
            raise ValueError("STEP_UP bonds require a non-empty step_up_schedule")

        if self.coupon_type == CouponType.AMORTIZING and self.amortization_schedule:
            total_pct = sum((s.redemption_pct for s in self.amortization_schedule), ZERO)
            if abs(total_pct - ONE) > Decimal("1e-9"):
                raise ValueError(
                    f"Amortization redemption_pct values must sum to 1.0, got {total_pct}"
                )
        return self


class CashFlow(FrozenModel):
    """Single deterministic cash-flow event on a bond schedule."""

    period_index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    notional_remaining: Decimal
    coupon_rate: Decimal
    day_count_fraction: Decimal
    coupon_amount: Decimal
    principal_amount: Decimal
    total_amount: Decimal
    is_ex_dividend: bool = False


class YieldCurvePoint(FrozenModel):
    """Zero-coupon / spot rate node in years."""

    tenor_years: Decimal = Field(..., gt=ZERO, le=Decimal("150"))
    zero_rate: Decimal = Field(..., ge=Decimal("-0.20"), le=Decimal("2.0"))


class MarketSnapshot(FrozenModel):
    """Point-in-time market data environment for pricing."""

    settlement_date: date
    quote_yield: Optional[Decimal] = Field(default=None, ge=Decimal("-0.5"), le=Decimal("5.0"))
    quote_clean_price: Optional[Decimal] = Field(default=None, gt=ZERO)
    zero_curve: tuple[YieldCurvePoint, ...] = ()
    extra_holidays: tuple[date, ...] = ()

    @model_validator(mode="after")
    def validate_curve_strictly_increasing(self) -> "MarketSnapshot":
        tenors = [pt.tenor_years for pt in self.zero_curve]
        if any(tenors[i] >= tenors[i + 1] for i in range(len(tenors) - 1)):
            raise ValueError("zero_curve tenors must be strictly increasing")
        return self


class PricingResult(FrozenModel):
    """Deterministic pricing and risk sensitivity output."""

    bond_id: str
    settlement_date: date
    ytm: Decimal
    clean_price: Decimal
    dirty_price: Decimal
    accrued_interest: Decimal
    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal
    z_spread_bps: Optional[Decimal] = None
    key_rate_dv01: ImmutableKeyRateMap = Field(default_factory=lambda: MappingProxyType({}))
    cash_flows_remaining: int
    next_coupon_date: Optional[date] = None
    is_ex_dividend: bool = False
    solver_iterations: int = 0


class DemandCurveModel(str, Enum):
    """Microeconomic institutional demand parameterization."""

    ISOELASTIC = "ISOELASTIC"
    LOGISTIC = "LOGISTIC"


class DemandCurveSpec(FrozenModel):
    """Investor demand curve parameters for primary issuance / order-book clearing."""

    model: DemandCurveModel
    supply_target: Decimal = Field(..., gt=ZERO)
    reference_price: Decimal = Field(default=HUNDRED, gt=ZERO)
    # Isoelastic parameters: Q(P) = base_demand * (P / reference_price) ** price_elasticity
    base_demand: Optional[Decimal] = Field(default=None, gt=ZERO)
    price_elasticity: Optional[Decimal] = Field(default=None, lt=ZERO)
    # Logistic parameters: Q(P) = max_demand / (1 + exp(slope * (P - reservation_price)))
    max_demand: Optional[Decimal] = Field(default=None, gt=ZERO)
    reservation_price: Optional[Decimal] = Field(default=None, gt=ZERO)
    logistic_slope: Optional[Decimal] = Field(default=None, gt=ZERO)

    @model_validator(mode="after")
    def validate_model_params(self) -> "DemandCurveSpec":
        if self.model == DemandCurveModel.ISOELASTIC:
            if self.base_demand is None or self.price_elasticity is None:
                raise ValueError("ISOELASTIC requires base_demand and price_elasticity")
        elif self.model == DemandCurveModel.LOGISTIC:
            if (
                self.max_demand is None
                or self.reservation_price is None
                or self.logistic_slope is None
            ):
                raise ValueError(
                    "LOGISTIC requires max_demand, reservation_price, and logistic_slope"
                )
        return self


class ElasticityPoint(FrozenModel):
    """Demand, elasticity, and clearing analytics at a candidate clean price / yield."""

    clean_price: Decimal
    ytm: Decimal
    demand_quantity: Decimal
    oversubscription_ratio: Decimal
    point_price_elasticity: Decimal
    yield_elasticity: Decimal
    expected_proceeds: Decimal
