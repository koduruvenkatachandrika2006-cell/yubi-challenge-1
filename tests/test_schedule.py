"""Automated tests for cash-flow schedules, stubs, rolling, and ex-dividend logic."""

from datetime import date
from decimal import Decimal

from yubi_bond_engine.calendar import BusinessCalendar
from yubi_bond_engine.models import (
    AmortizationStep,
    BondTermSheet,
    BusinessDayConvention,
    CouponType,
    DayCountConvention,
    Frequency,
    HolidayCalendarName,
    StepUpRate,
    StubConvention,
)
from yubi_bond_engine.pricer import BondPricer
from yubi_bond_engine.schedule import generate_schedule


def test_principal_conservation_equal_and_custom_amortization() -> None:
    bond_equal = BondTermSheet(
        bond_id="AMORT-EQ",
        issuer="Test",
        face_value=Decimal("1000"),
        issue_date=date(2025, 1, 1),
        maturity_date=date(2028, 1, 1),
        coupon_type=CouponType.AMORTIZING,
        coupon_rate=Decimal("0.08"),
        frequency=Frequency.QUARTERLY,
    )
    sched = generate_schedule(bond_equal)
    assert sum((cf.principal_amount for cf in sched), Decimal("0")) == Decimal("1000")
    # Remaining notional strictly decreases
    notionals = [cf.notional_remaining for cf in sched]
    assert all(notionals[i] > notionals[i + 1] for i in range(len(notionals) - 1))

    bond_custom = BondTermSheet(
        bond_id="AMORT-CUSTOM",
        issuer="Test",
        face_value=Decimal("100"),
        issue_date=date(2025, 1, 15),
        maturity_date=date(2027, 1, 15),
        coupon_type=CouponType.AMORTIZING,
        coupon_rate=Decimal("0.07"),
        frequency=Frequency.ANNUAL,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        calendar=HolidayCalendarName.NONE,
        amortization_schedule=[
            AmortizationStep(payment_date=date(2026, 1, 15), redemption_pct=Decimal("0.40")),
            AmortizationStep(payment_date=date(2027, 1, 15), redemption_pct=Decimal("0.60")),
        ],
    )
    sched_c = generate_schedule(bond_custom)
    assert sched_c[0].principal_amount == Decimal("40")
    assert sched_c[1].principal_amount == Decimal("60")


def test_step_up_coupon_transitions() -> None:
    bond = BondTermSheet(
        bond_id="STEP-1",
        issuer="Test",
        issue_date=date(2025, 1, 1),
        maturity_date=date(2028, 1, 1),
        coupon_type=CouponType.STEP_UP,
        coupon_rate=Decimal("0.06"),
        frequency=Frequency.ANNUAL,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        calendar=HolidayCalendarName.NONE,
        step_up_schedule=[
            StepUpRate(effective_date=date(2026, 1, 1), coupon_rate=Decimal("0.075")),
            StepUpRate(effective_date=date(2027, 1, 1), coupon_rate=Decimal("0.09")),
        ],
    )
    sched = generate_schedule(bond)
    assert [cf.coupon_rate for cf in sched] == [Decimal("0.06"), Decimal("0.075"), Decimal("0.09")]


def test_stub_conventions_short_and_long() -> None:
    base = dict(
        bond_id="STUB",
        issuer="Test",
        issue_date=date(2025, 4, 15),
        maturity_date=date(2027, 1, 15),
        coupon_type=CouponType.FIXED,
        coupon_rate=Decimal("0.08"),
        frequency=Frequency.SEMI_ANNUAL,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        calendar=HolidayCalendarName.NONE,
    )
    short_first = generate_schedule(BondTermSheet(**base, stub_convention=StubConvention.SHORT_FIRST))
    long_first = generate_schedule(BondTermSheet(**base, stub_convention=StubConvention.LONG_FIRST))
    assert len(short_first) == 4  # 3m stub + 3x6m
    assert len(long_first) == 3   # 9m merged stub + 2x6m


def test_modified_following_month_boundary_and_ex_dividend() -> None:
    cal = BusinessCalendar(HolidayCalendarName.WEEKEND_ONLY)
    # 2026-10-31 is Saturday; FOLLOWING would cross into Nov, so MODIFIED_FOLLOWING rolls to Oct 30
    assert cal.adjust(date(2026, 10, 31), BusinessDayConvention.MODIFIED_FOLLOWING) == date(2026, 10, 30)

    bond = BondTermSheet(
        bond_id="EXDIV",
        issuer="Test",
        face_value=Decimal("100"),
        issue_date=date(2025, 1, 15),
        maturity_date=date(2028, 1, 15),
        coupon_rate=Decimal("0.08"),
        frequency=Frequency.ANNUAL,
        day_count=DayCountConvention.ACT_365F,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        calendar=HolidayCalendarName.NONE,
        ex_dividend_days=5,
    )
    # 3 days before 2026-01-15 coupon -> inside ex-dividend window -> negative accrued interest
    sched = generate_schedule(bond, settlement_date=date(2026, 1, 12))
    ai, _, is_ex = BondPricer.accrued_interest(bond, sched, date(2026, 1, 12))
    assert is_ex is True
    assert ai < Decimal("0")


def test_unadjusted_accrual_vs_rolled_payment_and_movable_holidays() -> None:
    # 2026-12-12 is Saturday -> payment rolls to Monday 2026-12-14, but contractual accrual ends 2026-12-12
    bond = BondTermSheet(
        bond_id="UNADJ-ACC",
        issuer="Test",
        face_value=Decimal("100"),
        issue_date=date(2024, 12, 12),
        maturity_date=date(2027, 12, 12),
        coupon_rate=Decimal("0.08"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        calendar=HolidayCalendarName.IN_MUMBAI,
    )
    sched = generate_schedule(bond)
    dec_2026 = next(cf for cf in sched if cf.accrual_end == date(2026, 12, 12))
    assert dec_2026.payment_date == date(2026, 12, 14)
    assert dec_2026.day_count_fraction == Decimal("0.5")

    # Movable US_NYSE Thanksgiving (4th Thursday of Nov 2026 -> Nov 26) & TARGET Good Friday (2026-04-03)
    nyse = BusinessCalendar(HolidayCalendarName.US_NYSE)
    target = BusinessCalendar(HolidayCalendarName.TARGET)
    assert nyse.is_business_day(date(2026, 11, 26)) is False
    assert target.is_business_day(date(2026, 4, 3)) is False
    assert target.is_business_day(date(2026, 4, 6)) is False  # Easter Monday
