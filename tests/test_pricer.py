"""Automated accuracy and financial-math invariant tests for BondPricer."""

from datetime import date
from decimal import Decimal

from yubi_bond_engine.models import (
    BondTermSheet,
    BusinessDayConvention,
    CouponType,
    DayCountConvention,
    Frequency,
    HolidayCalendarName,
    MarketSnapshot,
    YieldCurvePoint,
)
from yubi_bond_engine.pricer import BondPricer


def test_par_bond_exact_clean_price_on_coupon_date() -> None:
    bond = BondTermSheet(
        bond_id="PAR-BOND",
        issuer="Test",
        face_value=Decimal("100"),
        issue_date=date(2024, 6, 15),
        maturity_date=date(2034, 6, 15),
        coupon_rate=Decimal("0.075"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        calendar=HolidayCalendarName.NONE,
    )
    res = BondPricer.price(
        bond, MarketSnapshot(settlement_date=date(2026, 6, 15), quote_yield=Decimal("0.075"))
    )
    assert res.accrued_interest == Decimal("0")
    assert abs(res.clean_price - Decimal("100")) < Decimal("1e-10")
    assert abs(res.dirty_price - Decimal("100")) < Decimal("1e-10")


def test_round_trip_price_ytm_and_finite_diff_greeks() -> None:
    bond = BondTermSheet(
        bond_id="GSEC-RT",
        issuer="GoI",
        face_value=Decimal("100"),
        issue_date=date(2024, 8, 14),
        maturity_date=date(2034, 8, 14),
        coupon_rate=Decimal("0.0718"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    settle = date(2026, 12, 6)
    ytm_true = Decimal("0.0695")
    r1 = BondPricer.price(bond, MarketSnapshot(settlement_date=settle, quote_yield=ytm_true))
    r2 = BondPricer.price(bond, MarketSnapshot(settlement_date=settle, quote_clean_price=r1.clean_price))
    assert abs(r2.ytm - ytm_true) < Decimal("1e-9")

    # Verify analytical Modified Duration & Convexity match numerical central differences
    eps = Decimal("0.0001")
    d_up, _, _, _, _, _ = BondPricer.price_from_yield(bond, settle, ytm_true + eps)
    d_dn, _, _, _, _, _ = BondPricer.price_from_yield(bond, settle, ytm_true - eps)
    num_mod_dur = (d_dn - d_up) / (Decimal("2") * eps * r1.dirty_price)
    num_conv = (d_dn + d_up - Decimal("2") * r1.dirty_price) / (eps * eps * r1.dirty_price)
    assert abs(r1.modified_duration - num_mod_dur) < Decimal("1e-4")
    assert abs(r1.convexity - num_conv) < Decimal("1e-2")


def test_z_spread_matches_flat_curve_shift() -> None:
    bond = BondTermSheet(
        bond_id="ZSPREAD-TEST",
        issuer="Test",
        face_value=Decimal("100"),
        issue_date=date(2025, 1, 1),
        maturity_date=date(2030, 1, 1),
        coupon_type=CouponType.ZERO_COUPON,
        coupon_rate=Decimal("0"),
        frequency=Frequency.ZERO,
        day_count=DayCountConvention.ACT_ACT_ISDA,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        calendar=HolidayCalendarName.NONE,
    )
    flat_curve = [
        YieldCurvePoint(tenor_years=Decimal("1"), zero_rate=Decimal("0.06")),
        YieldCurvePoint(tenor_years=Decimal("10"), zero_rate=Decimal("0.06")),
    ]
    # Price a 5Y zero-coupon bond at continuous 7.50% -> Z-spread over 6.00% flat curve == 150 bps
    settle = date(2025, 1, 1)
    # 5 years => exp(-0.075 * 5) * 100
    target_price = Decimal("100") * (Decimal("-0.075") * Decimal("5")).exp()
    res = BondPricer.price(
        bond,
        MarketSnapshot(settlement_date=settle, quote_clean_price=target_price, zero_curve=flat_curve),
    )
    assert res.z_spread_bps is not None
    assert abs(res.z_spread_bps - Decimal("150.0")) < Decimal("0.05")
    # Key-rate DV01 sum invariant: sum across all nodes equals parallel curve DV01
    kr_sum = sum(res.key_rate_dv01.values(), Decimal("0"))
    assert abs(kr_sum - res.dv01) < Decimal("0.005")
    # Decimal curve precision invariant: ZeroCurve operates purely in 34-digit Decimal
    from yubi_bond_engine.curve import ZeroCurve
    zc = ZeroCurve(flat_curve)
    assert zc.has_negative_forward() is False
    assert isinstance(zc.discount_factor(Decimal("2.5")), Decimal)
    # Flat-zero extrapolation invariant beyond last node (10Y): r(20Y) == f(20Y) == 0.06
    assert zc.zero_rate(Decimal("20")) == Decimal("0.06")
    assert zc.instantaneous_forward(Decimal("20")) == Decimal("0.06")


def test_zero_curve_negative_forward_diagnostics() -> None:
    from yubi_bond_engine.curve import ZeroCurve

    # 1. Single negative-rate node
    c_single_neg = ZeroCurve([YieldCurvePoint(tenor_years=Decimal("1"), zero_rate=Decimal("-0.005"))])
    assert c_single_neg.has_negative_forward() is True

    # 2. Negative first forward followed by positive forwards
    c_neg_first = ZeroCurve([
        YieldCurvePoint(tenor_years=Decimal("1"), zero_rate=Decimal("-0.01")),
        YieldCurvePoint(tenor_years=Decimal("2"), zero_rate=Decimal("0.03")),
    ])
    assert c_neg_first.has_negative_forward() is True

    # 3. Completely positive curve with strictly positive forwards
    c_pos = ZeroCurve([
        YieldCurvePoint(tenor_years=Decimal("1"), zero_rate=Decimal("0.05")),
        YieldCurvePoint(tenor_years=Decimal("5"), zero_rate=Decimal("0.06")),
    ])
    assert c_pos.has_negative_forward() is False

    # 4. Positive zero rates, but steep inversion causes negative forward between 1Y and 2Y
    # log_df(1) = -0.08, log_df(2) = -0.02*2 = -0.04 => fwd(1,2) = (-0.04 - (-0.08)) / 1 = -0.04 < 0
    c_neg_mid = ZeroCurve([
        YieldCurvePoint(tenor_years=Decimal("1"), zero_rate=Decimal("0.08")),
        YieldCurvePoint(tenor_years=Decimal("2"), zero_rate=Decimal("0.02")),
    ])
    assert c_neg_mid.has_negative_forward() is True


def test_zero_coupon_multi_year_duration_and_price() -> None:
    zcb = BondTermSheet(
        bond_id="ZCB-5Y",
        issuer="Test",
        face_value=Decimal("100"),
        issue_date=date(2023, 11, 1),
        maturity_date=date(2028, 11, 1),
        coupon_type=CouponType.ZERO_COUPON,
        coupon_rate=Decimal("0"),
        frequency=Frequency.ZERO,
        day_count=DayCountConvention.ACT_365F,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        calendar=HolidayCalendarName.NONE,
    )
    res = BondPricer.price(
        zcb, MarketSnapshot(settlement_date=date(2026, 11, 1), quote_yield=Decimal("0.08"))
    )
    # 731 calendar days (includes 2028-02-29 leap day) under ACT/365F: 2 * 731 / 365 semi-annual periods
    expected_t = Decimal(731) / Decimal(365)
    expected_px = Decimal("100") * (Decimal("1.04").ln() * (-Decimal("2") * expected_t)).exp()
    assert abs(res.clean_price - expected_px) < Decimal("1e-6")
    assert abs(res.macaulay_duration - expected_t) < Decimal("1e-6")
