"""Deterministic fixed-income cash-flow schedule generation."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Optional

from yubi_bond_engine.calendar import BusinessCalendar
from yubi_bond_engine.daycount import add_months, year_fraction
from yubi_bond_engine.models import (
    BondTermSheet,
    CashFlow,
    CouponType,
    DECIMAL_CTX,
    Frequency,
    StubConvention,
    ZERO,
)


def _generate_unadjusted_dates(
    issue_date: date,
    maturity_date: date,
    frequency: Frequency,
    stub: StubConvention,
    preserve_eom: bool,
) -> list[date]:
    """Generate unadjusted coupon boundary dates from issue_date to maturity_date."""
    if frequency == Frequency.ZERO:
        return [issue_date, maturity_date]

    step_months = 12 // frequency.value
    backward = stub in (StubConvention.SHORT_FIRST, StubConvention.LONG_FIRST)

    if backward:
        dates = [maturity_date]
        k = 1
        while True:
            nxt = add_months(maturity_date, -k * step_months, preserve_eom=preserve_eom)
            if nxt <= issue_date:
                break
            dates.append(nxt)
            k += 1
        dates.reverse()
        # Handle front stub merge if LONG_FIRST and there is a short stub
        if stub == StubConvention.LONG_FIRST and len(dates) >= 2 and dates[0] != issue_date:
            # Replace dates[0] with issue_date so first period absorbs stub + first regular period
            dates[0] = issue_date
        else:
            dates.insert(0, issue_date)
        return dates

    # Forward generation from issue_date
    dates = [issue_date]
    k = 1
    while True:
        nxt = add_months(issue_date, k * step_months, preserve_eom=preserve_eom)
        if nxt >= maturity_date:
            break
        dates.append(nxt)
        k += 1
    if stub == StubConvention.LONG_LAST and len(dates) >= 2:
        dates[-1] = maturity_date
    else:
        dates.append(maturity_date)
    return dates


def _resolve_coupon_rate(bond: BondTermSheet, period_start: date) -> Decimal:
    if bond.coupon_type == CouponType.ZERO_COUPON:
        return ZERO
    if bond.coupon_type != CouponType.STEP_UP:
        return bond.coupon_rate

    applicable = bond.coupon_rate
    for step in sorted(bond.step_up_schedule, key=lambda s: s.effective_date):
        if step.effective_date <= period_start:
            applicable = step.coupon_rate
    return applicable


def _resolve_principal_redemptions(
    bond: BondTermSheet,
    payment_dates: list[date],
    unadjusted_ends: list[date],
) -> list[Decimal]:
    """Compute exact principal redemption per period summing strictly to face_value."""
    n = len(payment_dates)
    if n == 0:
        return []

    if bond.coupon_type != CouponType.AMORTIZING:
        redemptions = [ZERO] * (n - 1)
        redemptions.append(bond.face_value)
        return redemptions

    redemptions = [ZERO] * n
    if not bond.amortization_schedule:
        # Equal linear amortization; final period absorbs rounding dust for exact conservation
        per_period = DECIMAL_CTX.divide(bond.face_value, Decimal(n))
        running = ZERO
        for i in range(n - 1):
            amt = per_period.quantize(Decimal("0.00000001"))
            redemptions[i] = amt
            running = DECIMAL_CTX.add(running, amt)
        redemptions[-1] = DECIMAL_CTX.subtract(bond.face_value, running)
        return redemptions

    # Map explicit amortization schedule steps to corresponding payment dates
    remaining = bond.face_value
    for step in bond.amortization_schedule:
        amt = DECIMAL_CTX.multiply(bond.face_value, step.redemption_pct)
        idx: Optional[int] = None
        for i, (pay_d, unadj_d) in enumerate(zip(payment_dates, unadjusted_ends)):
            if step.payment_date in (pay_d, unadj_d):
                idx = i
                break
        if idx is None:
            # Attach to earliest payment date on or after step.payment_date
            for i, pay_d in enumerate(payment_dates):
                if pay_d >= step.payment_date:
                    idx = i
                    break
        if idx is None:
            idx = n - 1
        redemptions[idx] = DECIMAL_CTX.add(redemptions[idx], amt)

    # Enforce strict principal conservation on the maturity period
    non_final = sum(redemptions[:-1], ZERO)
    redemptions[-1] = DECIMAL_CTX.subtract(remaining, non_final)
    return redemptions


def generate_schedule(
    bond: BondTermSheet,
    settlement_date: Optional[date] = None,
    extra_holidays: tuple[date, ...] = (),
) -> list[CashFlow]:
    """Generate the complete deterministic cash-flow schedule for `bond`."""
    cal = BusinessCalendar(bond.calendar, extra_holidays=extra_holidays)
    unadjusted = _generate_unadjusted_dates(
        issue_date=bond.issue_date,
        maturity_date=bond.maturity_date,
        frequency=bond.frequency,
        stub=bond.stub_convention,
        preserve_eom=bond.end_of_month,
    )

    adjusted = [unadjusted[0]] + [
        cal.adjust(d, bond.business_day_convention) for d in unadjusted[1:]
    ]
    # Ensure non-decreasing payment dates after rolling
    for i in range(1, len(adjusted)):
        if adjusted[i] <= adjusted[i - 1]:
            adjusted[i] = unadjusted[i]

    unadjusted_ends = unadjusted[1:]
    payment_dates = adjusted[1:]
    redemptions = _resolve_principal_redemptions(bond, payment_dates, unadjusted_ends)

    schedule: list[CashFlow] = []
    notional = bond.face_value
    freq_int = bond.frequency.value if bond.frequency != Frequency.ZERO else 1

    anchor_end = bond.stub_convention in (StubConvention.SHORT_FIRST, StubConvention.LONG_FIRST)
    for idx in range(len(payment_dates)):
        if bond.adjust_accrual_dates:
            accrual_start = adjusted[idx]
            accrual_end = adjusted[idx + 1]
        else:
            accrual_start = unadjusted[idx]
            accrual_end = unadjusted[idx + 1]
        pay_date = payment_dates[idx]

        rate = _resolve_coupon_rate(bond, accrual_start)
        dcf = year_fraction(
            accrual_start,
            accrual_end,
            bond.day_count,
            period_start=accrual_start,
            period_end=accrual_end,
            frequency=freq_int,
            anchor_end=anchor_end,
        )
        coupon_amt = DECIMAL_CTX.multiply(DECIMAL_CTX.multiply(notional, rate), dcf)
        principal_amt = redemptions[idx]
        total_amt = DECIMAL_CTX.add(coupon_amt, principal_amt)

        is_ex_div = False
        if settlement_date is not None and bond.ex_dividend_days > 0:
            ex_div_cutoff = cal.advance_business_days(pay_date, -bond.ex_dividend_days)
            if ex_div_cutoff <= settlement_date < pay_date:
                is_ex_div = True

        schedule.append(
            CashFlow(
                period_index=idx,
                accrual_start=accrual_start,
                accrual_end=accrual_end,
                payment_date=pay_date,
                notional_remaining=notional,
                coupon_rate=rate,
                day_count_fraction=dcf,
                coupon_amount=coupon_amt,
                principal_amount=principal_amt,
                total_amount=total_amt,
                is_ex_dividend=is_ex_div,
            )
        )
        notional = DECIMAL_CTX.subtract(notional, principal_amt)

    return schedule
