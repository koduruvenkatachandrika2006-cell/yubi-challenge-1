"""Exact Decimal day-count fraction calculations."""

from __future__ import annotations

import calendar as pycal
from datetime import date
from decimal import Decimal
from typing import Optional

from yubi_bond_engine.models import DECIMAL_CTX, DayCountConvention, ZERO


def is_leap_year(year: int) -> bool:
    """Return True if `year` is a Gregorian leap year."""
    return pycal.isleap(year)


def is_end_of_february(d: date) -> bool:
    """Return True if `d` falls on the last calendar day of February."""
    if d.month != 2:
        return False
    return d.day == (29 if is_leap_year(d.year) else 28)


def add_months(d: date, months: int, preserve_eom: bool = True) -> date:
    """Shift `d` by `months` (positive or negative), optionally preserving month-end."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    year, month_zero = divmod(total_months, 12)
    month = month_zero + 1
    last_day = pycal.monthrange(year, month)[1]
    was_eom = d.day == pycal.monthrange(d.year, d.month)[1]
    day = last_day if (preserve_eom and was_eom) else min(d.day, last_day)
    return date(year, month, day)


def _act_act_isda(start: date, end: date) -> Decimal:
    if start == end:
        return ZERO
    if start.year == end.year:
        basis = Decimal(366 if is_leap_year(start.year) else 365)
        return DECIMAL_CTX.divide(Decimal((end - start).days), basis)

    total = ZERO
    # First partial year
    first_year_end = date(start.year + 1, 1, 1)
    first_basis = Decimal(366 if is_leap_year(start.year) else 365)
    total = DECIMAL_CTX.add(
        total, DECIMAL_CTX.divide(Decimal((first_year_end - start).days), first_basis)
    )
    # Full intervening years
    for yr in range(start.year + 1, end.year):
        total = DECIMAL_CTX.add(total, Decimal(1))
    # Final partial year
    last_year_start = date(end.year, 1, 1)
    last_basis = Decimal(366 if is_leap_year(end.year) else 365)
    total = DECIMAL_CTX.add(
        total, DECIMAL_CTX.divide(Decimal((end - last_year_start).days), last_basis)
    )
    return total


def _act_act_icma(
    start: date,
    end: date,
    period_start: Optional[date],
    period_end: Optional[date],
    frequency: int,
    anchor_end: bool = True,
) -> Decimal:
    """ICMA ACT/ACT with notional sub-periods for short/long front or back stubs."""
    if start == end:
        return ZERO
    if frequency <= 0:
        return _act_act_isda(start, end)
    if period_start is None or period_end is None:
        period_start, period_end = start, end

    months_per_period = 12 // frequency
    expected_end = add_months(period_start, months_per_period, preserve_eom=True)
    regular_days = (period_end - period_start).days
    nominal_days = (expected_end - period_start).days

    # Regular period (allowing up to +-5 days for business-day rolling): exact 1/frequency
    if abs(regular_days - nominal_days) <= 5:
        denom = Decimal(frequency * regular_days)
        if denom == ZERO:
            return ZERO
        return DECIMAL_CTX.divide(Decimal((end - start).days), denom)

    # Front stub anchors at period_end (stepping backward); back stub anchors at period_start (forward)
    total = ZERO
    if anchor_end:
        cur_end = period_end
        while cur_end > period_start:
            notional_start = add_months(cur_end, -months_per_period, preserve_eom=True)
            cur_start = max(period_start, notional_start)
            seg_start = max(start, cur_start)
            seg_end = min(end, cur_end)
            if seg_end > seg_start:
                notional_days = (cur_end - notional_start).days
                denom = Decimal(frequency * notional_days)
                total = DECIMAL_CTX.add(
                    total, DECIMAL_CTX.divide(Decimal((seg_end - seg_start).days), denom)
                )
            cur_end = cur_start
        return total

    cur_start = period_start
    while cur_start < period_end:
        notional_end = add_months(cur_start, months_per_period, preserve_eom=True)
        cur_end = min(period_end, notional_end)
        seg_start = max(start, cur_start)
        seg_end = min(end, cur_end)
        if seg_end > seg_start:
            notional_days = (notional_end - cur_start).days
            denom = Decimal(frequency * notional_days)
            total = DECIMAL_CTX.add(
                total, DECIMAL_CTX.divide(Decimal((seg_end - seg_start).days), denom)
            )
        cur_start = cur_end
    return total


def _thirty_360(start: date, end: date, european: bool = False) -> Decimal:
    d1, m1, y1 = start.day, start.month, start.year
    d2, m2, y2 = end.day, end.month, end.year

    if european:
        if d1 == 31:
            d1 = 30
        if d2 == 31:
            d2 = 30
    else:
        # 30/360 US (NASD)
        if is_end_of_february(start) and is_end_of_february(end):
            d2 = 30
        if is_end_of_february(start):
            d1 = 30
        if d2 == 31 and d1 >= 30:
            d2 = 30
        if d1 == 31:
            d1 = 30

    days_360 = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
    return DECIMAL_CTX.divide(Decimal(days_360), Decimal(360))


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention,
    period_start: Optional[date] = None,
    period_end: Optional[date] = None,
    frequency: int = 2,
    anchor_end: bool = True,
) -> Decimal:
    """Compute exact Decimal year fraction between `start` and `end`.

    Supports reversed dates cleanly by returning the negated fraction.
    """
    if start == end:
        return ZERO
    if end < start:
        return DECIMAL_CTX.minus(
            year_fraction(
                end,
                start,
                convention,
                period_start=period_start,
                period_end=period_end,
                frequency=frequency,
                anchor_end=anchor_end,
            )
        )

    days = Decimal((end - start).days)
    if convention == DayCountConvention.ACT_365F:
        return DECIMAL_CTX.divide(days, Decimal(365))
    if convention == DayCountConvention.ACT_360:
        return DECIMAL_CTX.divide(days, Decimal(360))
    if convention == DayCountConvention.ACT_ACT_ISDA:
        return _act_act_isda(start, end)
    if convention == DayCountConvention.ACT_ACT_ICMA:
        return _act_act_icma(
            start, end, period_start, period_end, frequency, anchor_end=anchor_end
        )
    if convention == DayCountConvention.THIRTY_360_US:
        return _thirty_360(start, end, european=False)
    if convention == DayCountConvention.THIRTY_E_360:
        return _thirty_360(start, end, european=True)
    raise ValueError(f"Unsupported day-count convention: {convention}")
