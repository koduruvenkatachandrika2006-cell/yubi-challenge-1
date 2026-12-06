"""Automated unit and boundary tests for day-count conventions."""

from datetime import date
from decimal import Decimal

import pytest

from yubi_bond_engine.daycount import add_months, year_fraction
from yubi_bond_engine.models import DECIMAL_CTX, DayCountConvention


def test_act_365f_and_act_360() -> None:
    d1, d2 = date(2024, 1, 1), date(2024, 7, 1)  # 182 days (2024 is leap)
    assert year_fraction(d1, d2, DayCountConvention.ACT_365F) == DECIMAL_CTX.divide(
        Decimal(182), Decimal(365)
    )
    assert year_fraction(d1, d2, DayCountConvention.ACT_360) == DECIMAL_CTX.divide(
        Decimal(182), Decimal(360)
    )


def test_act_act_isda_across_leap_boundary() -> None:
    d1, d2 = date(2024, 1, 1), date(2025, 1, 1)
    assert year_fraction(d1, d2, DayCountConvention.ACT_ACT_ISDA) == Decimal("1")

    # 183 days in 2024 (leap: /366) + 182 days in 2025 (non-leap: /365)
    split = year_fraction(date(2024, 7, 2), date(2025, 7, 2), DayCountConvention.ACT_ACT_ISDA)
    expected = Decimal(183) / Decimal(366) + Decimal(182) / Decimal(365)
    assert abs(split - expected) < Decimal("1e-25")


def test_act_act_icma_regular_and_stubs() -> None:
    # Regular semi-annual period -> exact 0.5
    p1, p2 = date(2025, 1, 15), date(2025, 7, 15)
    assert year_fraction(p1, p2, DayCountConvention.ACT_ACT_ICMA, p1, p2, frequency=2) == Decimal("0.5")

    # Short front stub (3 months in semi-annual bond): must be ~0.25, NOT 0.5
    s1, s2 = date(2025, 4, 15), date(2025, 7, 15)
    short_frac = year_fraction(s1, s2, DayCountConvention.ACT_ACT_ICMA, s1, s2, frequency=2)
    assert Decimal("0.24") < short_frac < Decimal("0.26")

    # Long front stub (9 months in semi-annual bond): must exceed 0.5
    l1, l2 = date(2024, 10, 15), date(2025, 7, 15)
    long_frac = year_fraction(l1, l2, DayCountConvention.ACT_ACT_ICMA, l1, l2, frequency=2)
    assert Decimal("0.74") < long_frac < Decimal("0.76")

    # Short back stub anchored at period_start (2026-02-28 to 2026-05-15)
    b1, b2 = date(2026, 2, 28), date(2026, 5, 15)
    back_frac = year_fraction(b1, b2, DayCountConvention.ACT_ACT_ICMA, b1, b2, frequency=2, anchor_end=False)
    expected_back = DECIMAL_CTX.divide(Decimal((b2 - b1).days), Decimal(2 * (date(2026, 8, 31) - b1).days))
    assert back_frac == expected_back


def test_thirty_360_us_and_european_feb_and_31st_rules() -> None:
    # 30/360 US treats end of Feb to end of Feb as 30 days/month
    f1 = year_fraction(date(2024, 2, 29), date(2024, 3, 31), DayCountConvention.THIRTY_360_US)
    assert f1 == DECIMAL_CTX.divide(Decimal(30), Decimal(360))

    # 30E/360 maps both 31sts to 30 independently
    f2 = year_fraction(date(2025, 1, 31), date(2025, 3, 31), DayCountConvention.THIRTY_E_360)
    assert f2 == DECIMAL_CTX.divide(Decimal(60), Decimal(360))


def test_reversed_dates_and_eom_preservation() -> None:
    pos = year_fraction(date(2025, 1, 1), date(2025, 6, 1), DayCountConvention.ACT_365F)
    neg = year_fraction(date(2025, 6, 1), date(2025, 1, 1), DayCountConvention.ACT_365F)
    assert pos == DECIMAL_CTX.minus(neg)
    assert add_months(date(2024, 2, 29), 12, preserve_eom=True) == date(2025, 2, 28)
    assert add_months(date(2025, 2, 28), 12, preserve_eom=True) == date(2026, 2, 28)
