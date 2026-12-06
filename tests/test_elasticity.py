"""Tests for demand elasticity, market-clearing uniqueness, and revenue boundaries."""

from datetime import date
from decimal import Decimal

import pytest

from yubi_bond_engine.elasticity import DemandElasticityEngine
from yubi_bond_engine.models import (
    BondTermSheet,
    DemandCurveModel,
    DemandCurveSpec,
    Frequency,
)


def _sample_bond() -> BondTermSheet:
    return BondTermSheet(
        bond_id="ELAS-BOND",
        issuer="Yubi Primary",
        face_value=Decimal("100"),
        issue_date=date(2025, 1, 1),
        maturity_date=date(2030, 1, 1),
        coupon_rate=Decimal("0.08"),
        frequency=Frequency.SEMI_ANNUAL,
    )


def test_isoelastic_point_elasticity_exactness() -> None:
    spec = DemandCurveSpec(
        model=DemandCurveModel.ISOELASTIC,
        supply_target=Decimal("500"),
        reference_price=Decimal("100"),
        base_demand=Decimal("500"),
        price_elasticity=Decimal("-3.5"),
    )
    for px in [Decimal("95"), Decimal("100"), Decimal("104.5")]:
        ed = DemandElasticityEngine.point_price_elasticity(spec, px)
        assert abs(ed - Decimal("-3.5")) < Decimal("1e-12")


def test_logistic_monotonicity_clearing_and_arc_convergence() -> None:
    bond = _sample_bond()
    settle = date(2026, 1, 1)
    spec = DemandCurveSpec(
        model=DemandCurveModel.LOGISTIC,
        supply_target=Decimal("500"),
        reference_price=Decimal("100"),
        max_demand=Decimal("1200"),
        reservation_price=Decimal("101"),
        logistic_slope=Decimal("0.55"),
    )
    q_low, _ = DemandElasticityEngine.demand_and_derivative(spec, Decimal("98"))
    q_high, _ = DemandElasticityEngine.demand_and_derivative(spec, Decimal("104"))
    assert Decimal("1200") > q_low > q_high > Decimal("0")

    clearing = DemandElasticityEngine.solve_market_clearing(bond, settle, spec)
    assert abs(clearing.demand_quantity - Decimal("500")) < Decimal("1e-3")
    assert abs(clearing.oversubscription_ratio - Decimal("1")) < Decimal("1e-3")
    # Higher yield => lower price => higher demand => yield elasticity must be positive
    assert clearing.yield_elasticity > Decimal("0")
    assert clearing.point_price_elasticity < Decimal("0")

    # Arc elasticity converges to point elasticity on narrow interval
    arc = DemandElasticityEngine.arc_elasticity(spec, Decimal("100.00"), Decimal("100.01"))
    pt = DemandElasticityEngine.point_price_elasticity(spec, Decimal("100.005"))
    assert abs(arc - pt) < Decimal("1e-4")


def test_unfeasible_supply_raises_value_error() -> None:
    bond = _sample_bond()
    spec = DemandCurveSpec(
        model=DemandCurveModel.LOGISTIC,
        supply_target=Decimal("1500"),
        max_demand=Decimal("1200"),
        reservation_price=Decimal("100"),
        logistic_slope=Decimal("0.5"),
    )
    with pytest.raises(ValueError, match="max_demand"):
        DemandElasticityEngine.solve_market_clearing(bond, date(2026, 1, 1), spec)
