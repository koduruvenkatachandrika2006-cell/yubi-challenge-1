"""Price elasticity of demand and primary-issuance clearing analytics."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Optional

from yubi_bond_engine.models import (
    BondTermSheet,
    CashFlow,
    DECIMAL_CTX,
    DemandCurveModel,
    DemandCurveSpec,
    ElasticityPoint,
    ONE,
    ZERO,
)
from yubi_bond_engine.pricer import BondPricer, _pow_decimal, _safeguarded_root_find
from yubi_bond_engine.schedule import generate_schedule


class DemandElasticityEngine:
    """Models institutional investor demand sensitivity to bond clean price and yield."""

    @staticmethod
    def demand_and_derivative(
        spec: DemandCurveSpec,
        clean_price: Decimal,
    ) -> tuple[Decimal, Decimal]:
        """Return `(Q(P), dQ/dP)` at `clean_price` in high-precision Decimal."""
        if clean_price <= ZERO:
            raise ValueError("clean_price must be strictly positive")

        if spec.model == DemandCurveModel.ISOELASTIC:
            assert spec.base_demand is not None and spec.price_elasticity is not None
            ratio = DECIMAL_CTX.divide(clean_price, spec.reference_price)
            q = DECIMAL_CTX.multiply(spec.base_demand, _pow_decimal(ratio, spec.price_elasticity))
            dq_dp = DECIMAL_CTX.divide(
                DECIMAL_CTX.multiply(spec.price_elasticity, q), clean_price
            )
            return q, dq_dp

        # LOGISTIC: Q(P) = Q_max / (1 + exp(k * (P - P_0)))
        assert (
            spec.max_demand is not None
            and spec.reservation_price is not None
            and spec.logistic_slope is not None
        )
        z = DECIMAL_CTX.multiply(
            spec.logistic_slope,
            DECIMAL_CTX.subtract(clean_price, spec.reservation_price),
        )
        # Clamp exponent safely to avoid overflow/underflow in extreme price stress tests
        if z > Decimal("60"):
            exp_z = Decimal("60").exp(DECIMAL_CTX)
        elif z < Decimal("-60"):
            exp_z = Decimal("-60").exp(DECIMAL_CTX)
        else:
            exp_z = z.exp(DECIMAL_CTX)

        denom = DECIMAL_CTX.add(ONE, exp_z)
        q = DECIMAL_CTX.divide(spec.max_demand, denom)
        share = DECIMAL_CTX.divide(q, spec.max_demand)
        # dQ/dP = -k * Q * (1 - Q / Q_max)
        dq_dp = DECIMAL_CTX.minus(
            DECIMAL_CTX.multiply(
                DECIMAL_CTX.multiply(spec.logistic_slope, q),
                DECIMAL_CTX.subtract(ONE, share),
            )
        )
        return q, dq_dp

    @staticmethod
    def point_price_elasticity(spec: DemandCurveSpec, clean_price: Decimal) -> Decimal:
        """Compute Ed(P) = (P / Q) * (dQ / dP) <= 0."""
        q, dq_dp = DemandElasticityEngine.demand_and_derivative(spec, clean_price)
        if q <= ZERO:
            return ZERO
        return DECIMAL_CTX.divide(DECIMAL_CTX.multiply(clean_price, dq_dp), q)

    @staticmethod
    def arc_elasticity(
        spec: DemandCurveSpec,
        price_a: Decimal,
        price_b: Decimal,
    ) -> Decimal:
        """Midpoint (arc) price elasticity between `price_a` and `price_b`."""
        if price_a == price_b:
            return DemandElasticityEngine.point_price_elasticity(spec, price_a)
        q_a, _ = DemandElasticityEngine.demand_and_derivative(spec, price_a)
        q_b, _ = DemandElasticityEngine.demand_and_derivative(spec, price_b)
        pct_q = DECIMAL_CTX.divide(
            DECIMAL_CTX.subtract(q_b, q_a),
            DECIMAL_CTX.divide(DECIMAL_CTX.add(q_a, q_b), Decimal("2")),
        )
        pct_p = DECIMAL_CTX.divide(
            DECIMAL_CTX.subtract(price_b, price_a),
            DECIMAL_CTX.divide(DECIMAL_CTX.add(price_a, price_b), Decimal("2")),
        )
        return DECIMAL_CTX.divide(pct_q, pct_p)

    @staticmethod
    def evaluate_at_yield(
        bond: BondTermSheet,
        settlement_date: date,
        ytm: Decimal,
        spec: DemandCurveSpec,
        schedule: Optional[list[CashFlow]] = None,
    ) -> ElasticityPoint:
        """Evaluate bond price, demand, price elasticity, and yield elasticity at `ytm`."""
        dirty, clean, _, _, mod_dur, _ = BondPricer.price_from_yield(
            bond, settlement_date, ytm, schedule=schedule
        )
        if clean <= ZERO:
            raise ValueError(f"clean_price must be strictly positive for elasticity, got {clean}")
        q, _ = DemandElasticityEngine.demand_and_derivative(spec, clean)
        ed = DemandElasticityEngine.point_price_elasticity(spec, clean)
        # Exact chain rule: dP_clean/dy = dP_dirty/dy = -D_mod * P_dirty
        # => E_y = (y / Q) * (dQ/dP_clean) * (dP_clean/dy) = -Ed * y * D_mod * (P_dirty / P_clean)
        dirty_clean_ratio = DECIMAL_CTX.divide(dirty, clean)
        ey = DECIMAL_CTX.minus(
            DECIMAL_CTX.multiply(
                DECIMAL_CTX.multiply(DECIMAL_CTX.multiply(ed, ytm), mod_dur),
                dirty_clean_ratio,
            )
        )
        sold = min(q, spec.supply_target)
        proceeds = DECIMAL_CTX.divide(
            DECIMAL_CTX.multiply(clean, sold), bond.face_value
        )
        oversub = DECIMAL_CTX.divide(q, spec.supply_target)

        return ElasticityPoint(
            clean_price=clean.quantize(Decimal("0.000001")),
            ytm=ytm.quantize(Decimal("0.00000001")),
            demand_quantity=q.quantize(Decimal("0.0001")),
            oversubscription_ratio=oversub.quantize(Decimal("0.0001")),
            point_price_elasticity=ed.quantize(Decimal("0.000001")),
            yield_elasticity=ey.quantize(Decimal("0.000001")),
            expected_proceeds=proceeds.quantize(Decimal("0.0001")),
        )

    @staticmethod
    def solve_market_clearing(
        bond: BondTermSheet,
        settlement_date: date,
        spec: DemandCurveSpec,
        schedule: Optional[list[CashFlow]] = None,
    ) -> ElasticityPoint:
        """Find unique clean price P* and clearing YTM y* where Q(P*) == supply_target."""
        if spec.model == DemandCurveModel.LOGISTIC and spec.max_demand is not None:
            if spec.supply_target >= spec.max_demand:
                raise ValueError(
                    "supply_target must be strictly below logistic max_demand to clear"
                )

        sched = schedule or generate_schedule(bond, settlement_date=settlement_date)
        lo_bound = max(Decimal("0.01"), DECIMAL_CTX.multiply(spec.reference_price, Decimal("0.05")))
        hi_bound = max(Decimal("500.0"), DECIMAL_CTX.multiply(spec.reference_price, Decimal("5.0")))
        p_star, _ = _safeguarded_root_find(
            fn=lambda p: DemandElasticityEngine.demand_and_derivative(spec, p),
            target=spec.supply_target,
            lo=lo_bound,
            hi=hi_bound,
            x0=spec.reference_price,
            min_lo=Decimal("1e-6"),
        )
        y_star, _ = BondPricer.solve_ytm(bond, settlement_date, p_star, schedule=sched)
        return DemandElasticityEngine.evaluate_at_yield(
            bond, settlement_date, y_star, spec, schedule=sched
        )

    @staticmethod
    def sweep_yield_grid(
        bond: BondTermSheet,
        settlement_date: date,
        spec: DemandCurveSpec,
        yields: list[Decimal],
    ) -> list[ElasticityPoint]:
        """Evaluate demand and elasticity across a grid of candidate issuance yields."""
        sched = generate_schedule(bond, settlement_date=settlement_date)
        return [
            DemandElasticityEngine.evaluate_at_yield(
                bond, settlement_date, y, spec, schedule=sched
            )
            for y in yields
        ]
