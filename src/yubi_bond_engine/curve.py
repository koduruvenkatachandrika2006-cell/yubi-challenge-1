"""Zero-coupon yield curve interpolation and discount-factor evaluation."""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Sequence

from yubi_bond_engine.models import DECIMAL_CTX, YieldCurvePoint, ZERO


class ZeroCurve:
    """Log-linear discount factor zero-coupon curve (piecewise constant forward rates)."""

    def __init__(self, points: Sequence[YieldCurvePoint]) -> None:
        if not points:
            raise ValueError("ZeroCurve requires at least one YieldCurvePoint")
        sorted_pts = sorted(points, key=lambda p: p.tenor_years)
        for i in range(len(sorted_pts) - 1):
            if sorted_pts[i].tenor_years >= sorted_pts[i + 1].tenor_years:
                raise ValueError("ZeroCurve tenors must be strictly increasing")
        self.tenors = [float(p.tenor_years) for p in sorted_pts]
        self.rates = [float(p.zero_rate) for p in sorted_pts]
        self.log_dfs = [-r * t for t, r in zip(self.tenors, self.rates)]

    def zero_rate(self, t: Decimal | float) -> Decimal:
        """Continuously compounded zero rate r(t) via log-linear discount interpolation."""
        tf = float(t)
        if tf <= 0.0:
            return Decimal(str(self.rates[0]))
        if tf <= self.tenors[0]:
            return Decimal(str(self.rates[0]))
        if tf >= self.tenors[-1]:
            return Decimal(str(self.rates[-1]))

        for i in range(len(self.tenors) - 1):
            t0, t1 = self.tenors[i], self.tenors[i + 1]
            if t0 <= tf <= t1:
                w = (tf - t0) / (t1 - t0)
                log_df = self.log_dfs[i] + w * (self.log_dfs[i + 1] - self.log_dfs[i])
                return Decimal(repr(-log_df / tf))
        return Decimal(str(self.rates[-1]))

    def discount_factor(self, t: Decimal | float, spread: Decimal = ZERO) -> Decimal:
        """Compute exp(-(r(t) + spread) * t) in high-precision Decimal."""
        tf = float(t)
        if tf <= 0.0:
            return Decimal("1")
        r = self.zero_rate(tf)
        exponent = DECIMAL_CTX.multiply(DECIMAL_CTX.add(r, spread), Decimal(repr(-tf)))
        return exponent.exp()

    def instantaneous_forward(self, t: float) -> float:
        """Return piecewise constant forward rate at maturity `t`."""
        if t <= self.tenors[0]:
            return self.rates[0]
        for i in range(len(self.tenors) - 1):
            if self.tenors[i] <= t <= self.tenors[i + 1]:
                return -(self.log_dfs[i + 1] - self.log_dfs[i]) / (
                    self.tenors[i + 1] - self.tenors[i]
                )
        return self.rates[-1]

    def has_negative_forward(self) -> bool:
        """Arbitrage diagnostic: check if any implied forward rate is negative."""
        for i in range(len(self.tenors) - 1):
            fwd = -(self.log_dfs[i + 1] - self.log_dfs[i]) / (
                self.tenors[i + 1] - self.tenors[i]
            )
            if fwd < -1e-12:
                return True
        return math.isnan(self.rates[0])
