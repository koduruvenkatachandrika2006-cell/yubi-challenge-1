"""Exact Decimal zero-coupon yield curve interpolation and discount factors."""

from __future__ import annotations

from decimal import Decimal
from typing import Sequence

from yubi_bond_engine.models import DECIMAL_CTX, ONE, YieldCurvePoint, ZERO

_NEG_FWD_EPS = Decimal("-1e-12")


class ZeroCurve:
    """Log-linear discount factor zero-coupon curve in 34-digit Decimal.

    Extrapolation convention: flat zero-rate extrapolation outside the observed
    node range `[t_0, t_{n-1}]` (`r(t) = r_0` for `t <= t_0` and `r(t) = r_{n-1}`
    for `t >= t_{n-1}`). Consequently, the implied instantaneous forward rate is
    `r_0` on `[0, t_0]`, piecewise constant `-d(log DF)/dt` on `[t_i, t_{i+1}]`,
    and `r_{n-1}` on `[t_{n-1}, inf)`.
    """

    def __init__(self, points: Sequence[YieldCurvePoint]) -> None:
        if not points:
            raise ValueError("ZeroCurve requires at least one YieldCurvePoint")
        sorted_pts = sorted(points, key=lambda p: p.tenor_years)
        for i in range(len(sorted_pts) - 1):
            if sorted_pts[i].tenor_years >= sorted_pts[i + 1].tenor_years:
                raise ValueError("ZeroCurve tenors must be strictly increasing")
        self.tenors: list[Decimal] = [p.tenor_years for p in sorted_pts]
        self.rates: list[Decimal] = [p.zero_rate for p in sorted_pts]
        self.log_dfs: list[Decimal] = [
            DECIMAL_CTX.minus(DECIMAL_CTX.multiply(r, t))
            for t, r in zip(self.tenors, self.rates)
        ]

    @staticmethod
    def _to_decimal(t: Decimal | float) -> Decimal:
        return t if isinstance(t, Decimal) else Decimal(repr(t))

    def zero_rate(self, t: Decimal | float) -> Decimal:
        """Continuously compounded zero rate r(t) via Decimal log-linear DF interpolation."""
        td = self._to_decimal(t)
        if td <= ZERO or td <= self.tenors[0]:
            return self.rates[0]
        if td >= self.tenors[-1]:
            return self.rates[-1]

        for i in range(len(self.tenors) - 1):
            t0, t1 = self.tenors[i], self.tenors[i + 1]
            if t0 <= td <= t1:
                w = DECIMAL_CTX.divide(
                    DECIMAL_CTX.subtract(td, t0),
                    DECIMAL_CTX.subtract(t1, t0),
                )
                delta_log = DECIMAL_CTX.subtract(self.log_dfs[i + 1], self.log_dfs[i])
                log_df = DECIMAL_CTX.add(self.log_dfs[i], DECIMAL_CTX.multiply(w, delta_log))
                return DECIMAL_CTX.divide(DECIMAL_CTX.minus(log_df), td)
        return self.rates[-1]

    def discount_factor(self, t: Decimal | float, spread: Decimal = ZERO) -> Decimal:
        """Compute exp(-(r(t) + spread) * t) explicitly inside DECIMAL_CTX."""
        td = self._to_decimal(t)
        if td <= ZERO:
            return ONE
        r = self.zero_rate(td)
        exponent = DECIMAL_CTX.minus(DECIMAL_CTX.multiply(DECIMAL_CTX.add(r, spread), td))
        return exponent.exp(DECIMAL_CTX)

    def instantaneous_forward(self, t: Decimal | float) -> Decimal:
        """Return exact implied forward rate consistent with flat-zero extrapolation."""
        td = self._to_decimal(t)
        if td <= self.tenors[0]:
            return self.rates[0]
        for i in range(len(self.tenors) - 1):
            if self.tenors[i] <= td <= self.tenors[i + 1]:
                num = DECIMAL_CTX.minus(
                    DECIMAL_CTX.subtract(self.log_dfs[i + 1], self.log_dfs[i])
                )
                den = DECIMAL_CTX.subtract(self.tenors[i + 1], self.tenors[i])
                return DECIMAL_CTX.divide(num, den)
        return self.rates[-1]

    def has_negative_forward(self) -> bool:
        """Arbitrage diagnostic: check initial, interior, and tail forward rates."""
        if self.rates[0].is_nan() or self.rates[0] < _NEG_FWD_EPS:
            return True
        for i in range(len(self.tenors) - 1):
            num = DECIMAL_CTX.minus(
                DECIMAL_CTX.subtract(self.log_dfs[i + 1], self.log_dfs[i])
            )
            den = DECIMAL_CTX.subtract(self.tenors[i + 1], self.tenors[i])
            if DECIMAL_CTX.divide(num, den) < _NEG_FWD_EPS:
                return True
        return self.rates[-1] < _NEG_FWD_EPS
