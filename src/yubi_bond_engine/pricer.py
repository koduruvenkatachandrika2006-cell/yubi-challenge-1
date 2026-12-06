"""Deterministic Decimal bond pricing, YTM/Z-spread root finding, and risk sensitivities."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Callable, Optional, Sequence

from yubi_bond_engine.curve import ZeroCurve
from yubi_bond_engine.daycount import year_fraction
from yubi_bond_engine.models import (
    BondTermSheet,
    CashFlow,
    CouponType,
    DECIMAL_CTX,
    DayCountConvention,
    Frequency,
    MarketSnapshot,
    ONE,
    PricingResult,
    YieldCurvePoint,
    ZERO,
)
from yubi_bond_engine.schedule import generate_schedule

BPS = Decimal("0.0001")
TOL = Decimal("1e-12")


def _pow_decimal(base: Decimal, exp: Decimal) -> Decimal:
    """Compute base**exp safely in DECIMAL_CTX using exp(exp * ln(base))."""
    if base <= ZERO:
        raise ValueError(f"Discount base (1 + y/f) must be strictly positive, got {base}")
    if exp == ZERO:
        return ONE
    return DECIMAL_CTX.multiply(exp, base.ln(DECIMAL_CTX)).exp(DECIMAL_CTX)


def _safeguarded_root_find(
    fn: Callable[[Decimal], tuple[Decimal, Decimal]],
    target: Decimal,
    lo: Decimal,
    hi: Decimal,
    x0: Decimal,
    max_iter: int = 100,
    tol: Decimal = TOL,
    min_lo: Decimal = Decimal("-0.99"),
) -> tuple[Decimal, int]:
    """Safeguarded Newton-Raphson with automatic bracket expansion and bisection fallback.

    `fn(x)` returns `(value(x), derivative(x))`. Guaranteed to converge for monotonic
    continuous functions even on deep-discount, ultra-long, or distressed bonds.
    """
    f_lo = DECIMAL_CTX.subtract(fn(lo)[0], target)
    f_hi = DECIMAL_CTX.subtract(fn(hi)[0], target)

    # Dynamically expand bracket if needed
    expand = 0
    while f_lo * f_hi > ZERO and expand < 20:
        span = DECIMAL_CTX.subtract(hi, lo)
        if abs(f_lo) < abs(f_hi):
            lo = max(min_lo, DECIMAL_CTX.subtract(lo, span))
            f_lo = DECIMAL_CTX.subtract(fn(lo)[0], target)
        else:
            hi = DECIMAL_CTX.add(hi, DECIMAL_CTX.multiply(span, Decimal("2")))
            f_hi = DECIMAL_CTX.subtract(fn(hi)[0], target)
        expand += 1

    if f_lo == ZERO:
        return lo, 1
    if f_hi == ZERO:
        return hi, 1
    if f_lo * f_hi > ZERO:
        raise ValueError("Target value lies outside solvable monotone bracket")

    # Orient so f(lo) > 0 > f(hi) (standard for decreasing price(yield)) or vice versa
    x = min(max(x0, lo), hi)
    if x == lo or x == hi:
        x = DECIMAL_CTX.divide(DECIMAL_CTX.add(lo, hi), Decimal("2"))

    for it in range(1, max_iter + 1):
        val, deriv = fn(x)
        err = DECIMAL_CTX.subtract(val, target)
        if abs(err) <= tol or abs(hi - lo) <= Decimal("1e-14"):
            return x, it

        # Maintain strict bracket invariant
        if (err > ZERO) == (f_lo > ZERO):
            lo, f_lo = x, err
        else:
            hi, f_hi = x, err

        # Try Newton step; fallback to bisection if outside (lo, hi) or near-zero slope
        use_bisect = abs(deriv) < Decimal("1e-18")
        if not use_bisect:
            x_new = DECIMAL_CTX.subtract(x, DECIMAL_CTX.divide(err, deriv))
            if not (lo < x_new < hi):
                use_bisect = True
            else:
                x = x_new
        if use_bisect:
            x = DECIMAL_CTX.divide(DECIMAL_CTX.add(lo, hi), Decimal("2"))

    return x, max_iter


class BondPricer:
    """Institutional deterministic bond pricing and risk sensitivity engine."""

    @staticmethod
    def _effective_frequency(bond: BondTermSheet) -> int:
        return 2 if bond.frequency == Frequency.ZERO else bond.frequency.value

    @staticmethod
    def _curve_day_count(bond: BondTermSheet) -> DayCountConvention:
        return (
            DayCountConvention.ACT_ACT_ISDA
            if bond.day_count == DayCountConvention.ACT_ACT_ICMA
            else bond.day_count
        )

    @staticmethod
    def _remaining_period_fraction(
        bond: BondTermSheet,
        settlement_date: date,
        current_cf: CashFlow,
    ) -> Decimal:
        """Fractional coupon period w from settlement_date to current_cf.payment_date."""
        freq = BondPricer._effective_frequency(bond)
        if bond.frequency == Frequency.ZERO:
            rem_years = year_fraction(
                settlement_date,
                current_cf.payment_date,
                bond.day_count,
            )
            return DECIMAL_CTX.multiply(rem_years, Decimal(freq))

        total_period_dcf = current_cf.day_count_fraction
        if total_period_dcf <= ZERO:
            return ONE
        eff_settle = min(settlement_date, current_cf.accrual_end)
        rem_dcf = year_fraction(
            eff_settle,
            current_cf.accrual_end,
            bond.day_count,
            period_start=current_cf.accrual_start,
            period_end=current_cf.accrual_end,
            frequency=freq,
        )
        return DECIMAL_CTX.divide(rem_dcf, total_period_dcf)

    @staticmethod
    def accrued_interest(
        bond: BondTermSheet,
        schedule: list[CashFlow],
        settlement_date: date,
    ) -> tuple[Decimal, Optional[CashFlow], bool]:
        """Return `(accrued_interest, current_period_cf, is_ex_dividend)` at settlement."""
        freq = BondPricer._effective_frequency(bond)
        for cf in schedule:
            if cf.accrual_start <= settlement_date < cf.payment_date:
                if bond.coupon_type == CouponType.ZERO_COUPON:
                    return ZERO, cf, False
                eff_settle = min(settlement_date, cf.accrual_end)
                if cf.is_ex_dividend:
                    rem_dcf = year_fraction(
                        eff_settle,
                        cf.accrual_end,
                        bond.day_count,
                        period_start=cf.accrual_start,
                        period_end=cf.accrual_end,
                        frequency=freq,
                    )
                    neg_accrued = DECIMAL_CTX.minus(
                        DECIMAL_CTX.multiply(
                            DECIMAL_CTX.multiply(cf.notional_remaining, cf.coupon_rate),
                            rem_dcf,
                        )
                    )
                    return neg_accrued, cf, True

                accrued_dcf = year_fraction(
                    cf.accrual_start,
                    eff_settle,
                    bond.day_count,
                    period_start=cf.accrual_start,
                    period_end=cf.accrual_end,
                    frequency=freq,
                )
                ai = DECIMAL_CTX.multiply(
                    DECIMAL_CTX.multiply(cf.notional_remaining, cf.coupon_rate),
                    accrued_dcf,
                )
                return ai, cf, False

        return ZERO, None, False

    @staticmethod
    def _future_cash_flows(
        schedule: list[CashFlow],
        settlement_date: date,
    ) -> list[tuple[CashFlow, Decimal]]:
        """Return `(cf, effective_amount)` for all cash flows strictly after settlement."""
        future: list[tuple[CashFlow, Decimal]] = []
        for cf in schedule:
            if cf.payment_date > settlement_date:
                amt = cf.principal_amount if cf.is_ex_dividend else cf.total_amount
                if amt != ZERO:
                    future.append((cf, amt))
        return future

    @staticmethod
    def price_from_yield(
        bond: BondTermSheet,
        settlement_date: date,
        ytm: Decimal,
        schedule: Optional[list[CashFlow]] = None,
        extra_holidays: tuple[date, ...] = (),
    ) -> tuple[Decimal, Decimal, Decimal, Decimal, Decimal, Decimal]:
        """Compute `(dirty, clean, accrued, mac_dur, mod_dur, convexity)` for a given `ytm`."""
        if settlement_date < bond.issue_date or settlement_date >= bond.maturity_date:
            raise ValueError(
                f"settlement_date {settlement_date} must be in [{bond.issue_date}, {bond.maturity_date})"
            )

        sched = schedule or generate_schedule(
            bond, settlement_date=settlement_date, extra_holidays=extra_holidays
        )
        ai, current_cf, _ = BondPricer.accrued_interest(bond, sched, settlement_date)
        future = BondPricer._future_cash_flows(sched, settlement_date)
        if not future:
            raise ValueError(
                f"No future cash flows remain after adjusted settlement_date {settlement_date}"
            )
        freq = BondPricer._effective_frequency(bond)
        freq_dec = Decimal(freq)
        base = DECIMAL_CTX.add(ONE, DECIMAL_CTX.divide(ytm, freq_dec))
        if base <= ZERO:
            raise ValueError(f"Yield {ytm} implies non-positive periodic compounding base {base}")

        if current_cf is not None:
            w = BondPricer._remaining_period_fraction(bond, settlement_date, current_cf)
            base_idx = current_cf.period_index
        else:
            w = ONE
            base_idx = future[0][0].period_index if future else 0

        dirty = ZERO
        weighted_time_pv = ZERO
        convexity_sum = ZERO

        for cf, amt in future:
            k = Decimal(cf.period_index - base_idx)
            period_exp = DECIMAL_CTX.add(k, w)
            df = _pow_decimal(base, -period_exp)
            pv = DECIMAL_CTX.multiply(amt, df)

            dirty = DECIMAL_CTX.add(dirty, pv)
            t_years = DECIMAL_CTX.divide(period_exp, freq_dec)
            weighted_time_pv = DECIMAL_CTX.add(
                weighted_time_pv, DECIMAL_CTX.multiply(t_years, pv)
            )
            conv_factor = DECIMAL_CTX.divide(
                DECIMAL_CTX.multiply(period_exp, DECIMAL_CTX.add(period_exp, ONE)),
                DECIMAL_CTX.multiply(DECIMAL_CTX.multiply(freq_dec, freq_dec), DECIMAL_CTX.multiply(base, base)),
            )
            convexity_sum = DECIMAL_CTX.add(convexity_sum, DECIMAL_CTX.multiply(pv, conv_factor))

        clean = DECIMAL_CTX.subtract(dirty, ai)
        if dirty <= ZERO:
            return dirty, clean, ai, ZERO, ZERO, ZERO

        mac_dur = DECIMAL_CTX.divide(weighted_time_pv, dirty)
        mod_dur = DECIMAL_CTX.divide(mac_dur, base)
        convexity = DECIMAL_CTX.divide(convexity_sum, dirty)
        return dirty, clean, ai, mac_dur, mod_dur, convexity

    @staticmethod
    def _dirty_and_deriv(
        bond: BondTermSheet,
        sched: list[CashFlow],
        settlement_date: date,
        ytm: Decimal,
    ) -> tuple[Decimal, Decimal]:
        """Return `(dirty_price, d(dirty_price)/d(ytm))` for Newton-Raphson."""
        freq = BondPricer._effective_frequency(bond)
        freq_dec = Decimal(freq)
        base = DECIMAL_CTX.add(ONE, DECIMAL_CTX.divide(ytm, freq_dec))
        _, current_cf, _ = BondPricer.accrued_interest(bond, sched, settlement_date)
        future = BondPricer._future_cash_flows(sched, settlement_date)

        if current_cf is not None:
            w = BondPricer._remaining_period_fraction(bond, settlement_date, current_cf)
            base_idx = current_cf.period_index
        else:
            w = ONE
            base_idx = future[0][0].period_index if future else 0

        dirty = ZERO
        d_dirty = ZERO
        for cf, amt in future:
            period_exp = DECIMAL_CTX.add(Decimal(cf.period_index - base_idx), w)
            df = _pow_decimal(base, -period_exp)
            pv = DECIMAL_CTX.multiply(amt, df)
            dirty = DECIMAL_CTX.add(dirty, pv)

            # d/dy (1 + y/f)^(-m) = -(m / f) * (1 + y/f)^(-(m+1)) = -(m / (f * base)) * df
            term_deriv = DECIMAL_CTX.minus(
                DECIMAL_CTX.divide(
                    DECIMAL_CTX.multiply(period_exp, pv),
                    DECIMAL_CTX.multiply(freq_dec, base),
                )
            )
            d_dirty = DECIMAL_CTX.add(d_dirty, term_deriv)
        return dirty, d_dirty

    @staticmethod
    def solve_ytm(
        bond: BondTermSheet,
        settlement_date: date,
        target_clean_price: Decimal,
        schedule: Optional[list[CashFlow]] = None,
        extra_holidays: tuple[date, ...] = (),
    ) -> tuple[Decimal, int]:
        """Solve exact YTM from `target_clean_price` via safeguarded Newton-Raphson."""
        sched = schedule or generate_schedule(
            bond, settlement_date=settlement_date, extra_holidays=extra_holidays
        )
        ai, _, _ = BondPricer.accrued_interest(bond, sched, settlement_date)
        target_dirty = DECIMAL_CTX.add(target_clean_price, ai)
        if target_dirty <= ZERO:
            raise ValueError(f"Target dirty price must be strictly positive, got {target_dirty}")
        freq = BondPricer._effective_frequency(bond)

        # Solve log-price ln(P(y)) = ln(P_target) so ultra-long / negative-yield bonds remain well-conditioned
        lo = max(Decimal("-0.50"), Decimal(str(-0.90 * freq)))
        hi = Decimal("2.0")
        guess = bond.coupon_rate if bond.coupon_rate > ZERO else Decimal("0.06")
        target_log = target_dirty.ln(DECIMAL_CTX)

        def _log_price_and_deriv(y: Decimal) -> tuple[Decimal, Decimal]:
            dirty, d_dirty = BondPricer._dirty_and_deriv(bond, sched, settlement_date, y)
            if dirty <= ZERO:
                raise ValueError(f"Non-positive dirty price {dirty} encountered at yield {y}")
            return dirty.ln(DECIMAL_CTX), DECIMAL_CTX.divide(d_dirty, dirty)

        return _safeguarded_root_find(
            fn=_log_price_and_deriv,
            target=target_log,
            lo=lo,
            hi=hi,
            x0=guess,
            min_lo=Decimal(str(-0.99 * freq)),
        )

    @staticmethod
    def solve_z_spread(
        bond: BondTermSheet,
        settlement_date: date,
        target_dirty_price: Decimal,
        curve: ZeroCurve,
        schedule: Optional[list[CashFlow]] = None,
        extra_holidays: tuple[date, ...] = (),
    ) -> Decimal:
        """Compute Z-spread (in decimal rate) over `curve` matching `target_dirty_price`."""
        sched = schedule or generate_schedule(
            bond, settlement_date=settlement_date, extra_holidays=extra_holidays
        )
        future = BondPricer._future_cash_flows(sched, settlement_date)

        # Precompute exact year times for each future cash flow (ISDA fallback for ICMA curve lookup)
        curve_dc = BondPricer._curve_day_count(bond)
        times = [
            (
                year_fraction(settlement_date, cf.payment_date, curve_dc),
                amt,
            )
            for cf, amt in future
        ]

        def _pv_and_deriv(z: Decimal) -> tuple[Decimal, Decimal]:
            pv_sum = ZERO
            dpv_sum = ZERO
            for t_yr, amt in times:
                df = curve.discount_factor(t_yr, spread=z)
                pv = DECIMAL_CTX.multiply(amt, df)
                pv_sum = DECIMAL_CTX.add(pv_sum, pv)
                dpv_sum = DECIMAL_CTX.subtract(dpv_sum, DECIMAL_CTX.multiply(t_yr, pv))
            return pv_sum, dpv_sum

        z_opt, _ = _safeguarded_root_find(
            fn=_pv_and_deriv,
            target=target_dirty_price,
            lo=Decimal("-0.50"),
            hi=Decimal("2.00"),
            x0=Decimal("0.01"),
        )
        return z_opt

    @staticmethod
    def compute_key_rate_dv01(
        bond: BondTermSheet,
        settlement_date: date,
        curve_points: Sequence[YieldCurvePoint],
        z_spread: Decimal,
        schedule: Optional[list[CashFlow]] = None,
    ) -> dict[str, Decimal]:
        """Compute partial DV01 per curve tenor node via +/-1bp central difference."""
        if not curve_points:
            return {}
        sched = schedule or generate_schedule(bond, settlement_date=settlement_date)
        future = BondPricer._future_cash_flows(sched, settlement_date)
        curve_dc = BondPricer._curve_day_count(bond)
        times = [(year_fraction(settlement_date, cf.payment_date, curve_dc), amt) for cf, amt in future]

        def _pv_on(pts: list) -> Decimal:
            c = ZeroCurve(pts)
            return sum(
                (DECIMAL_CTX.multiply(amt, c.discount_factor(t_yr, spread=z_spread)) for t_yr, amt in times),
                ZERO,
            )

        kr: dict[str, Decimal] = {}
        for idx, pt in enumerate(curve_points):
            up_pts = [
                p.model_copy(update={"zero_rate": p.zero_rate + BPS}) if i == idx else p
                for i, p in enumerate(curve_points)
            ]
            dn_pts = [
                p.model_copy(update={"zero_rate": p.zero_rate - BPS}) if i == idx else p
                for i, p in enumerate(curve_points)
            ]
            k_val = DECIMAL_CTX.divide(DECIMAL_CTX.subtract(_pv_on(dn_pts), _pv_on(up_pts)), Decimal("2"))
            kr[f"{pt.tenor_years}Y"] = k_val.quantize(Decimal("0.0000000001"))
        return kr

    @staticmethod
    def price(bond: BondTermSheet, market: MarketSnapshot) -> PricingResult:
        """Full pricing pipeline from either `quote_yield`, `quote_clean_price`, or `zero_curve`."""
        extra_hols = tuple(market.extra_holidays)
        sched = generate_schedule(
            bond, settlement_date=market.settlement_date, extra_holidays=extra_hols
        )
        future = BondPricer._future_cash_flows(sched, market.settlement_date)
        _, _, is_ex_div = BondPricer.accrued_interest(bond, sched, market.settlement_date)
        next_cpn_date = future[0][0].payment_date if future else None

        iters = 0
        z_spread_bps: Optional[Decimal] = None
        curve: Optional[ZeroCurve] = (
            ZeroCurve(market.zero_curve) if market.zero_curve else None
        )

        if market.quote_yield is not None:
            ytm = market.quote_yield
        elif market.quote_clean_price is not None:
            ytm, iters = BondPricer.solve_ytm(
                bond,
                market.settlement_date,
                market.quote_clean_price,
                schedule=sched,
                extra_holidays=extra_hols,
            )
        elif curve is not None:
            # Price directly off the zero-coupon curve, then back out implied YTM
            ai, _, _ = BondPricer.accrued_interest(bond, sched, market.settlement_date)
            curve_dirty = ZERO
            curve_dc = BondPricer._curve_day_count(bond)
            for cf, amt in future:
                t_yr = year_fraction(market.settlement_date, cf.payment_date, curve_dc)
                curve_dirty = DECIMAL_CTX.add(
                    curve_dirty, DECIMAL_CTX.multiply(amt, curve.discount_factor(t_yr))
                )
            curve_clean = DECIMAL_CTX.subtract(curve_dirty, ai)
            ytm, iters = BondPricer.solve_ytm(
                bond,
                market.settlement_date,
                curve_clean,
                schedule=sched,
                extra_holidays=extra_hols,
            )
        else:
            raise ValueError(
                "MarketSnapshot must specify quote_yield, quote_clean_price, or zero_curve"
            )

        dirty, clean, ai, mac_dur, mod_dur, conv = BondPricer.price_from_yield(
            bond, market.settlement_date, ytm, schedule=sched, extra_holidays=extra_hols
        )
        # Symmetric central-difference DV01 (price impact per 1bp yield move)
        d_up, _, _, _, _, _ = BondPricer.price_from_yield(
            bond, market.settlement_date, DECIMAL_CTX.add(ytm, BPS), schedule=sched, extra_holidays=extra_hols
        )
        d_dn, _, _, _, _, _ = BondPricer.price_from_yield(
            bond, market.settlement_date, DECIMAL_CTX.subtract(ytm, BPS), schedule=sched, extra_holidays=extra_hols
        )
        dv01 = DECIMAL_CTX.divide(DECIMAL_CTX.subtract(d_dn, d_up), Decimal("2"))

        if curve is not None:
            z_dec = BondPricer.solve_z_spread(
                bond, market.settlement_date, dirty, curve, schedule=sched
            )
            z_spread_bps = DECIMAL_CTX.multiply(z_dec, Decimal("10000"))
            kr_dv01 = BondPricer.compute_key_rate_dv01(
                bond, market.settlement_date, market.zero_curve, z_dec, sched
            )
        else:
            kr_dv01 = {}

        return PricingResult(
            bond_id=bond.bond_id,
            settlement_date=market.settlement_date,
            ytm=ytm.quantize(Decimal("0.0000000001")),
            clean_price=clean.quantize(Decimal("0.0000000001")),
            dirty_price=dirty.quantize(Decimal("0.0000000001")),
            accrued_interest=ai.quantize(Decimal("0.0000000001")),
            macaulay_duration=mac_dur.quantize(Decimal("0.0000000001")),
            modified_duration=mod_dur.quantize(Decimal("0.0000000001")),
            convexity=conv.quantize(Decimal("0.0000000001")),
            dv01=dv01.quantize(Decimal("0.0000000001")),
            z_spread_bps=z_spread_bps.quantize(Decimal("0.000001")) if z_spread_bps is not None else None,
            key_rate_dv01=kr_dv01,
            cash_flows_remaining=len(future),
            next_coupon_date=next_cpn_date,
            is_ex_dividend=is_ex_div,
            solver_iterations=iters,
        )
