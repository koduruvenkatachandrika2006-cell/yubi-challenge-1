"""Adversarial edge-case, randomized property-based invariant, and API tests."""

import asyncio
import json
import random
from datetime import date, timedelta
from decimal import Decimal

import pytest
from pydantic import ValidationError

from yubi_bond_engine.api import app
from yubi_bond_engine.models import (
    BondTermSheet,
    BusinessDayConvention,
    CouponType,
    DayCountConvention,
    Frequency,
    HolidayCalendarName,
    MarketSnapshot,
)
from yubi_bond_engine.pricer import BondPricer
from yubi_bond_engine.schedule import generate_schedule


def test_adversarial_100y_negative_and_distressed_yields() -> None:
    century_bond = BondTermSheet(
        bond_id="CENTURY-100Y",
        issuer="Ultra-Long Sovereign",
        face_value=Decimal("100"),
        issue_date=date(2024, 2, 29),
        maturity_date=date(2124, 2, 29),
        coupon_rate=Decimal("0.045"),
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    settle = date(2026, 2, 28)

    # Negative yield (-2.0%) and severe distressed yield (+95.0%)
    for extreme_y in [Decimal("-0.02"), Decimal("0.95")]:
        res = BondPricer.price(
            century_bond, MarketSnapshot(settlement_date=settle, quote_yield=extreme_y)
        )
        solved_y, _ = BondPricer.solve_ytm(century_bond, settle, res.clean_price)
        assert abs(solved_y - extreme_y) < Decimal("1e-8")
        assert res.convexity > Decimal("0")


def test_adjusted_final_payment_date_guard() -> None:
    # 2030-08-31 is Saturday; MODIFIED_FOLLOWING rolls backward to Friday 2030-08-30
    bond = BondTermSheet(
        bond_id="ROLL-MAT",
        issuer="Test",
        issue_date=date(2025, 8, 31),
        maturity_date=date(2030, 8, 31),
        coupon_rate=Decimal("0.06"),
        frequency=Frequency.ANNUAL,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        calendar=HolidayCalendarName.WEEKEND_ONLY,
    )
    with pytest.raises(ValueError, match="No future cash flows"):
        BondPricer.price(
            bond, MarketSnapshot(settlement_date=date(2030, 8, 30), quote_yield=Decimal("0.06"))
        )


def test_randomized_out_of_sample_invariants() -> None:
    """Dynamically generate 100 unseen bonds and assert universal pricing invariants."""
    rng = random.Random(20261206)
    day_counts = list(DayCountConvention)
    freqs = [Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY]

    for i in range(100):
        years = rng.randint(2, 25)
        issue = date(2022, 1, 1) + timedelta(days=rng.randint(0, 500))
        maturity = date(issue.year + years, issue.month, min(issue.day, 28))
        settle = issue + timedelta(days=rng.randint(30, (maturity - issue).days - 60))
        coupon = Decimal(str(round(rng.uniform(0.01, 0.14), 4)))
        ytm = Decimal(str(round(rng.uniform(0.01, 0.18), 4)))

        bond = BondTermSheet(
            bond_id=f"RAND-{i}",
            issuer="Dynamic Generator",
            face_value=Decimal("100"),
            issue_date=issue,
            maturity_date=maturity,
            coupon_type=CouponType.FIXED,
            coupon_rate=coupon,
            frequency=rng.choice(freqs),
            day_count=rng.choice(day_counts),
        )
        res = BondPricer.price(bond, MarketSnapshot(settlement_date=settle, quote_yield=ytm))

        # 1. Clean-dirty parity
        assert abs(res.dirty_price - (res.clean_price + res.accrued_interest)) <= Decimal("1e-9")
        # 2. Strict monotonicity & positive convexity
        _, c_up, _, _, _, _ = BondPricer.price_from_yield(bond, settle, ytm + Decimal("0.0025"))
        _, c_dn, _, _, _, _ = BondPricer.price_from_yield(bond, settle, ytm - Decimal("0.0025"))
        assert c_dn > res.clean_price > c_up
        assert (c_dn + c_up - Decimal("2") * res.clean_price) > Decimal("0")
        # 3. Round-trip YTM convergence
        solved_y, _ = BondPricer.solve_ytm(bond, settle, res.clean_price)
        assert abs(solved_y - ytm) < Decimal("1e-8")
        # 4. Principal conservation
        sched = generate_schedule(bond)
        assert sum((cf.principal_amount for cf in sched), Decimal("0")) == bond.face_value


async def _asgi_call(method: str, path: str, payload: dict | None = None) -> tuple[int, bytes]:
    body = json.dumps(payload).encode("utf-8") if payload is not None else b""
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
    }
    received = False
    status_code = 500
    chunks: list[bytes] = []

    async def receive() -> dict:
        nonlocal received
        if not received:
            received = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: dict) -> None:
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = message["status"]
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))

    await app(scope, receive, send)
    return status_code, b"".join(chunks)


def test_starlette_api_endpoints() -> None:
    st_h, _ = asyncio.run(_asgi_call("GET", "/health"))
    st_i, _ = asyncio.run(_asgi_call("GET", "/"))
    assert st_h == 200
    assert st_i == 200

    st_p, raw_p = asyncio.run(
        _asgi_call(
            "POST",
            "/api/price",
            {
                "bond": {
                    "bond_id": "API-TEST",
                    "issuer": "Yubi",
                    "face_value": "100.0",
                    "issue_date": "2024-08-14",
                    "maturity_date": "2034-08-14",
                    "coupon_rate": "0.0718",
                    "frequency": 2,
                    "day_count": "ACT/ACT ICMA",
                },
                "market": {"settlement_date": "2026-12-06", "quote_yield": "0.0695"},
            },
        )
    )
    assert st_p == 200
    data = json.loads(raw_p.decode("utf-8"))
    assert Decimal(data["clean_price"]) > Decimal("100")

    st_s, raw_s = asyncio.run(
        _asgi_call(
            "POST",
            "/api/schedule",
            {
                "bond": {
                    "bond_id": "API-SCHED",
                    "issuer": "Yubi",
                    "face_value": "100.0",
                    "issue_date": "2025-01-15",
                    "maturity_date": "2027-01-15",
                    "coupon_rate": "0.08",
                    "frequency": 2,
                }
            },
        )
    )
    assert st_s == 200
    assert len(json.loads(raw_s.decode("utf-8"))) == 4

    st_e, raw_e = asyncio.run(
        _asgi_call(
            "POST",
            "/api/elasticity",
            {
                "bond": {
                    "bond_id": "API-ELAS",
                    "issuer": "Yubi",
                    "face_value": "100.0",
                    "issue_date": "2025-01-15",
                    "maturity_date": "2030-01-15",
                    "coupon_rate": "0.08",
                    "frequency": 2,
                },
                "market": {"settlement_date": "2026-12-06", "quote_yield": "0.075"},
                "demand": {
                    "model": "LOGISTIC",
                    "supply_target": "500.0",
                    "reference_price": "100.0",
                    "max_demand": "1200.0",
                    "reservation_price": "101.0",
                    "logistic_slope": "0.5",
                },
            },
        )
    )
    assert st_e == 200
    elas_data = json.loads(raw_e.decode("utf-8"))
    assert abs(Decimal(elas_data["market_clearing"]["oversubscription_ratio"]) - Decimal("1")) < Decimal("1e-3")

    st_bad, _ = asyncio.run(_asgi_call("POST", "/api/price", {"bond": {}, "market": {}}))
    assert st_bad == 400


def test_frozen_model_immutability() -> None:
    bond = BondTermSheet(
        bond_id="FROZEN",
        issuer="Yubi",
        issue_date=date(2025, 1, 1),
        maturity_date=date(2030, 1, 1),
        coupon_rate=Decimal("0.07"),
    )
    with pytest.raises(ValidationError):
        bond.coupon_rate = Decimal("0.09")  # type: ignore[misc]

    from yubi_bond_engine.models import YieldCurvePoint
    res = BondPricer.price(
        bond,
        MarketSnapshot(
            settlement_date=date(2026, 1, 1),
            quote_yield=Decimal("0.07"),
            zero_curve=(YieldCurvePoint(tenor_years=Decimal("5"), zero_rate=Decimal("0.065")),),
        ),
    )
    assert "5Y" in res.key_rate_dv01
    with pytest.raises(TypeError):
        res.key_rate_dv01["5Y"] = Decimal("999")  # type: ignore[index]
