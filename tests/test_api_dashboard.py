"""Regression tests for interactive workbench HTML, REST API routes, and edge-case handling."""

from __future__ import annotations

import asyncio
import json
from datetime import date
from decimal import Decimal

from yubi_bond_engine.api import app
from yubi_bond_engine.models import BondTermSheet, DayCountConvention, Frequency, MarketSnapshot
from yubi_bond_engine.pricer import BondPricer


async def _asgi_request(
    method: str, path: str, raw_body: bytes = b""
) -> tuple[int, dict[str, str], bytes]:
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
    sent_body = False
    status_code = 500
    resp_headers: dict[str, str] = {}
    chunks: list[bytes] = []

    async def receive() -> dict:
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": raw_body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: dict) -> None:
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = message["status"]
            resp_headers.update(
                {k.decode("latin1").lower(): v.decode("latin1") for k, v in message.get("headers", [])}
            )
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))

    await app(scope, receive, send)
    return status_code, resp_headers, b"".join(chunks)


def test_dashboard_html_routes_and_form_structure() -> None:
    for route in ("/", "/workbench", "/report"):
        status, headers, body = asyncio.run(_asgi_request("GET", route))
        assert status == 200
        assert "text/html" in headers.get("content-type", "")
        html_text = body.decode("utf-8")
        assert "Yubi High-Precision Bond Pricing" in html_text

    _, wb_headers, wb_body = asyncio.run(_asgi_request("GET", "/"))
    assert "no-store" in wb_headers.get("cache-control", "")
    wb_html = wb_body.decode("utf-8")
    assert 'id="pricing-form"' in wb_html
    assert 'id="calc-btn"' in wb_html
    assert 'id="error-box"' in wb_html
    assert 'id="echo-box"' in wb_html
    assert 'id="status-line"' in wb_html
    assert 'addEventListener("click", runPrice)' in wb_html
    assert 'addEventListener("submit", runPrice)' in wb_html
    assert 'cache: "no-store"' in wb_html
    assert 'clearOutputs("Calculation failed' in wb_html
    assert "innerHTML" not in wb_html  # Safe DOM textContent rendering prevents XSS


def test_api_price_matches_decimal_engine_across_updates() -> None:
    payload_a = {
        "bond": {
            "bond_id": "PLAYGROUND-BOND",
            "issuer": "Yubi Interactive Workbench",
            "face_value": "100.00",
            "issue_date": "2024-08-14",
            "maturity_date": "2034-08-14",
            "coupon_type": "FIXED",
            "coupon_rate": "0.0718",
            "frequency": 2,
            "day_count": "ACT/ACT ICMA",
        },
        "market": {"settlement_date": "2026-12-06", "quote_yield": "0.0695"},
    }
    payload_b = {
        "bond": {**payload_a["bond"], "coupon_rate": "0.0850"},
        "market": {"settlement_date": "2026-12-06", "quote_yield": "0.0720"},
    }

    st_a, _, raw_a = asyncio.run(_asgi_request("POST", "/api/price", json.dumps(payload_a).encode()))
    st_b, _, raw_b = asyncio.run(_asgi_request("POST", "/api/price", json.dumps(payload_b).encode()))
    assert st_a == 200 and st_b == 200

    res_a = json.loads(raw_a.decode())
    res_b = json.loads(raw_b.decode())
    assert Decimal(res_b["clean_price"]) > Decimal(res_a["clean_price"])

    expected_b = BondPricer.price(
        BondTermSheet.model_validate(payload_b["bond"]),
        MarketSnapshot.model_validate(payload_b["market"]),
    )
    assert Decimal(res_b["clean_price"]) == expected_b.clean_price
    assert Decimal(res_b["dirty_price"]) == expected_b.dirty_price
    assert Decimal(res_b["dv01"]) == expected_b.dv01


def test_api_price_changes_across_every_input_dimension_and_repeat_consistency() -> None:
    base = {
        "bond": {
            "bond_id": "PLAYGROUND-BOND",
            "issuer": "Yubi Interactive Workbench",
            "face_value": "100.00",
            "issue_date": "2024-08-14",
            "maturity_date": "2034-08-14",
            "coupon_type": "FIXED",
            "coupon_rate": "0.0718",
            "frequency": 2,
            "day_count": "ACT/ACT ICMA",
        },
        "market": {"settlement_date": "2026-12-06", "quote_yield": "0.0695"},
    }

    def _call(payload: dict) -> dict:
        st, hdrs, raw = asyncio.run(_asgi_request("POST", "/api/price", json.dumps(payload).encode()))
        assert st == 200
        assert "no-store" in hdrs.get("cache-control", "")
        return json.loads(raw.decode())

    r_base = _call(base)
    # 1. Repeat with unchanged inputs -> identical outputs
    r_repeat = _call(base)
    for k in ("clean_price", "dirty_price", "accrued_interest", "macaulay_duration", "modified_duration", "convexity", "dv01"):
        assert r_repeat[k] == r_base[k]

    # 2. Change coupon rate individually
    r_cpn = _call({**base, "bond": {**base["bond"], "coupon_rate": "0.0900"}})
    assert Decimal(r_cpn["clean_price"]) > Decimal(r_base["clean_price"])
    assert Decimal(r_cpn["accrued_interest"]) > Decimal(r_base["accrued_interest"])
    assert r_cpn["evaluated_inputs"]["coupon_rate"] == "0.0900"

    # 3. Change yield individually
    r_ytm = _call({**base, "market": {**base["market"], "quote_yield": "0.0850"}})
    assert Decimal(r_ytm["clean_price"]) < Decimal(r_base["clean_price"])
    assert r_ytm["accrued_interest"] == r_base["accrued_interest"]

    # 4. Change settlement date individually
    r_settle = _call({**base, "market": {**base["market"], "settlement_date": "2027-01-15"}})
    assert r_settle["accrued_interest"] != r_base["accrued_interest"]
    assert r_settle["dirty_price"] != r_base["dirty_price"]

    # 5. Change maturity date individually
    r_mat = _call({**base, "bond": {**base["bond"], "maturity_date": "2030-08-14"}})
    assert r_mat["cash_flows_remaining"] < r_base["cash_flows_remaining"]
    assert Decimal(r_mat["modified_duration"]) < Decimal(r_base["modified_duration"])
    assert r_mat["evaluated_inputs"]["maturity_date"] == "2030-08-14"


def test_api_readable_errors_on_malformed_and_invalid_inputs() -> None:
    # Malformed JSON
    st1, _, raw1 = asyncio.run(_asgi_request("POST", "/api/price", b"{bad json"))
    assert st1 == 400
    assert "Malformed JSON" in json.loads(raw1.decode())["error"]

    # Non-object JSON
    st2, _, raw2 = asyncio.run(_asgi_request("POST", "/api/price", b"[]"))
    assert st2 == 400
    assert "must be an object" in json.loads(raw2.decode())["error"]

    # Missing required top-level key
    st3, _, raw3 = asyncio.run(_asgi_request("POST", "/api/price", json.dumps({"bond": {}}).encode()))
    assert st3 == 400
    assert "Missing required field" in json.loads(raw3.decode())["error"]

    # Invalid maturity <= issue_date
    bad_dates = {
        "bond": {
            "bond_id": "BAD",
            "issuer": "Yubi",
            "issue_date": "2028-01-01",
            "maturity_date": "2026-01-01",
            "coupon_rate": "0.07",
            "frequency": 2,
        },
        "market": {"settlement_date": "2027-01-01", "quote_yield": "0.07"},
    }
    st4, _, raw4 = asyncio.run(_asgi_request("POST", "/api/price", json.dumps(bad_dates).encode()))
    assert st4 == 400
    assert "maturity_date must be strictly after issue_date" in json.loads(raw4.decode())["error"]


def test_api_elasticity_preserves_zero_yield() -> None:
    payload = {
        "bond": {
            "bond_id": "ZERO-Y-ELAS",
            "issuer": "Yubi",
            "face_value": "100.0",
            "issue_date": "2025-01-15",
            "maturity_date": "2030-01-15",
            "coupon_rate": "0.05",
            "frequency": 2,
            "day_count": DayCountConvention.ACT_ACT_ICMA.value,
        },
        "market": {"settlement_date": "2026-12-06", "quote_yield": "0.00"},
        "demand": {
            "model": "ISOELASTIC",
            "supply_target": "500.0",
            "reference_price": "100.0",
            "base_demand": "600.0",
            "price_elasticity": "-2.5",
        },
    }
    st, _, raw = asyncio.run(_asgi_request("POST", "/api/elasticity", json.dumps(payload).encode()))
    assert st == 200
    data = json.loads(raw.decode())
    # Regression: quote_yield == 0 must not fall back to 0.07
    assert Decimal(data["at_quote"]["ytm"]) == Decimal("0")
    assert Decimal(data["at_quote"]["yield_elasticity"]) == Decimal("0")
