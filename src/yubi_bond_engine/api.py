"""Lightweight Starlette REST API and live interactive pricing workbench."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

from yubi_bond_engine.models import BondTermSheet, DemandCurveSpec, MarketSnapshot
from yubi_bond_engine.pricer import BondPricer
from yubi_bond_engine.elasticity import DemandElasticityEngine
from yubi_bond_engine.schedule import generate_schedule

_PLAYGROUND_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1"/>
  <title>Yubi Bond Pricing Workbench</title>
  <style>
    body{font-family:system-ui,-apple-system,sans-serif;background:#0f172a;color:#f8fafc;margin:0;padding:24px}
    .wrap{max-width:1040px;margin:0 auto}
    h1{margin:0 0 6px;font-size:1.5rem}
    .sub{color:#94a3b8;margin-bottom:20px;font-size:.9rem}
    .grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}
    .card{background:#1e293b;border:1px solid #334155;border-radius:10px;padding:18px}
    label{display:block;font-size:.8rem;color:#94a3b8;margin:10px 0 4px}
    input,select{width:100%;padding:8px 10px;border-radius:6px;border:1px solid #475569;background:#0f172a;color:#f8fafc;box-sizing:border-box}
    button{margin-top:16px;width:100%;padding:10px;border:0;border-radius:8px;background:#0284c7;color:#fff;font-weight:700;cursor:pointer}
    button:hover{background:#0369a1}
    .metric{display:flex;justify-content:space-between;padding:8px 0;border-bottom:1px solid #334155}
    .metric span:last-child{font-weight:700;color:#38bdf8}
    @media(max-width:760px){.grid{grid-template-columns:1fr}}
  </style>
</head>
<body>
<div class="wrap">
  <h1>Yubi High-Precision Bond Pricing Workbench</h1>
  <div class="sub">Interactive Decimal Pricing, Risk Sensitivities &amp; Demand Elasticity Explorer</div>
  <div class="grid">
    <div class="card">
      <h3>Bond Term Sheet &amp; Market Quote</h3>
      <label>Coupon Rate (decimal, e.g. 0.0718)</label>
      <input id="coupon" value="0.0718"/>
      <label>Yield to Maturity (decimal, e.g. 0.0695)</label>
      <input id="ytm" value="0.0695"/>
      <label>Maturity Date</label>
      <input id="mat" type="date" value="2034-08-14"/>
      <label>Settlement Date</label>
      <input id="settle" type="date" value="2026-12-06"/>
      <label>Day-Count Convention</label>
      <select id="dc">
        <option value="ACT/ACT ICMA">ACT/ACT ICMA</option>
        <option value="ACT/365F">ACT/365F</option>
        <option value="ACT/360">ACT/360</option>
        <option value="ACT/ACT ISDA">ACT/ACT ISDA</option>
        <option value="30/360 US">30/360 US</option>
        <option value="30E/360">30E/360</option>
      </select>
      <label>Frequency</label>
      <select id="freq">
        <option value="2">Semi-Annual (2)</option>
        <option value="1">Annual (1)</option>
        <option value="4">Quarterly (4)</option>
        <option value="12">Monthly (12)</option>
      </select>
      <button onclick="runPrice()">Calculate Deterministic Price</button>
    </div>
    <div class="card">
      <h3>Deterministic Output (34-Digit Decimal)</h3>
      <div id="out">Click "Calculate Deterministic Price" to evaluate.</div>
    </div>
  </div>
</div>
<script>
async function runPrice(){
  const payload = {
    bond: {
      bond_id: "PLAYGROUND-BOND",
      issuer: "Yubi Interactive Workbench",
      face_value: "100.00",
      issue_date: "2024-08-14",
      maturity_date: document.getElementById("mat").value,
      coupon_type: "FIXED",
      coupon_rate: document.getElementById("coupon").value,
      frequency: Number(document.getElementById("freq").value),
      day_count: document.getElementById("dc").value
    },
    market: {
      settlement_date: document.getElementById("settle").value,
      quote_yield: document.getElementById("ytm").value
    }
  };
  const r = await fetch("/api/price", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(payload)});
  const d = await r.json();
  if(!r.ok){ document.getElementById("out").innerText = JSON.stringify(d, null, 2); return; }
  const rows = [
    ["Clean Price", d.clean_price],
    ["Dirty Price", d.dirty_price],
    ["Accrued Interest", d.accrued_interest],
    ["Macaulay Duration", d.macaulay_duration + " yrs"],
    ["Modified Duration", d.modified_duration],
    ["Convexity", d.convexity],
    ["DV01 (per 1bp)", d.dv01],
    ["Cash Flows Remaining", d.cash_flows_remaining],
    ["Next Coupon Date", d.next_coupon_date]
  ];
  document.getElementById("out").innerHTML = rows.map(([k,v]) => `<div class="metric"><span>${k}</span><span>${v}</span></div>`).join("");
}
runPrice();
</script>
</body>
</html>
"""


async def index(_request: Request) -> HTMLResponse:
    report_path = Path("output/dashboard.html")
    if report_path.exists():
        # Serve interactive workbench on /workbench and full analytics report on /report
        return HTMLResponse(_PLAYGROUND_HTML)
    return HTMLResponse(_PLAYGROUND_HTML)


async def health(_request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "engine": "yubi-bond-engine", "precision_digits": 34})


async def api_price(request: Request) -> JSONResponse:
    try:
        body = await request.json()
        bond = BondTermSheet.model_validate(body["bond"])
        market = MarketSnapshot.model_validate(body["market"])
        result = BondPricer.price(bond, market)
        return JSONResponse(result.model_dump(mode="json"))
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def api_schedule(request: Request) -> JSONResponse:
    try:
        body = await request.json()
        bond = BondTermSheet.model_validate(body["bond"])
        sched = generate_schedule(bond)
        return JSONResponse([cf.model_dump(mode="json") for cf in sched])
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


async def api_elasticity(request: Request) -> JSONResponse:
    try:
        body = await request.json()
        bond = BondTermSheet.model_validate(body["bond"])
        market = MarketSnapshot.model_validate(body["market"])
        spec = DemandCurveSpec.model_validate(body["demand"])
        clearing = DemandElasticityEngine.solve_market_clearing(bond, market.settlement_date, spec)
        ytm = market.quote_yield or Decimal("0.07")
        at_quote = DemandElasticityEngine.evaluate_at_yield(bond, market.settlement_date, ytm, spec)
        return JSONResponse(
            {
                "at_quote": at_quote.model_dump(mode="json"),
                "market_clearing": clearing.model_dump(mode="json"),
            }
        )
    except Exception as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)


app = Starlette(
    routes=[
        Route("/", index, methods=["GET"]),
        Route("/health", health, methods=["GET"]),
        Route("/api/price", api_price, methods=["POST"]),
        Route("/api/schedule", api_schedule, methods=["POST"]),
        Route("/api/elasticity", api_elasticity, methods=["POST"]),
    ]
)
