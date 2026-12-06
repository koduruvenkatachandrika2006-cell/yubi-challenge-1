"""Lightweight Starlette REST API and live interactive pricing workbench."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

from yubi_bond_engine.elasticity import DemandElasticityEngine
from yubi_bond_engine.models import BondTermSheet, DemandCurveSpec, MarketSnapshot
from yubi_bond_engine.pricer import BondPricer
from yubi_bond_engine.schedule import generate_schedule

_NO_CACHE_HEADERS = {
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "Pragma": "no-cache",
    "Expires": "0",
}

_PLAYGROUND_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1"/>
  <title>Yubi Bond Pricing Workbench</title>
  <style>
    :root{--bg:#0f172a;--card:#1e293b;--border:#334155;--text:#f8fafc;--muted:#94a3b8;--accent:#38bdf8;--err:#ef4444;--ok:#10b981}
    *{box-sizing:border-box}
    body{font-family:system-ui,-apple-system,sans-serif;background:var(--bg);color:var(--text);margin:0;padding:24px}
    .wrap{max-width:1080px;margin:0 auto}
    .topbar{display:flex;justify-content:space-between;align-items:flex-start;gap:12px;flex-wrap:wrap;margin-bottom:20px}
    h1{margin:0 0 6px;font-size:1.5rem}
    .sub{color:var(--muted);font-size:.9rem}
    .navlink{color:var(--accent);text-decoration:none;font-size:.88rem;font-weight:600;border:1px solid var(--border);padding:7px 12px;border-radius:8px}
    .navlink:hover{background:var(--card)}
    .grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}
    .card{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:18px}
    .row2{display:grid;grid-template-columns:1fr 1fr;gap:10px}
    label{display:block;font-size:.8rem;color:var(--muted);margin:10px 0 4px}
    input,select{width:100%;padding:8px 10px;border-radius:6px;border:1px solid #475569;background:var(--bg);color:var(--text);font-size:.92rem}
    input:disabled{opacity:.55;cursor:not-allowed}
    button{margin-top:16px;width:100%;padding:11px;border:0;border-radius:8px;background:#0284c7;color:#fff;font-weight:700;font-size:.95rem;cursor:pointer;transition:background .15s}
    button:hover:not(:disabled){background:#0369a1}
    button:disabled{opacity:.65;cursor:wait}
    .metric{display:flex;justify-content:space-between;padding:8px 0;border-bottom:1px solid var(--border)}
    .metric span:last-child{font-weight:700;color:var(--accent)}
    .echo-box{margin-bottom:10px;padding:8px 10px;border-radius:6px;background:rgba(15,23,42,.75);border:1px solid var(--border);font-size:.78rem;color:var(--muted);line-height:1.45}
    .error-box{display:none;margin-bottom:12px;padding:10px 12px;border-radius:8px;background:rgba(239,68,68,.15);border:1px solid rgba(239,68,68,.55);color:#fecaca;font-size:.86rem;line-height:1.4;white-space:pre-wrap}
    .status-line{font-size:.8rem;color:var(--muted);margin-bottom:10px;min-height:18px}
    .status-line.ok{color:#34d399}
    .status-line.dirty{color:#fbbf24}
    .placeholder{color:var(--muted);font-size:.88rem;padding:12px 0}
    @media(max-width:780px){.grid,.row2{grid-template-columns:1fr}}
  </style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div>
      <h1>Yubi High-Precision Bond Pricing Workbench</h1>
      <div class="sub">Interactive 34-Digit Decimal Pricing, Risk Sensitivities &amp; Schedule Explorer</div>
    </div>
    <a class="navlink" href="/report">Portfolio Analytics Report &rarr;</a>
  </div>
  <div class="grid">
    <form id="pricing-form" class="card" novalidate>
      <h3 style="margin-top:0">Bond Term Sheet &amp; Market Quote</h3>
      <div class="row2">
        <div>
          <label for="face">Face Value</label>
          <input id="face" name="face" type="text" inputmode="decimal" value="100.00"/>
        </div>
        <div>
          <label for="ctype">Coupon Type</label>
          <select id="ctype" name="ctype">
            <option value="FIXED">FIXED</option>
            <option value="ZERO_COUPON">ZERO_COUPON</option>
          </select>
        </div>
      </div>
      <div class="row2">
        <div>
          <label for="coupon">Coupon Rate (decimal, e.g. 0.0718)</label>
          <input id="coupon" name="coupon" type="text" inputmode="decimal" value="0.0718"/>
        </div>
        <div>
          <label for="ytm">Yield to Maturity (decimal, e.g. 0.0695)</label>
          <input id="ytm" name="ytm" type="text" inputmode="decimal" value="0.0695"/>
        </div>
      </div>
      <div class="row2">
        <div>
          <label for="issue">Issue Date</label>
          <input id="issue" name="issue" type="date" value="2024-08-14"/>
        </div>
        <div>
          <label for="mat">Maturity Date</label>
          <input id="mat" name="mat" type="date" value="2034-08-14"/>
        </div>
      </div>
      <label for="settle">Settlement Date</label>
      <input id="settle" name="settle" type="date" value="2026-12-06"/>
      <div class="row2">
        <div>
          <label for="dc">Day-Count Convention</label>
          <select id="dc" name="dc">
            <option value="ACT/ACT ICMA">ACT/ACT ICMA</option>
            <option value="ACT/365F">ACT/365F</option>
            <option value="ACT/360">ACT/360</option>
            <option value="ACT/ACT ISDA">ACT/ACT ISDA</option>
            <option value="30/360 US">30/360 US</option>
            <option value="30E/360">30E/360</option>
          </select>
        </div>
        <div>
          <label for="freq">Frequency</label>
          <select id="freq" name="freq">
            <option value="2">Semi-Annual (2)</option>
            <option value="1">Annual (1)</option>
            <option value="4">Quarterly (4)</option>
            <option value="12">Monthly (12)</option>
            <option value="0">Zero Coupon (0)</option>
          </select>
        </div>
      </div>
      <button id="calc-btn" type="button">Calculate Deterministic Price</button>
    </form>
    <div class="card">
      <h3 style="margin-top:0">Deterministic Output (34-Digit Decimal)</h3>
      <div id="status-line" class="status-line">Ready.</div>
      <div id="error-box" class="error-box" role="alert"></div>
      <div id="echo-box" class="echo-box" style="display:none"></div>
      <div id="out" class="placeholder">Click "Calculate Deterministic Price" to evaluate.</div>
    </div>
  </div>
</div>
<script>
(function () {
  var isSubmitting = false;

  function clearOutputs(placeholderMsg) {
    var out = document.getElementById("out");
    var echo = document.getElementById("echo-box");
    out.textContent = placeholderMsg || "";
    out.className = "placeholder";
    echo.textContent = "";
    echo.style.display = "none";
  }

  function showError(msg) {
    var box = document.getElementById("error-box");
    var status = document.getElementById("status-line");
    clearOutputs("Calculation failed — fix the input or API error above.");
    box.textContent = msg;
    box.style.display = "block";
    status.textContent = "Validation or API error.";
    status.className = "status-line";
  }

  function clearError() {
    var box = document.getElementById("error-box");
    box.textContent = "";
    box.style.display = "none";
  }

  function readFormValues() {
    return {
      face: document.getElementById("face").value.trim(),
      ctype: document.getElementById("ctype").value,
      coupon: document.getElementById("coupon").value.trim(),
      ytm: document.getElementById("ytm").value.trim(),
      issue: document.getElementById("issue").value.trim(),
      mat: document.getElementById("mat").value.trim(),
      settle: document.getElementById("settle").value.trim(),
      dc: document.getElementById("dc").value,
      freq: Number(document.getElementById("freq").value)
    };
  }

  function validateInputs(v) {
    var faceNum = Number(v.face);
    if (!v.face || !Number.isFinite(faceNum) || faceNum <= 0) {
      return "Face Value must be a positive number (e.g., 100.00).";
    }
    var couponNum = Number(v.coupon);
    if (!v.coupon || !Number.isFinite(couponNum) || couponNum < -0.5 || couponNum > 2.0) {
      return "Coupon Rate must be a decimal between -0.5 and 2.0 (e.g., 0.0718 for 7.18%).";
    }
    if (v.ctype === "ZERO_COUPON" && couponNum !== 0) {
      return "ZERO_COUPON bonds must have Coupon Rate equal to 0.";
    }
    if (v.ctype !== "ZERO_COUPON" && v.freq === 0) {
      return "FIXED coupon bonds require a non-zero payment frequency (1, 2, 4, or 12).";
    }
    var ytmNum = Number(v.ytm);
    if (!v.ytm || !Number.isFinite(ytmNum) || ytmNum < -0.5 || ytmNum > 5.0) {
      return "Yield to Maturity must be a decimal between -0.5 and 5.0 (e.g., 0.0695 for 6.95%).";
    }
    if (!v.issue || !v.mat || !v.settle) {
      return "Issue Date, Maturity Date, and Settlement Date are all required.";
    }
    if (v.mat <= v.issue) {
      return "Maturity Date must be strictly after Issue Date (" + v.issue + ").";
    }
    if (v.settle < v.issue || v.settle >= v.mat) {
      return "Settlement Date must be on/after Issue Date (" + v.issue + ") and strictly before Maturity Date (" + v.mat + ").";
    }
    return null;
  }

  function renderMetrics(d, payload) {
    var echo = document.getElementById("echo-box");
    var ev = d.evaluated_inputs || {};
    echo.textContent =
      "Evaluated: Face " + (ev.face_value || payload.bond.face_value) +
      " | Coupon " + (ev.coupon_rate || payload.bond.coupon_rate) +
      " | YTM " + d.ytm +
      " | Settle " + d.settlement_date +
      " | Mat " + (ev.maturity_date || payload.bond.maturity_date) +
      " | " + (ev.day_count || payload.bond.day_count) +
      " | Freq " + String(ev.frequency !== undefined ? ev.frequency : payload.bond.frequency);
    echo.style.display = "block";

    var out = document.getElementById("out");
    out.className = "";
    out.textContent = "";
    var rows = [
      ["Clean Price", d.clean_price],
      ["Dirty Price", d.dirty_price],
      ["Accrued Interest", d.accrued_interest],
      ["Macaulay Duration", d.macaulay_duration + " yrs"],
      ["Modified Duration", d.modified_duration],
      ["Convexity", d.convexity],
      ["DV01 (per 1bp)", d.dv01],
      ["Cash Flows Remaining", String(d.cash_flows_remaining)],
      ["Next Coupon Date", d.next_coupon_date || "N/A"]
    ];
    rows.forEach(function (pair) {
      var div = document.createElement("div");
      div.className = "metric";
      var kSpan = document.createElement("span");
      kSpan.textContent = pair[0];
      var vSpan = document.createElement("span");
      vSpan.textContent = pair[1];
      div.appendChild(kSpan);
      div.appendChild(vSpan);
      out.appendChild(div);
    });
  }

  function syncCouponTypeUI() {
    var ctype = document.getElementById("ctype").value;
    var couponEl = document.getElementById("coupon");
    var freqEl = document.getElementById("freq");
    if (ctype === "ZERO_COUPON") {
      couponEl.value = "0";
      couponEl.disabled = true;
      freqEl.value = "0";
    } else {
      couponEl.disabled = false;
      if (freqEl.value === "0") {
        freqEl.value = "2";
      }
    }
  }

  function markInputsDirty() {
    var status = document.getElementById("status-line");
    status.textContent = "Inputs changed — click Calculate Deterministic Price to update.";
    status.className = "status-line dirty";
  }

  async function runPrice(evt) {
    if (evt && typeof evt.preventDefault === "function") {
      evt.preventDefault();
    }
    if (isSubmitting) {
      return;
    }

    clearError();
    var v = readFormValues();
    var validationError = validateInputs(v);
    if (validationError) {
      showError(validationError);
      return;
    }

    var btn = document.getElementById("calc-btn");
    var status = document.getElementById("status-line");
    isSubmitting = true;
    btn.disabled = true;
    btn.textContent = "Calculating...";
    clearOutputs("Calculating fresh deterministic price from /api/price...");
    status.textContent = "Evaluating deterministic 34-digit Decimal price...";
    status.className = "status-line";

    var t0 = performance.now();
    try {
      var payload = {
        bond: {
          bond_id: "PLAYGROUND-BOND",
          issuer: "Yubi Interactive Workbench",
          face_value: v.face,
          issue_date: v.issue,
          maturity_date: v.mat,
          coupon_type: v.ctype,
          coupon_rate: v.coupon,
          frequency: v.freq,
          day_count: v.dc
        },
        market: {
          settlement_date: v.settle,
          quote_yield: v.ytm
        }
      };

      var resp = await fetch("/api/price", {
        method: "POST",
        cache: "no-store",
        headers: {"Content-Type": "application/json", "Cache-Control": "no-store"},
        body: JSON.stringify(payload)
      });

      var rawText = await resp.text();
      var data;
      try {
        data = JSON.parse(rawText);
      } catch (parseErr) {
        showError("Server returned non-JSON response (HTTP " + resp.status + ").");
        return;
      }

      if (!resp.ok) {
        var errMsg = (data && data.error) ? data.error : ("Request failed with HTTP " + resp.status);
        showError(errMsg);
        return;
      }

      renderMetrics(data, payload);
      var elapsed = (performance.now() - t0).toFixed(1);
      status.textContent = "Calculated at " + new Date().toLocaleTimeString() + " (" + elapsed + " ms)";
      status.className = "status-line ok";
    } catch (netErr) {
      showError("Network or client error while contacting /api/price: " + (netErr && netErr.message ? netErr.message : String(netErr)));
    } finally {
      isSubmitting = false;
      btn.disabled = false;
      btn.textContent = "Calculate Deterministic Price";
    }
  }

  window.runPrice = runPrice;

  document.addEventListener("DOMContentLoaded", function () {
    document.getElementById("ctype").addEventListener("change", function () {
      syncCouponTypeUI();
      markInputsDirty();
    });
    document.getElementById("pricing-form").addEventListener("input", markInputsDirty);
    document.getElementById("pricing-form").addEventListener("change", markInputsDirty);
    document.getElementById("calc-btn").addEventListener("click", runPrice);
    document.getElementById("pricing-form").addEventListener("submit", runPrice);
    syncCouponTypeUI();
    runPrice();
  });
})();
</script>
</body>
</html>
"""


def _format_error(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        parts = []
        for err in exc.errors():
            loc = ".".join(str(x) for x in err.get("loc", ()))
            msg = err.get("msg", "Invalid value")
            parts.append(f"{loc}: {msg}" if loc else msg)
        return "; ".join(parts)
    return str(exc)


async def _parse_json_dict(request: Request, required_keys: tuple[str, ...]) -> dict[str, Any]:
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON request body: {exc.msg}") from exc
    if not isinstance(body, dict):
        raise ValueError("JSON request body must be an object")
    missing = [k for k in required_keys if k not in body or body[k] is None]
    if missing:
        raise ValueError(f"Missing required field(s): {', '.join(missing)}")
    return body


async def index(_request: Request) -> HTMLResponse:
    return HTMLResponse(_PLAYGROUND_HTML, headers=_NO_CACHE_HEADERS)


async def report_view(_request: Request) -> HTMLResponse:
    report_path = Path("output/dashboard.html")
    if not report_path.exists():
        from yubi_bond_engine.cli import cmd_run

        cmd_run(bench_count=1000, output_dir=report_path.parent)
    return HTMLResponse(report_path.read_text(encoding="utf-8"), headers=_NO_CACHE_HEADERS)


async def health(_request: Request) -> JSONResponse:
    return JSONResponse(
        {"status": "ok", "engine": "yubi-bond-engine", "precision_digits": 34},
        headers=_NO_CACHE_HEADERS,
    )


async def api_price(request: Request) -> JSONResponse:
    try:
        body = await _parse_json_dict(request, ("bond", "market"))
        bond = BondTermSheet.model_validate(body["bond"])
        market = MarketSnapshot.model_validate(body["market"])
        result = BondPricer.price(bond, market)
        payload = result.model_dump(mode="json")
        payload["evaluated_inputs"] = {
            "face_value": str(bond.face_value),
            "coupon_type": bond.coupon_type.value,
            "coupon_rate": str(bond.coupon_rate),
            "issue_date": bond.issue_date.isoformat(),
            "maturity_date": bond.maturity_date.isoformat(),
            "day_count": bond.day_count.value,
            "frequency": bond.frequency.value,
        }
        return JSONResponse(payload, headers=_NO_CACHE_HEADERS)
    except Exception as exc:
        return JSONResponse({"error": _format_error(exc)}, status_code=400, headers=_NO_CACHE_HEADERS)


async def api_schedule(request: Request) -> JSONResponse:
    try:
        body = await _parse_json_dict(request, ("bond",))
        bond = BondTermSheet.model_validate(body["bond"])
        sched = generate_schedule(bond)
        return JSONResponse([cf.model_dump(mode="json") for cf in sched], headers=_NO_CACHE_HEADERS)
    except Exception as exc:
        return JSONResponse({"error": _format_error(exc)}, status_code=400, headers=_NO_CACHE_HEADERS)


async def api_elasticity(request: Request) -> JSONResponse:
    try:
        body = await _parse_json_dict(request, ("bond", "market", "demand"))
        bond = BondTermSheet.model_validate(body["bond"])
        market = MarketSnapshot.model_validate(body["market"])
        spec = DemandCurveSpec.model_validate(body["demand"])
        clearing = DemandElasticityEngine.solve_market_clearing(bond, market.settlement_date, spec)
        ytm = market.quote_yield if market.quote_yield is not None else Decimal("0.07")
        at_quote = DemandElasticityEngine.evaluate_at_yield(bond, market.settlement_date, ytm, spec)
        return JSONResponse(
            {
                "at_quote": at_quote.model_dump(mode="json"),
                "market_clearing": clearing.model_dump(mode="json"),
            },
            headers=_NO_CACHE_HEADERS,
        )
    except Exception as exc:
        return JSONResponse({"error": _format_error(exc)}, status_code=400, headers=_NO_CACHE_HEADERS)


app = Starlette(
    routes=[
        Route("/", index, methods=["GET"]),
        Route("/workbench", index, methods=["GET"]),
        Route("/report", report_view, methods=["GET"]),
        Route("/health", health, methods=["GET"]),
        Route("/api/price", api_price, methods=["POST"]),
        Route("/api/schedule", api_schedule, methods=["POST"]),
        Route("/api/elasticity", api_elasticity, methods=["POST"]),
    ]
)
