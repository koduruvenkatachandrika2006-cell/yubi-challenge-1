"""Self-contained interactive HTML dashboard & recruiter report generator."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Sequence

from yubi_bond_engine.batch import BatchBenchmarkStats
from yubi_bond_engine.models import ElasticityPoint, PricingResult, YieldCurvePoint


def _svg_line_chart(
    points: list[tuple[float, float]],
    width: int,
    height: int,
    stroke: str,
    x_label: str,
    y_label: str,
) -> str:
    """Render a crisp, dependency-free SVG polyline chart with axes and min/max ticks."""
    pad_l, pad_r, pad_t, pad_b = 58, 20, 18, 36
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    if x_max == x_min:
        x_max += 1.0
    if y_max == y_min:
        y_max += 1.0

    coords = []
    for x, y in points:
        px = pad_l + ((x - x_min) / (x_max - x_min)) * plot_w
        py = pad_t + plot_h - ((y - y_min) / (y_max - y_min)) * plot_h
        coords.append(f"{px:.1f},{py:.1f}")
    poly = " ".join(coords)

    dots = "".join(
        f'<circle cx="{c.split(",")[0]}" cy="{c.split(",")[1]}" r="3" fill="{stroke}" />'
        for c in coords
    )

    return f"""
    <svg viewBox="0 0 {width} {height}" width="100%" height="{height}" role="img">
      <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#475569" stroke-width="1"/>
      <line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" stroke="#475569" stroke-width="1"/>
      <polyline fill="none" stroke="{stroke}" stroke-width="2.5" points="{poly}" />
      {dots}
      <text x="{pad_l - 8}" y="{pad_t + 10}" text-anchor="end" fill="#94a3b8" font-size="11">{y_max:.2f}</text>
      <text x="{pad_l - 8}" y="{pad_t + plot_h}" text-anchor="end" fill="#94a3b8" font-size="11">{y_min:.2f}</text>
      <text x="{pad_l}" y="{height - 10}" text-anchor="start" fill="#94a3b8" font-size="11">{x_min:.2f}</text>
      <text x="{pad_l + plot_w}" y="{height - 10}" text-anchor="end" fill="#94a3b8" font-size="11">{x_max:.2f}</text>
      <text x="{pad_l + plot_w / 2}" y="{height - 10}" text-anchor="middle" fill="#cbd5e1" font-size="11">{html.escape(x_label)}</text>
      <text x="14" y="{pad_t + plot_h / 2}" text-anchor="middle" fill="#cbd5e1" font-size="11" transform="rotate(-90 14 {pad_t + plot_h / 2})">{html.escape(y_label)}</text>
    </svg>
    """


def render_html_report(
    results: Sequence[PricingResult],
    curve_points: Sequence[YieldCurvePoint],
    elasticity_sweep: Sequence[ElasticityPoint],
    clearing_point: ElasticityPoint,
    benchmark: BatchBenchmarkStats,
    invariant_summary: Sequence[tuple[str, bool, str]],
    output_path: Path,
) -> Path:
    """Write a self-contained interactive HTML report to `output_path`."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    curve_svg = _svg_line_chart(
        [(float(p.tenor_years), float(p.zero_rate) * 100.0) for p in curve_points],
        width=460,
        height=230,
        stroke="#38bdf8",
        x_label="Tenor (Years)",
        y_label="Zero Rate (%)",
    )
    convexity_svg = _svg_line_chart(
        [(float(p.ytm) * 100.0, float(p.clean_price)) for p in elasticity_sweep],
        width=460,
        height=230,
        stroke="#a78bfa",
        x_label="Yield to Maturity (%)",
        y_label="Clean Price",
    )
    demand_svg = _svg_line_chart(
        [(float(p.clean_price), float(p.demand_quantity)) for p in elasticity_sweep],
        width=460,
        height=230,
        stroke="#34d399",
        x_label="Clean Price",
        y_label="Investor Demand",
    )

    bond_rows = "\n".join(
        f"""
        <tr>
          <td><strong>{html.escape(r.bond_id)}</strong></td>
          <td>{float(r.ytm) * 100:.4f}%</td>
          <td>{r.clean_price:,.4f}</td>
          <td>{r.dirty_price:,.4f}</td>
          <td>{r.accrued_interest:,.4f}</td>
          <td>{r.modified_duration:.4f}</td>
          <td>{r.convexity:.4f}</td>
          <td>{r.dv01:.5f}</td>
          <td>{f"{float(r.z_spread_bps):.2f} bps" if r.z_spread_bps is not None else "—"}</td>
          <td><span class="badge {'warn' if r.is_ex_dividend else 'ok'}">{'EX-DIV' if r.is_ex_dividend else 'CUM-DIV'}</span></td>
        </tr>
        """
        for r in results
    )

    inv_rows = "\n".join(
        f"""
        <tr>
          <td>{html.escape(name)}</td>
          <td><span class="badge {'ok' if passed else 'fail'}">{'PASS' if passed else 'FAIL'}</span></td>
          <td>{html.escape(detail)}</td>
        </tr>
        """
        for name, passed, detail in invariant_summary
    )

    elas_rows = "\n".join(
        f"""
        <tr>
          <td>{float(e.ytm) * 100:.2f}%</td>
          <td>{e.clean_price:,.4f}</td>
          <td>{e.demand_quantity:,.2f}</td>
          <td>{e.oversubscription_ratio:.2f}x</td>
          <td>{e.point_price_elasticity:.3f}</td>
          <td>{e.yield_elasticity:.3f}</td>
          <td>{e.expected_proceeds:,.2f}</td>
        </tr>
        """
        for e in elasticity_sweep
    )

    report_json = json.dumps(
        {
            "clearing_price": str(clearing_point.clean_price),
            "clearing_ytm_pct": f"{float(clearing_point.ytm) * 100:.4f}%",
            "kernel_throughput_bonds_per_sec": benchmark.vectorized_kernel_throughput_per_sec,
            "e2e_throughput_bonds_per_sec": benchmark.vectorized_e2e_throughput_per_sec,
            "parity_max_clean_diff": benchmark.max_abs_clean_parity_diff,
            "parity_max_dv01_diff": benchmark.max_abs_dv01_parity_diff,
        }
    )

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Yubi High-Precision Bond Pricing Engine — Analytics Report</title>
  <style>
    :root {{
      --bg: #0f172a; --card: #1e293b; --border: #334155;
      --text: #f8fafc; --muted: #94a3b8; --accent: #38bdf8;
      --ok: #10b981; --warn: #f59e0b; --fail: #ef4444;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); padding: 28px; }}
    .container {{ max-width: 1280px; margin: 0 auto; }}
    header {{ display: flex; justify-content: space-between; align-items: flex-end; border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 24px; }}
    h1 {{ margin: 0; font-size: 1.65rem; }}
    .subtitle {{ color: var(--muted); font-size: 0.92rem; margin-top: 4px; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 22px; }}
    .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }}
    .kpi .label {{ color: var(--muted); font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi .val {{ font-size: 1.5rem; font-weight: 700; margin-top: 6px; color: var(--accent); }}
    .kpi .sub {{ color: var(--muted); font-size: 0.82rem; margin-top: 4px; }}
    .charts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; margin-bottom: 24px; }}
    .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 18px; margin-bottom: 20px; overflow-x: auto; }}
    .card h2 {{ margin: 0 0 12px 0; font-size: 1.08rem; color: #e2e8f0; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
    th, td {{ padding: 9px 10px; text-align: right; border-bottom: 1px solid var(--border); white-space: nowrap; }}
    th:first-child, td:first-child {{ text-align: left; }}
    th {{ color: var(--muted); font-weight: 600; font-size: 0.78rem; text-transform: uppercase; }}
    .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.75rem; font-weight: 700; }}
    .badge.ok {{ background: rgba(16,185,129,0.18); color: #34d399; }}
    .badge.warn {{ background: rgba(245,158,11,0.18); color: #fbbf24; }}
    .badge.fail {{ background: rgba(239,68,68,0.18); color: #f87171; }}
    footer {{ color: var(--muted); font-size: 0.82rem; text-align: center; margin-top: 18px; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>Yubi High-Precision Bond Pricing &amp; Elasticity Engine</h1>
        <div class="subtitle">Deterministic 34-Digit Decimal Core + Vectorized NumPy Fast Path | Problem Statement 1</div>
      </div>
      <div class="subtitle">Evaluation Date: {results[0].settlement_date if results else 'N/A'}</div>
    </header>

    <div class="kpi-grid">
      <div class="kpi">
        <div class="label">NumPy Kernel / E2E Throughput</div>
        <div class="val">{benchmark.vectorized_kernel_throughput_per_sec:,.0f} bonds/s</div>
        <div class="sub">E2E (incl. schedule+pack): {benchmark.vectorized_e2e_throughput_per_sec:,.0f} bonds/s ({benchmark.e2e_speedup_vs_decimal:.1f}x)</div>
      </div>
      <div class="kpi">
        <div class="label">Decimal Latency (p50 / p99)</div>
        <div class="val">{benchmark.p50_us:.0f} / {benchmark.p99_us:.0f} µs</div>
        <div class="sub">p95: {benchmark.p95_us:.0f} µs | Bit-exact concurrent: {benchmark.concurrent_bit_exact}</div>
      </div>
      <div class="kpi">
        <div class="label">5-Metric Decimal-Vector Parity</div>
        <div class="val">{benchmark.max_abs_clean_parity_diff:.2e}</div>
        <div class="sub">ModDur: {benchmark.max_abs_mod_dur_parity_diff:.1e} | Conv: {benchmark.max_abs_convexity_parity_diff:.1e} | DV01: {benchmark.max_abs_dv01_parity_diff:.1e}</div>
      </div>
      <div class="kpi">
        <div class="label">Issuance Clearing (Q = S)</div>
        <div class="val">{clearing_point.clean_price} @ {float(clearing_point.ytm)*100:.3f}%</div>
        <div class="sub">Point Price Elasticity Ed = {clearing_point.point_price_elasticity}</div>
      </div>
    </div>

    <div class="charts">
      <div class="card"><h2>Zero-Coupon Sovereign Curve</h2>{curve_svg}</div>
      <div class="card"><h2>Price–Yield Convexity Profile</h2>{convexity_svg}</div>
      <div class="card"><h2>Institutional Demand vs. Clean Price</h2>{demand_svg}</div>
    </div>

    <div class="card">
      <h2>Sample Fixed-Income Portfolio Valuation &amp; Risk Sensitivities</h2>
      <table>
        <thead>
          <tr>
            <th>Bond ID</th><th>YTM</th><th>Clean Price</th><th>Dirty Price</th>
            <th>Accrued</th><th>Mod Dur</th><th>Convexity</th><th>DV01</th>
            <th>Z-Spread</th><th>Status</th>
          </tr>
        </thead>
        <tbody>{bond_rows}</tbody>
      </table>
    </div>

    <div class="card">
      <h2>Primary Issuance Demand &amp; Price Elasticity Schedule (IN-GSEC-2034)</h2>
      <table>
        <thead>
          <tr>
            <th>Yield</th><th>Clean Price</th><th>Demand Q(P)</th>
            <th>Oversub</th><th>Price Elasticity (Ed)</th><th>Yield Elasticity (Ey)</th><th>Proceeds</th>
          </tr>
        </thead>
        <tbody>{elas_rows}</tbody>
      </table>
    </div>

    <div class="card">
      <h2>Core System Invariant Verification</h2>
      <table>
        <thead><tr><th>Invariant</th><th>Status</th><th>Empirical Verification</th></tr></thead>
        <tbody>{inv_rows}</tbody>
      </table>
    </div>

    <footer>Generated deterministically by yubi-bond-engine v1.0.0 | Summary: {html.escape(report_json)}</footer>
  </div>
</body>
</html>
"""
    output_path.write_text(html_doc, encoding="utf-8")
    return output_path
