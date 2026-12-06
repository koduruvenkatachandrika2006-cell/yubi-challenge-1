"""One-command CLI runner for pricing, invariant verification, benchmarking, and UI."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Optional

from yubi_bond_engine.batch import run_benchmark_and_parity
from yubi_bond_engine.elasticity import DemandElasticityEngine
from yubi_bond_engine.models import (
    BondTermSheet,
    DemandCurveSpec,
    MarketSnapshot,
    PricingResult,
    YieldCurvePoint,
)
from yubi_bond_engine.pricer import BondPricer
from yubi_bond_engine.report import render_html_report
from yubi_bond_engine.schedule import generate_schedule


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_sample_portfolio(
    data_dir: Optional[Path] = None,
) -> tuple[
    list[tuple[BondTermSheet, MarketSnapshot]],
    list[YieldCurvePoint],
    DemandCurveSpec,
]:
    """Load sample evaluation bonds, zero curve, and demand-elasticity specification."""
    root = data_dir or (_project_root() / "data")
    bonds_raw = json.loads((root / "sample_bonds.json").read_text(encoding="utf-8"))
    curves_raw = json.loads((root / "market_curves.json").read_text(encoding="utf-8"))

    settle = date.fromisoformat(bonds_raw["settlement_date"])
    zero_curve = [YieldCurvePoint.model_validate(pt) for pt in curves_raw["inr_sovereign_zero_curve"]]
    demand_spec = DemandCurveSpec.model_validate(curves_raw["primary_issuance_demand_spec"])

    items: list[tuple[BondTermSheet, MarketSnapshot]] = []
    for entry in bonds_raw["bonds"]:
        quote_yield = Decimal(str(entry["quote_yield"]))
        bond_dict = {k: v for k, v in entry.items() if k != "quote_yield"}
        bond = BondTermSheet.model_validate(bond_dict)
        snap = MarketSnapshot(
            settlement_date=settle,
            quote_yield=quote_yield,
            zero_curve=zero_curve if bond.currency == "INR" else [],
        )
        items.append((bond, snap))
    return items, zero_curve, demand_spec


def verify_runtime_invariants(
    items: list[tuple[BondTermSheet, MarketSnapshot]],
    results: list[PricingResult],
) -> list[tuple[str, bool, str]]:
    """Run live empirical invariant assertions over the priced evaluation portfolio."""
    checks: list[tuple[str, bool, str]] = []

    # 1. Clean-Dirty Parity
    max_cd_err = max(
        abs(r.dirty_price - (r.clean_price + r.accrued_interest)) for r in results
    )
    checks.append(
        ("Clean-Dirty Parity (Dirty == Clean + Accrued)", max_cd_err <= Decimal("1e-9"), f"max_err={max_cd_err}")
    )

    # 2. Exact Round-Trip YTM -> Price -> YTM
    max_rt_err = Decimal("0")
    for (bond, snap), res in zip(items, results):
        solved_y, _ = BondPricer.solve_ytm(bond, snap.settlement_date, res.clean_price)
        max_rt_err = max(max_rt_err, abs(solved_y - res.ytm))
    checks.append(
        ("Round-Trip Price<->YTM Convergence", max_rt_err <= Decimal("1e-9"), f"max_ytm_err={max_rt_err}")
    )

    # 3. Strict Price-Yield Monotonicity & Positive Convexity
    mono_ok = True
    conv_ok = True
    for (bond, snap), res in zip(items, results):
        _, c_up, _, _, _, _ = BondPricer.price_from_yield(
            bond, snap.settlement_date, res.ytm + Decimal("0.0050")
        )
        _, c_dn, _, _, _, _ = BondPricer.price_from_yield(
            bond, snap.settlement_date, res.ytm - Decimal("0.0050")
        )
        if not (c_dn > res.clean_price > c_up):
            mono_ok = False
        if not (c_dn + c_up - Decimal("2") * res.clean_price > Decimal("0")):
            conv_ok = False
    checks.append(("Strict Price-Yield Monotonicity (dP/dy < 0)", mono_ok, "verified +/-50 bps"))
    checks.append(("Positive Convexity (Option-Free Bonds)", conv_ok, "verified Jensen gap > 0"))

    # 4. Principal Conservation across all schedules
    prin_ok = True
    for bond, _ in items:
        sched = generate_schedule(bond)
        total_prin = sum((cf.principal_amount for cf in sched), Decimal("0"))
        if abs(total_prin - bond.face_value) > Decimal("1e-9"):
            prin_ok = False
    checks.append(("Principal Conservation (sum(Principal) == Face)", prin_ok, "all schedules exact"))

    return checks


def cmd_run(bench_count: int = 25000, output_dir: Optional[Path] = None) -> int:
    """Execute full end-to-end pricing, elasticity clearing, invariants, and benchmarks."""
    items, curve_pts, demand_spec = load_sample_portfolio()
    results = [BondPricer.price(b, m) for b, m in items]

    print("=" * 86)
    print("YUBI HIGH-PRECISION BOND PRICING ENGINE  |  PROBLEM 1 END-TO-END RUN")
    print("=" * 86)
    print(f"{'Bond ID':<18} {'YTM':>8} {'Clean':>10} {'Dirty':>10} {'Accrued':>9} {'ModDur':>8} {'Conv':>8} {'DV01':>8}")
    print("-" * 86)
    for r in results:
        print(
            f"{r.bond_id:<18} {float(r.ytm)*100:>7.3f}% {r.clean_price:>10.4f} "
            f"{r.dirty_price:>10.4f} {r.accrued_interest:>9.4f} {r.modified_duration:>8.4f} "
            f"{r.convexity:>8.4f} {r.dv01:>8.5f}"
        )

    # Elasticity & Primary Issuance Market Clearing on benchmark bond
    lead_bond, lead_snap = items[0]
    clearing = DemandElasticityEngine.solve_market_clearing(
        lead_bond, lead_snap.settlement_date, demand_spec
    )
    sweep_yields = [Decimal(f"{0.064 + 0.0015 * i:.4f}") for i in range(9)]
    sweep = DemandElasticityEngine.sweep_yield_grid(
        lead_bond, lead_snap.settlement_date, demand_spec, sweep_yields
    )

    print("\n--- Primary Issuance Demand Elasticity & Market Clearing (IN-GSEC-2034) ---")
    print(
        f"Clearing Clean Price: {clearing.clean_price} | Clearing YTM: {float(clearing.ytm)*100:.4f}% | "
        f"Ed: {clearing.point_price_elasticity} | Ey: {clearing.yield_elasticity}"
    )

    # Invariants
    invariants = verify_runtime_invariants(items, results)
    print("\n--- Runtime System Invariant Checks ---")
    for name, ok, detail in invariants:
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name} ({detail})")

    # Benchmarks & Parity
    bench = run_benchmark_and_parity(items, target_count=bench_count, workers=4)
    print("\n--- Like-for-Like Throughput, Latency & 5-Metric Parity Benchmark ---")
    print(
        f"Bonds Evaluated : {bench.total_bonds:,} (Decimal sample n={bench.decimal_sample_n:,}, 5 yield metrics)\n"
        f"Decimal Latency : p50={bench.p50_us:.2f}us | p95={bench.p95_us:.2f}us | p99={bench.p99_us:.2f}us\n"
        f"NumPy Kernel    : {bench.vectorized_kernel_sec:.5f}s ({bench.vectorized_kernel_throughput_per_sec:,.0f} bonds/sec, {bench.kernel_speedup_vs_decimal:.1f}x kernel speedup)\n"
        f"Vectorized E2E  : {bench.vectorized_e2e_sec:.4f}s ({bench.vectorized_e2e_throughput_per_sec:,.0f} bonds/sec, {bench.e2e_speedup_vs_decimal:.1f}x e2e speedup incl. schedule+pack)\n"
        f"Max Parity Diff : clean={bench.max_abs_clean_parity_diff:.2e} | dirty={bench.max_abs_dirty_parity_diff:.2e} | "
        f"mod_dur={bench.max_abs_mod_dur_parity_diff:.2e} | conv={bench.max_abs_convexity_parity_diff:.2e} | dv01={bench.max_abs_dv01_parity_diff:.2e}\n"
        f"Concurrent Exact: {bench.concurrent_bit_exact}"
    )

    out_path = (output_dir or (_project_root() / "output")) / "dashboard.html"
    render_html_report(
        results=results,
        curve_points=curve_pts,
        elasticity_sweep=sweep,
        clearing_point=clearing,
        benchmark=bench,
        invariant_summary=invariants,
        output_path=out_path,
    )
    print(f"\nInteractive HTML Dashboard generated: {out_path}")
    return 0 if all(ok for _, ok, _ in invariants) else 1


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="yubi-bond-engine",
        description="Yubi High-Precision Bond Pricing, Risk & Elasticity Engine",
    )
    sub = parser.add_subparsers(dest="command")

    p_run = sub.add_parser("run", help="Run end-to-end portfolio valuation, invariants, and benchmark")
    p_run.add_argument("--count", type=int, default=25000, help="Batch benchmark size")

    p_bench = sub.add_parser("bench", help="Run high-throughput vectorized vs Decimal benchmark")
    p_bench.add_argument("--count", type=int, default=25000, help="Number of bond evaluations")

    p_ui = sub.add_parser("ui", help="Launch interactive web workbench & REST API")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8000)

    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    if raw_argv and raw_argv[0].startswith("-") and raw_argv[0] not in ("-h", "--help"):
        raw_argv = ["run", *raw_argv]

    args = parser.parse_args(raw_argv)
    cmd = args.command or "run"

    if cmd == "run":
        return cmd_run(bench_count=getattr(args, "count", 25000))
    if cmd == "bench":
        items, _, _ = load_sample_portfolio()
        stats = run_benchmark_and_parity(items, target_count=args.count, workers=4)
        print(json.dumps(stats.__dict__, indent=2))
        return 0
    if cmd == "ui":
        import uvicorn

        uvicorn.run("yubi_bond_engine.api:app", host=args.host, port=args.port, reload=False)
        return 0
    return 1
