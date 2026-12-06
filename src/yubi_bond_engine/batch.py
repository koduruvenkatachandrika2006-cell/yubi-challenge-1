"""High-throughput vectorized NumPy and concurrent Decimal batch pricing."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Sequence

import numpy as np

from yubi_bond_engine.models import BondTermSheet, MarketSnapshot, PricingResult
from yubi_bond_engine.pricer import BondPricer
from yubi_bond_engine.schedule import generate_schedule


@dataclass(frozen=True)
class BatchBenchmarkStats:
    """Empirical latency percentiles and numerical parity metrics."""

    total_bonds: int
    decimal_sequential_sec: float
    decimal_concurrent_sec: float
    vectorized_sec: float
    vectorized_throughput_per_sec: float
    speedup_vs_decimal: float
    p50_us: float
    p95_us: float
    p99_us: float
    max_abs_clean_parity_diff: float
    max_abs_dirty_parity_diff: float
    concurrent_bit_exact: bool


def price_batch_deterministic(
    items: Sequence[tuple[BondTermSheet, MarketSnapshot]],
    max_workers: int = 4,
) -> list[PricingResult]:
    """Price a portfolio deterministically across threads while preserving exact input order."""
    if max_workers <= 1 or len(items) < 8:
        return [BondPricer.price(b, m) for b, m in items]

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(lambda pair: BondPricer.price(pair[0], pair[1]), items))


def price_batch_vectorized(
    cash_flows: np.ndarray,
    period_exponents: np.ndarray,
    yields: np.ndarray,
    frequencies: np.ndarray,
    accrued: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized C-speed NumPy pricing over padded `(N, M)` cash-flow matrices.

    Returns `(dirty_prices, clean_prices, modified_durations, convexities, dv01s)`.
    """
    base = 1.0 + yields[:, None] / frequencies[:, None]
    dfs = np.power(base, -period_exponents)
    pvs = cash_flows * dfs

    dirty = np.sum(pvs, axis=1)
    clean = dirty - accrued

    t_years = period_exponents / frequencies[:, None]
    mac_dur = np.sum(t_years * pvs, axis=1) / dirty
    mod_dur = mac_dur / base[:, 0]

    conv = (
        np.sum(
            pvs * period_exponents * (period_exponents + 1.0),
            axis=1,
        )
        / (dirty * (frequencies ** 2) * (base[:, 0] ** 2))
    )

    bps = 1e-4
    base_up = 1.0 + (yields[:, None] + bps) / frequencies[:, None]
    base_dn = 1.0 + (yields[:, None] - bps) / frequencies[:, None]
    dirty_up = np.sum(cash_flows * np.power(base_up, -period_exponents), axis=1)
    dirty_dn = np.sum(cash_flows * np.power(base_dn, -period_exponents), axis=1)
    dv01 = 0.5 * (dirty_dn - dirty_up)

    return dirty, clean, mod_dur, conv, dv01


def _build_vectorized_tensors(
    items: Sequence[tuple[BondTermSheet, MarketSnapshot]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert heterogeneous bond term sheets into padded `(N, M)` NumPy tensors."""
    n = len(items)
    schedules = [
        generate_schedule(b, settlement_date=m.settlement_date, extra_holidays=tuple(m.extra_holidays))
        for b, m in items
    ]
    future_lists = [
        BondPricer._future_cash_flows(sched, m.settlement_date)
        for sched, (_, m) in zip(schedules, items)
    ]
    max_m = max(len(f) for f in future_lists)

    cf_mat = np.zeros((n, max_m), dtype=np.float64)
    exp_mat = np.ones((n, max_m), dtype=np.float64)
    yields = np.zeros(n, dtype=np.float64)
    freqs = np.zeros(n, dtype=np.float64)
    accrued = np.zeros(n, dtype=np.float64)

    for i, ((bond, market), sched, future) in enumerate(zip(items, schedules, future_lists)):
        freq = BondPricer._effective_frequency(bond)
        freqs[i] = float(freq)
        yields[i] = float(market.quote_yield if market.quote_yield is not None else bond.coupon_rate)
        ai, current_cf, _ = BondPricer.accrued_interest(bond, sched, market.settlement_date)
        accrued[i] = float(ai)

        if current_cf is not None:
            w = float(BondPricer._remaining_period_fraction(bond, market.settlement_date, current_cf))
            base_idx = current_cf.period_index
        else:
            w = 1.0
            base_idx = future[0][0].period_index

        for j, (cf, amt) in enumerate(future):
            cf_mat[i, j] = float(amt)
            exp_mat[i, j] = float(cf.period_index - base_idx) + w

    return cf_mat, exp_mat, yields, freqs, accrued


def run_benchmark_and_parity(
    base_items: Sequence[tuple[BondTermSheet, MarketSnapshot]],
    target_count: int = 10000,
    workers: int = 4,
) -> BatchBenchmarkStats:
    """Measure sequential Decimal, concurrent Decimal, vectorized NumPy speed & exact parity."""
    # Expand base portfolio deterministically to `target_count` items with varied yields
    expanded: list[tuple[BondTermSheet, MarketSnapshot]] = []
    n_base = len(base_items)
    for idx in range(target_count):
        bond, snap = base_items[idx % n_base]
        shift = Decimal(str(((idx % 41) - 20) * 0.0005))
        y0 = snap.quote_yield if snap.quote_yield is not None else Decimal("0.07")
        shifted_snap = snap.model_copy(
            update={"quote_yield": max(Decimal("0.005"), y0 + shift), "quote_clean_price": None}
        )
        expanded.append((bond, shifted_snap))

    # Measure per-bond Decimal latencies on first min(500, target_count) bonds
    sample_n = min(500, target_count)
    sample_items = expanded[:sample_n]
    per_bond_us: list[float] = []
    t0 = time.perf_counter()
    seq_results: list[PricingResult] = []
    for b, m in sample_items:
        ts = time.perf_counter()
        seq_results.append(BondPricer.price(b, m))
        per_bond_us.append((time.perf_counter() - ts) * 1e6)
    seq_sample_sec = time.perf_counter() - t0
    est_decimal_seq_sec = seq_sample_sec * (target_count / sample_n)

    # Concurrent Decimal check for bit-for-bit determinism
    t1 = time.perf_counter()
    conc_results = price_batch_deterministic(sample_items, max_workers=workers)
    conc_sample_sec = time.perf_counter() - t1
    est_decimal_conc_sec = conc_sample_sec * (target_count / sample_n)
    bit_exact = all(
        a.clean_price == b.clean_price and a.dirty_price == b.dirty_price and a.dv01 == b.dv01
        for a, b in zip(seq_results, conc_results)
    )

    # Build tensors & time pure vectorized kernel
    cf_mat, exp_mat, yields, freqs, accrued = _build_vectorized_tensors(expanded)
    # Warm-up pass
    _ = price_batch_vectorized(cf_mat[:16], exp_mat[:16], yields[:16], freqs[:16], accrued[:16])

    t2 = time.perf_counter()
    v_dirty, v_clean, _, _, _ = price_batch_vectorized(cf_mat, exp_mat, yields, freqs, accrued)
    vec_sec = time.perf_counter() - t2

    # Parity check against Decimal truth on the sample slice
    max_clean_diff = max(
        abs(float(res.clean_price) - float(v_clean[i])) for i, res in enumerate(seq_results)
    )
    max_dirty_diff = max(
        abs(float(res.dirty_price) - float(v_dirty[i])) for i, res in enumerate(seq_results)
    )

    lat_arr = np.array(per_bond_us, dtype=np.float64)
    return BatchBenchmarkStats(
        total_bonds=target_count,
        decimal_sequential_sec=round(est_decimal_seq_sec, 4),
        decimal_concurrent_sec=round(est_decimal_conc_sec, 4),
        vectorized_sec=round(vec_sec, 6),
        vectorized_throughput_per_sec=round(target_count / max(vec_sec, 1e-9), 1),
        speedup_vs_decimal=round(est_decimal_seq_sec / max(vec_sec, 1e-9), 1),
        p50_us=round(float(np.percentile(lat_arr, 50)), 2),
        p95_us=round(float(np.percentile(lat_arr, 95)), 2),
        p99_us=round(float(np.percentile(lat_arr, 99)), 2),
        max_abs_clean_parity_diff=max_clean_diff,
        max_abs_dirty_parity_diff=max_dirty_diff,
        concurrent_bit_exact=bit_exact,
    )
