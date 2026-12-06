"""Tests for vectorized NumPy parity and concurrent execution determinism."""

from yubi_bond_engine.batch import (
    _build_vectorized_tensors,
    price_batch_deterministic,
    price_batch_vectorized,
    run_benchmark_and_parity,
)
from yubi_bond_engine.cli import load_sample_portfolio


def test_vectorized_decimal_parity_and_concurrent_determinism() -> None:
    items, _, _ = load_sample_portfolio()
    seq = price_batch_deterministic(items, max_workers=1)
    conc = price_batch_deterministic(items * 4, max_workers=4)

    for idx, r_seq in enumerate(seq):
        assert conc[idx] == r_seq

    cf_mat, exp_mat, yields, freqs, accrued = _build_vectorized_tensors(items)
    v_dirty, v_clean, v_mod, v_conv, v_dv01 = price_batch_vectorized(
        cf_mat, exp_mat, yields, freqs, accrued
    )
    for i, r in enumerate(seq):
        assert abs(float(r.dirty_price) - float(v_dirty[i])) < 1e-8
        assert abs(float(r.clean_price) - float(v_clean[i])) < 1e-8
        assert abs(float(r.modified_duration) - float(v_mod[i])) < 1e-7
        assert abs(float(r.convexity) - float(v_conv[i])) < 1e-6
        assert abs(float(r.dv01) - float(v_dv01[i])) < 1e-8


def test_benchmark_runner_meets_parity_gate() -> None:
    items, _, _ = load_sample_portfolio()
    stats = run_benchmark_and_parity(items, target_count=2000, workers=4)
    assert stats.concurrent_bit_exact is True
    assert stats.max_abs_clean_parity_diff < 1e-8
    assert stats.max_abs_dirty_parity_diff < 1e-8
    assert stats.max_abs_mod_dur_parity_diff < 1e-7
    assert stats.max_abs_convexity_parity_diff < 1e-6
    assert stats.max_abs_dv01_parity_diff < 1e-8
    assert stats.vectorized_kernel_throughput_per_sec > 10000
    assert stats.vectorized_e2e_throughput_per_sec > 1000


def test_empty_batch_raises_value_error() -> None:
    import pytest
    with pytest.raises(ValueError, match="at least one"):
        _build_vectorized_tensors([])
