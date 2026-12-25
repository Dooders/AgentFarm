"""Unit tests for farm.stats.bootstrap."""

from __future__ import annotations

import numpy as np
import pytest

from farm.stats import BootstrapCIResult, bootstrap_ci, cluster_bootstrap_ci

pytestmark = pytest.mark.unit


def test_bootstrap_mean_brackets_and_matches_manual_integers() -> None:
    values = np.linspace(0.0, 1.0, 40)
    result = bootstrap_ci(values, rng=7, n_bootstrap=500)
    assert isinstance(result, BootstrapCIResult)
    assert result.ci_low <= result.point_estimate <= result.ci_high
    assert result.n == 40
    gen = np.random.default_rng(7)
    idx = gen.integers(0, 40, size=(500, 40))
    means = values[idx].mean(axis=1)
    assert result.ci_low == pytest.approx(float(np.percentile(means, 2.5)))
    assert result.ci_high == pytest.approx(float(np.percentile(means, 97.5)))


def test_bootstrap_determinism_int_seed_and_generator() -> None:
    values = np.array([0.2, 0.4, 0.5, 0.9, 1.1, 0.0])
    a = bootstrap_ci(values, rng=42, n_bootstrap=300)
    b = bootstrap_ci(values, rng=42, n_bootstrap=300)
    c = bootstrap_ci(values, rng=np.random.default_rng(42), n_bootstrap=300)
    d = bootstrap_ci(values, rng=99, n_bootstrap=300)
    assert a == b == c
    assert (a.ci_low, a.ci_high) != (d.ci_low, d.ci_high)


def test_bootstrap_median_and_callable_statistic() -> None:
    values = np.array([1.0, 2.0, 3.0, 100.0])
    median = bootstrap_ci(values, statistic="median", rng=0, n_bootstrap=200)
    custom = bootstrap_ci(values, statistic=lambda x: float(np.max(x) - np.min(x)), rng=0, n_bootstrap=200)
    assert median.point_estimate == pytest.approx(2.5)
    assert custom.point_estimate == pytest.approx(99.0)
    assert median.ci_low <= median.ci_high
    assert custom.ci_low <= custom.ci_high


def test_bootstrap_drop_nan_and_degenerate_cases() -> None:
    empty = bootstrap_ci([], drop_nan=True)
    assert empty.n == 0
    assert np.isnan(empty.point_estimate) and np.isnan(empty.ci_low)

    single = bootstrap_ci([1.5])
    assert single.n == 1
    assert single.point_estimate == single.ci_low == single.ci_high == 1.5

    kept = bootstrap_ci([1.0, np.nan, 3.0], drop_nan=False, rng=0, n_bootstrap=50)
    assert np.isnan(kept.point_estimate)
    assert np.isnan(kept.ci_low) and np.isnan(kept.ci_high)

    dropped = bootstrap_ci([1.0, np.nan, 3.0, 5.0], drop_nan=True, rng=0, n_bootstrap=80)
    assert dropped.n == 3
    assert dropped.point_estimate == pytest.approx(3.0)

    constant = bootstrap_ci([2.0, 2.0, 2.0, 2.0], rng=1, n_bootstrap=40)
    assert constant.ci_low == constant.ci_high == 2.0


def test_bootstrap_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError):
        bootstrap_ci([1.0, 2.0], confidence_level=1.5)
    with pytest.raises(ValueError):
        bootstrap_ci([1.0, 2.0], statistic="mode")
    with pytest.raises(ValueError):
        bootstrap_ci([1.0, 2.0], method="bca")
    with pytest.raises(ValueError):
        bootstrap_ci([1.0, 2.0], n_bootstrap=0)
    with pytest.raises(TypeError):
        bootstrap_ci([1.0, 2.0], rng="seed")  # type: ignore[arg-type]


def test_cluster_bootstrap_resamples_keys_and_is_deterministic() -> None:
    clusters = {10: np.array([0.0, 1.0]), 20: np.array([2.0, 3.0]), 30: np.array([4.0, 5.0])}

    def stat(payloads: list[np.ndarray]) -> float:
        return float(np.mean(np.concatenate(payloads)))

    a = cluster_bootstrap_ci(clusters, stat, rng=3, n_bootstrap=250)
    b = cluster_bootstrap_ci(clusters, stat, rng=np.random.default_rng(3), n_bootstrap=250)
    assert a == b
    assert a.n == 3
    assert a.point_estimate == pytest.approx(2.5)
    assert a.ci_low <= a.point_estimate <= a.ci_high

    seq = cluster_bootstrap_ci([np.array([1.0]), np.array([3.0]), np.array([5.0])], lambda xs: float(np.mean(np.concatenate(xs))), rng=3, n_bootstrap=100)
    assert seq.point_estimate == pytest.approx(3.0)


def test_cluster_bootstrap_degenerate_and_nan_stats() -> None:
    empty = cluster_bootstrap_ci({}, lambda xs: 0.0)
    assert empty.n == 0 and np.isnan(empty.ci_low)

    single = cluster_bootstrap_ci({"only": np.array([4.0, 6.0])}, lambda xs: float(np.mean(xs[0])))
    assert single.n == 1
    assert single.ci_low == single.ci_high == 5.0

    def sometimes_nan(payloads: list[np.ndarray]) -> float:
        joined = np.concatenate(payloads)
        return float("nan") if joined.max() < 1.5 else float(joined.mean())

    result = cluster_bootstrap_ci([np.array([0.0]), np.array([2.0]), np.array([3.0])], sometimes_nan, rng=0, n_bootstrap=80)
    assert np.isfinite(result.ci_low) and np.isfinite(result.ci_high)

    all_nan = cluster_bootstrap_ci([np.array([1.0]), np.array([2.0])], lambda xs: float("nan"), rng=0, n_bootstrap=20)
    assert np.isnan(all_nan.ci_low) and np.isnan(all_nan.ci_high)


def test_bootstrap_none_rng_runs() -> None:
    result = bootstrap_ci([0.1, 0.2, 0.3, 0.4], n_bootstrap=30)
    assert result.n == 4
    assert result.ci_low <= result.ci_high
