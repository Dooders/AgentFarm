"""Unit tests for Cohen's d / dz and Cliff's delta."""

from __future__ import annotations

import numpy as np
import pytest

from farm.stats import cliffs_delta, cohens_d, cohens_dz

pytestmark = pytest.mark.unit


def _cliffs_reference(a: np.ndarray, b: np.ndarray) -> float:
    total = 0
    for x in a:
        for y in b:
            total += 1 if x > y else -1 if x < y else 0
    return total / (a.size * b.size)


def test_cohens_d_matches_pooled_formula() -> None:
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    b = np.array([0.0, 1.0, 1.5, 2.0, 2.5, 3.0])
    n_a, n_b = a.size, b.size
    pooled = np.sqrt(((n_a - 1) * a.var(ddof=1) + (n_b - 1) * b.var(ddof=1)) / (n_a + n_b - 2))
    expected = (a.mean() - b.mean()) / pooled
    assert cohens_d(a, b) == pytest.approx(float(expected))


def test_cohens_d_zero_variance_conventions_and_nan() -> None:
    a = np.array([1.0, 1.0, 1.0])
    b = np.array([1.0, 1.0, 1.0])
    assert cohens_d(a, b, zero_var="zero") == 0.0
    assert np.isnan(cohens_d(a, b, zero_var="nan"))
    assert np.isnan(cohens_d([1.0], [2.0, 3.0]))
    dropped = cohens_d([1.0, np.nan, 3.0, 5.0], [0.0, 1.0, 2.0], drop_nan=True)
    assert dropped == pytest.approx(cohens_d([1.0, 3.0, 5.0], [0.0, 1.0, 2.0]))
    with pytest.raises(ValueError):
        cohens_d(a, b, zero_var="raise")


def test_cohens_dz_paired_and_precomputed_delta() -> None:
    a = np.array([1.2, 1.5, 1.9, 2.2])
    b = np.array([1.0, 1.1, 1.4, 1.8])
    delta = a - b
    expected = float(delta.mean() / delta.std(ddof=1))
    assert cohens_dz(a, b) == pytest.approx(expected)
    assert cohens_dz(delta) == pytest.approx(expected)
    assert cohens_dz([0.0, 0.0, 0.0], zero_var="zero") == 0.0
    assert np.isnan(cohens_dz([0.0, 0.0], zero_var="nan"))
    assert np.isnan(cohens_dz([1.0, np.inf, 2.0]))
    assert np.isnan(cohens_dz([1.0]))
    with pytest.raises(ValueError):
        cohens_dz([1.0, 2.0], [1.0])


def test_cliffs_delta_reference_boundaries_ties_and_nan() -> None:
    a = np.array([3.0, 4.0, 5.0])
    b = np.array([0.0, 1.0, 2.0])
    assert cliffs_delta(a, b) == pytest.approx(1.0)
    assert cliffs_delta(b, a) == pytest.approx(-1.0)
    tied = np.array([1.0, 2.0, 3.0])
    assert cliffs_delta(tied, tied) == pytest.approx(0.0)

    rng = np.random.default_rng(5)
    x = rng.normal(size=12)
    y = rng.normal(loc=0.4, size=9)
    assert cliffs_delta(x, y) == pytest.approx(_cliffs_reference(x, y))

    mixed = cliffs_delta([1.0, 2.0, 2.0], [2.0, 2.0, 3.0])
    assert mixed == pytest.approx(_cliffs_reference(np.array([1.0, 2.0, 2.0]), np.array([2.0, 2.0, 3.0])))
    assert cliffs_delta([1.0, np.nan, 4.0], [0.0, 2.0], drop_nan=True) == pytest.approx(
        cliffs_delta([1.0, 4.0], [0.0, 2.0])
    )
    assert np.isnan(cliffs_delta([], [1.0]))
    assert np.isnan(cliffs_delta([1.0, np.nan, 3.0], [0.0, 2.0], drop_nan=False))
    assert -1.0 <= cliffs_delta(x, y) <= 1.0
