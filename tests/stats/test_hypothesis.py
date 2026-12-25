"""Unit tests for farm.stats.hypothesis against SciPy references."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from farm.stats import one_sample_ttest, paired_ttest, student_ttest, welch_ttest, wilcoxon_signed_rank

pytestmark = [
    pytest.mark.unit,
    pytest.mark.filterwarnings("ignore:Precision loss occurred in moment calculation:RuntimeWarning"),
]


@pytest.fixture
def samples() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(11)
    a = rng.normal(loc=0.4, scale=1.0, size=18)
    b = rng.normal(loc=0.0, scale=1.3, size=18)
    return a, b


def test_paired_ttest_matches_scipy_and_student_ci(samples: tuple[np.ndarray, np.ndarray]) -> None:
    a, b = samples
    result = paired_ttest(a, b)
    ref = stats.ttest_rel(a, b)
    delta = a - b
    n = delta.size
    se = float(np.std(delta, ddof=1) / np.sqrt(n))
    tcrit = float(stats.t.ppf(0.975, n - 1))
    mean = float(delta.mean())
    assert result.statistic == pytest.approx(float(ref.statistic))
    assert result.pvalue == pytest.approx(float(ref.pvalue))
    assert result.dof == n - 1
    assert result.ci_low == pytest.approx(mean - tcrit * se)
    assert result.ci_high == pytest.approx(mean + tcrit * se)
    assert result.method == "paired"


def test_welch_and_student_match_scipy(samples: tuple[np.ndarray, np.ndarray]) -> None:
    a, b = samples
    b_ind = np.concatenate([b, b[:5]])
    welch = welch_ttest(a, b_ind)
    student = student_ttest(a, b_ind)
    welch_ref = stats.ttest_ind(a, b_ind, equal_var=False)
    student_ref = stats.ttest_ind(a, b_ind, equal_var=True)
    assert welch.statistic == pytest.approx(float(welch_ref.statistic))
    assert welch.pvalue == pytest.approx(float(welch_ref.pvalue))
    var_a = float(np.var(a, ddof=1))
    var_b = float(np.var(b_ind, ddof=1))
    n_a, n_b = a.size, b_ind.size
    welch_df = (var_a / n_a + var_b / n_b) ** 2 / ((var_a / n_a) ** 2 / (n_a - 1) + (var_b / n_b) ** 2 / (n_b - 1))
    assert welch.dof == pytest.approx(welch_df)
    assert student.statistic == pytest.approx(float(student_ref.statistic))
    assert student.pvalue == pytest.approx(float(student_ref.pvalue))
    assert student.dof == a.size + b_ind.size - 2
    assert welch.pvalue != pytest.approx(student.pvalue)


def test_one_sample_ttest_matches_scipy(samples: tuple[np.ndarray, np.ndarray]) -> None:
    a, _ = samples
    result = one_sample_ttest(a, popmean=0.0)
    ref = stats.ttest_1samp(a, 0.0)
    assert result.statistic == pytest.approx(float(ref.statistic))
    assert result.pvalue == pytest.approx(float(ref.pvalue))
    assert result.mean_b == 0.0
    assert result.n_a == a.size


def test_wilcoxon_matches_scipy_and_handles_degenerate(samples: tuple[np.ndarray, np.ndarray]) -> None:
    a, b = samples
    result = wilcoxon_signed_rank(a, b)
    ref = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    assert result.statistic == pytest.approx(float(ref.statistic))
    assert result.pvalue == pytest.approx(float(ref.pvalue))

    zeros = wilcoxon_signed_rank(a, a)
    assert zeros.statistic == 0.0 and zeros.pvalue == 1.0

    short = wilcoxon_signed_rank([1.0], [0.0])
    assert short.n == 1 and short.pvalue == 1.0

    invalid = wilcoxon_signed_rank([1.0, np.nan, 3.0], [0.0, 1.0, 2.0], drop_nan=False)
    assert np.isnan(invalid.statistic) and np.isnan(invalid.pvalue)

    small = np.linspace(1e-10, 1.2e-9, 12)
    small_result = wilcoxon_signed_rank(small, np.zeros_like(small))
    small_ref = stats.wilcoxon(small, zero_method="wilcox", alternative="two-sided")
    assert small_result.pvalue == pytest.approx(float(small_ref.pvalue))
    assert small_result.pvalue == pytest.approx(0.00048828125)


def test_drop_nan_and_short_samples(samples: tuple[np.ndarray, np.ndarray]) -> None:
    a, b = samples
    a_nan = a.copy()
    b_nan = b.copy()
    a_nan[0] = np.nan
    paired = paired_ttest(a_nan, b_nan, drop_nan=True)
    ref = stats.ttest_rel(a[1:], b[1:])
    assert paired.pvalue == pytest.approx(float(ref.pvalue))
    assert paired.n_a == a.size - 1

    welch = welch_ttest(np.array([1.0, np.nan, 2.0, 3.0]), np.array([0.0, 1.0, np.nan, 2.0]), drop_nan=True)
    assert welch.n_a == 3 and welch.n_b == 3

    short = paired_ttest([1.0], [0.5])
    assert np.isnan(short.pvalue)
    empty = one_sample_ttest([])
    assert empty.n_a == 0 and np.isnan(empty.statistic)
    assert np.isnan(welch_ttest([1.0], [1.0, 2.0]).pvalue)
    assert np.isnan(student_ttest([1.0, 2.0], [1.0]).pvalue)

    identical = paired_ttest([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert identical.ci_low == identical.ci_high == 0.0
    welch_zero = welch_ttest([1.0, 1.0, 1.0], [1.0, 1.0, 1.0])
    assert welch_zero.ci_low == welch_zero.ci_high == 0.0


def test_paired_length_mismatch_and_confidence() -> None:
    with pytest.raises(ValueError):
        paired_ttest([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        welch_ttest([1.0, 2.0], [0.0, 1.0], confidence_level=0.0)
