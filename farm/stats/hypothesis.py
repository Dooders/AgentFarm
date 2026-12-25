"""Hypothesis tests with Student-t confidence intervals."""

from __future__ import annotations

import numpy as np
from scipy import stats

from farm.stats._util import ArrayLike, as_float_1d, check_confidence_level, maybe_drop_nan
from farm.stats.types import TTestResult, WilcoxonResult

_NAN = float("nan")


def _paired_arrays(a: ArrayLike, b: ArrayLike, drop_nan: bool) -> tuple[np.ndarray, np.ndarray]:
    aa, bb = as_float_1d(a), as_float_1d(b)
    if aa.shape != bb.shape:
        raise ValueError(f"paired inputs must have equal length; got {aa.size} vs {bb.size}.")
    if drop_nan:
        mask = np.isfinite(aa) & np.isfinite(bb)
        return aa[mask], bb[mask]
    return aa, bb


def _t_interval(mean: float, se: float, dof: float, confidence_level: float) -> tuple[float, float]:
    if np.isfinite(mean) and se == 0.0:
        return mean, mean
    if not np.isfinite(mean) or not np.isfinite(se) or not np.isfinite(dof) or dof <= 0:
        return _NAN, _NAN
    half = float(stats.t.ppf(0.5 + confidence_level / 2.0, dof)) * se
    return mean - half, mean + half


def _empty_ttest(method: str, confidence_level: float, n_a: int, n_b: int, mean_a: float, mean_b: float) -> TTestResult:
    diff = mean_a - mean_b if np.isfinite(mean_a) and np.isfinite(mean_b) else _NAN
    return TTestResult(_NAN, _NAN, _NAN, mean_a, mean_b, diff, _NAN, _NAN, confidence_level, n_a, n_b, method)


def paired_ttest(a: ArrayLike, b: ArrayLike, *, confidence_level: float = 0.95, drop_nan: bool = False) -> TTestResult:
    """Paired t-test via ``scipy.stats.ttest_rel`` with a Student-t CI on the mean difference."""
    check_confidence_level(confidence_level)
    aa, bb = _paired_arrays(a, b, drop_nan)
    n = int(aa.size)
    mean_a = float(np.mean(aa)) if n else _NAN
    mean_b = float(np.mean(bb)) if n else _NAN
    if n < 2:
        return _empty_ttest("paired", confidence_level, n, n, mean_a, mean_b)
    res = stats.ttest_rel(aa, bb)
    delta = aa - bb
    mean_diff = float(np.mean(delta))
    dof = float(n - 1)
    se = float(np.std(delta, ddof=1) / np.sqrt(n))
    ci_low, ci_high = _t_interval(mean_diff, se, dof, confidence_level)
    return TTestResult(
        float(res.statistic), float(res.pvalue), dof, mean_a, mean_b, mean_diff, ci_low, ci_high, confidence_level, n, n, "paired"
    )


def welch_ttest(a: ArrayLike, b: ArrayLike, *, confidence_level: float = 0.95, drop_nan: bool = False) -> TTestResult:
    """Welch t-test via ``scipy.stats.ttest_ind(..., equal_var=False)``."""
    check_confidence_level(confidence_level)
    aa, bb = maybe_drop_nan(as_float_1d(a), drop_nan), maybe_drop_nan(as_float_1d(b), drop_nan)
    n_a, n_b = int(aa.size), int(bb.size)
    mean_a = float(np.mean(aa)) if n_a else _NAN
    mean_b = float(np.mean(bb)) if n_b else _NAN
    if n_a < 2 or n_b < 2:
        return _empty_ttest("welch", confidence_level, n_a, n_b, mean_a, mean_b)
    res = stats.ttest_ind(aa, bb, equal_var=False)
    var_a, var_b = float(np.var(aa, ddof=1)), float(np.var(bb, ddof=1))
    se = float(np.sqrt(var_a / n_a + var_b / n_b))
    num = (var_a / n_a + var_b / n_b) ** 2
    den = (var_a / n_a) ** 2 / (n_a - 1) + (var_b / n_b) ** 2 / (n_b - 1)
    dof = float(num / den) if den > 0 else _NAN
    mean_diff = mean_a - mean_b
    ci_low, ci_high = _t_interval(mean_diff, se, dof, confidence_level)
    return TTestResult(
        float(res.statistic), float(res.pvalue), dof, mean_a, mean_b, mean_diff, ci_low, ci_high, confidence_level, n_a, n_b, "welch"
    )


def student_ttest(a: ArrayLike, b: ArrayLike, *, confidence_level: float = 0.95, drop_nan: bool = False) -> TTestResult:
    """Equal-variance Student t-test via ``scipy.stats.ttest_ind(..., equal_var=True)``."""
    check_confidence_level(confidence_level)
    aa, bb = maybe_drop_nan(as_float_1d(a), drop_nan), maybe_drop_nan(as_float_1d(b), drop_nan)
    n_a, n_b = int(aa.size), int(bb.size)
    mean_a = float(np.mean(aa)) if n_a else _NAN
    mean_b = float(np.mean(bb)) if n_b else _NAN
    if n_a < 2 or n_b < 2:
        return _empty_ttest("student", confidence_level, n_a, n_b, mean_a, mean_b)
    res = stats.ttest_ind(aa, bb, equal_var=True)
    dof = float(n_a + n_b - 2)
    pooled = ((n_a - 1) * float(np.var(aa, ddof=1)) + (n_b - 1) * float(np.var(bb, ddof=1))) / dof
    se = float(np.sqrt(pooled * (1.0 / n_a + 1.0 / n_b)))
    mean_diff = mean_a - mean_b
    ci_low, ci_high = _t_interval(mean_diff, se, dof, confidence_level)
    return TTestResult(
        float(res.statistic), float(res.pvalue), dof, mean_a, mean_b, mean_diff, ci_low, ci_high, confidence_level, n_a, n_b, "student"
    )


def one_sample_ttest(
    values: ArrayLike, popmean: float = 0.0, *, confidence_level: float = 0.95, drop_nan: bool = False
) -> TTestResult:
    """One-sample t-test via ``scipy.stats.ttest_1samp``."""
    check_confidence_level(confidence_level)
    arr = maybe_drop_nan(as_float_1d(values), drop_nan)
    n = int(arr.size)
    mean_a = float(np.mean(arr)) if n else _NAN
    mean_b = float(popmean)
    if n < 2:
        return _empty_ttest("one_sample", confidence_level, n, 0, mean_a, mean_b)
    res = stats.ttest_1samp(arr, popmean)
    dof = float(n - 1)
    se = float(np.std(arr, ddof=1) / np.sqrt(n))
    ci_low, ci_high = _t_interval(mean_a, se, dof, confidence_level)
    return TTestResult(
        float(res.statistic), float(res.pvalue), dof, mean_a, mean_b, mean_a - mean_b, ci_low, ci_high, confidence_level, n, 0, "one_sample"
    )


def wilcoxon_signed_rank(
    a: ArrayLike,
    b: ArrayLike,
    *,
    zero_method: str = "wilcox",
    alternative: str = "two-sided",
    drop_nan: bool = False,
) -> WilcoxonResult:
    """Wilcoxon signed-rank test. All-zero deltas and ``n < 2`` return statistic 0 and p-value 1."""
    aa, bb = _paired_arrays(a, b, drop_nan)
    n = int(aa.size)
    delta = aa - bb
    if not np.all(np.isfinite(delta)):
        return WilcoxonResult(_NAN, _NAN, n)
    if n < 2 or np.allclose(delta, 0.0):
        return WilcoxonResult(0.0, 1.0, n)
    res = stats.wilcoxon(aa, bb, zero_method=zero_method, alternative=alternative)
    return WilcoxonResult(float(res.statistic), float(res.pvalue), n)
