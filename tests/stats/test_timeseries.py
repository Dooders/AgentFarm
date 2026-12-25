"""Unit tests for Newey–West HAC autocorrelation-aware CIs."""

from __future__ import annotations

import numpy as np
import pytest
import statsmodels.api as sm

from farm.stats import autocorr_aware_ci

pytestmark = pytest.mark.unit


def _ar1(n: int, phi: float, rng: np.random.Generator, mu: float = 0.0) -> np.ndarray:
    noise = rng.normal(scale=np.sqrt(1.0 - phi**2), size=n)
    series = np.empty(n)
    series[0] = rng.normal()
    for t in range(1, n):
        series[t] = mu + phi * (series[t - 1] - mu) + noise[t]
    return series


def test_iid_hac_se_close_to_standard_se() -> None:
    rng = np.random.default_rng(21)
    series = rng.normal(loc=1.5, scale=1.0, size=400)
    result = autocorr_aware_ci(series)
    naive_se = float(np.std(series, ddof=1) / np.sqrt(series.size))
    assert result.se == pytest.approx(naive_se, rel=0.25)
    assert result.ci_low < result.mean < result.ci_high
    assert result.n == 400


def test_matches_statsmodels_hac_ols() -> None:
    rng = np.random.default_rng(4)
    series = _ar1(120, 0.7, rng, mu=0.3)
    result = autocorr_aware_ci(series, maxlags=4)
    fit = sm.OLS(series, np.ones((series.size, 1))).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    ci = fit.conf_int(alpha=0.05)[0]
    assert result.mean == pytest.approx(float(fit.params[0]))
    assert result.se == pytest.approx(float(fit.bse[0]))
    assert result.ci_low == pytest.approx(float(ci[0]))
    assert result.ci_high == pytest.approx(float(ci[1]))
    assert result.maxlags == 4


def test_ar1_ci_wider_than_naive_and_covers_mean() -> None:
    rng = np.random.default_rng(8)
    true_mean = 0.0
    series = _ar1(300, 0.9, rng, mu=true_mean)
    result = autocorr_aware_ci(series)
    naive_se = float(np.std(series, ddof=1) / np.sqrt(series.size))
    naive_half = 1.96 * naive_se
    hac_half = 0.5 * (result.ci_high - result.ci_low)
    assert result.se > naive_se
    assert hac_half > naive_half
    assert result.ci_low <= true_mean <= result.ci_high


def test_burn_in_excludes_transient() -> None:
    steady = np.full(80, 2.0)
    transient = np.concatenate([np.full(20, 10.0), steady])
    full = autocorr_aware_ci(transient, burn_in=0, maxlags=2)
    burned = autocorr_aware_ci(transient, burn_in=20, maxlags=2)
    assert full.mean > 3.0
    assert burned.mean == pytest.approx(2.0)
    assert burned.n == 80
    assert burned.burn_in == 20
    with pytest.raises(ValueError):
        autocorr_aware_ci(transient, burn_in=-1)


def test_default_maxlags_rule_and_degenerate_series() -> None:
    series = np.arange(100, dtype=float)
    result = autocorr_aware_ci(series)
    expected_lags = int(np.floor(4.0 * (100 / 100) ** (2.0 / 9.0)))
    assert result.maxlags == expected_lags

    empty = autocorr_aware_ci([])
    assert empty.n == 0 and np.isnan(empty.mean)

    single = autocorr_aware_ci([3.5])
    assert single.n == 1 and single.se == 0.0
    assert single.ci_low == single.ci_high == 3.5

    constant = autocorr_aware_ci(np.ones(25))
    assert constant.se == 0.0
    assert constant.ci_low == constant.ci_high == 1.0

    dropped = autocorr_aware_ci([1.0, np.nan, 1.0, 1.0], drop_nan=True)
    assert dropped.n == 3 and dropped.mean == pytest.approx(1.0)

    mixed = autocorr_aware_ci([np.nan, 10.0, 10.0, 2.0, 2.0, 2.0], burn_in=2, drop_nan=True, maxlags=1)
    assert mixed.n == 4
    assert mixed.mean == pytest.approx(4.0)
