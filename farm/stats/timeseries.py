"""Newey–West HAC confidence intervals for step-level series."""

from __future__ import annotations

import numpy as np
import statsmodels.api as sm

from farm.stats._util import ArrayLike, as_float_1d, check_confidence_level, maybe_drop_nan
from farm.stats.types import AutocorrCIResult

_NAN = float("nan")


def autocorr_aware_ci(
    series: ArrayLike,
    *,
    confidence_level: float = 0.95,
    burn_in: int = 0,
    maxlags: int | None = None,
    drop_nan: bool = False,
) -> AutocorrCIResult:
    """Mean CI with Newey–West HAC SEs.

    Slices ``series[burn_in:]`` when ``burn_in > 0``, then optionally drops non-finite
    values. Default ``maxlags`` is
    ``floor(4 * (n / 100) ** (2 / 9))``, clamped to ``[0, n - 1]``. ``n == 0``
    returns NaNs; ``n == 1`` and constant series return SE 0 and a point CI.
    """
    check_confidence_level(confidence_level)
    if int(burn_in) < 0:
        raise ValueError(f"burn_in must be >= 0; got {burn_in}.")
    burn_in = int(burn_in)
    arr = as_float_1d(series)
    arr = arr[burn_in:] if burn_in else arr
    arr = maybe_drop_nan(arr, drop_nan)
    n = int(arr.size)
    if n == 0:
        return AutocorrCIResult(_NAN, _NAN, _NAN, _NAN, 0, burn_in, 0, confidence_level)
    lags = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))) if maxlags is None else int(maxlags)
    lags = int(np.clip(lags, 0, n - 1))
    mean = float(np.mean(arr))
    constant = n == 1 or (np.all(np.isfinite(arr)) and float(np.std(arr)) == 0.0)
    if constant or not np.all(np.isfinite(arr)):
        se = 0.0 if constant and np.isfinite(mean) else _NAN
        lo = hi = mean if se == 0.0 else _NAN
        return AutocorrCIResult(mean, se, lo, hi, n, burn_in, lags, confidence_level)
    fit = sm.OLS(arr, np.ones((n, 1))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    ci = fit.conf_int(alpha=1.0 - confidence_level)[0]
    return AutocorrCIResult(float(fit.params[0]), float(fit.bse[0]), float(ci[0]), float(ci[1]), n, burn_in, lags, confidence_level)
