"""Percentile bootstrap confidence intervals, including cluster resampling."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from farm.stats._util import (
    ArrayLike,
    RngLike,
    Statistic,
    as_float_1d,
    check_confidence_level,
    check_n_bootstrap,
    maybe_drop_nan,
    percentile_interval,
    resolve_rng,
    resolve_statistic,
)
from farm.stats.types import BootstrapCIResult

_NAN = float("nan")


def bootstrap_ci(
    values: ArrayLike,
    *,
    statistic: Statistic = "mean",
    confidence_level: float = 0.95,
    n_bootstrap: int = 2000,
    rng: RngLike = None,
    drop_nan: bool = False,
    method: str = "percentile",
) -> BootstrapCIResult:
    """Percentile bootstrap CI.

    ``rng`` is ``None``, an int seed, or a ``numpy.random.Generator``. Draws use
    ``Generator.integers``. ``drop_nan=True`` strips non-finite values first.
    ``n == 0`` returns NaNs; ``n < 2`` returns a degenerate interval at the
    point estimate. Only ``method="percentile"`` is supported.
    """
    if method != "percentile":
        raise ValueError(f"method must be 'percentile'; got {method!r}.")
    check_confidence_level(confidence_level)
    check_n_bootstrap(n_bootstrap)
    stat_fn = resolve_statistic(statistic)
    arr = maybe_drop_nan(as_float_1d(values), drop_nan)
    n = int(arr.size)
    if n == 0:
        return BootstrapCIResult(_NAN, _NAN, _NAN, confidence_level, n_bootstrap, 0)
    observed = stat_fn(arr)
    if n < 2:
        return BootstrapCIResult(observed, observed, observed, confidence_level, n_bootstrap, n)
    if not np.all(np.isfinite(arr)):
        return BootstrapCIResult(observed, _NAN, _NAN, confidence_level, n_bootstrap, n)
    indices = resolve_rng(rng).integers(0, n, size=(n_bootstrap, n))
    samples = arr[indices]
    if statistic == "mean":
        boot = samples.mean(axis=1)
    elif statistic == "median":
        boot = np.median(samples, axis=1)
    else:
        boot = np.array([stat_fn(arr[idx]) for idx in indices], dtype=float)
    if not np.all(np.isfinite(boot)):
        return BootstrapCIResult(observed, _NAN, _NAN, confidence_level, n_bootstrap, n)
    ci_low, ci_high = percentile_interval(boot, confidence_level)
    return BootstrapCIResult(observed, ci_low, ci_high, confidence_level, n_bootstrap, n)


def cluster_bootstrap_ci(
    clusters: Mapping[Any, Any] | Sequence[Any],
    statistic_fn: Callable[[list[Any]], float],
    *,
    confidence_level: float = 0.95,
    n_bootstrap: int = 2000,
    rng: RngLike = None,
) -> BootstrapCIResult:
    """Resample cluster IDs with replacement via integer indexing, then percentile CI.

    ``statistic_fn`` receives the list of resampled cluster payloads. Non-finite
    bootstrap statistics are ignored. ``n == 0`` returns NaNs; one cluster is degenerate.
    """
    check_confidence_level(confidence_level)
    check_n_bootstrap(n_bootstrap)
    payloads = [clusters[k] for k in clusters] if isinstance(clusters, Mapping) else list(clusters)
    n = len(payloads)
    if n == 0:
        return BootstrapCIResult(_NAN, _NAN, _NAN, confidence_level, n_bootstrap, 0)
    observed = float(statistic_fn(payloads))
    if n < 2:
        return BootstrapCIResult(observed, observed, observed, confidence_level, n_bootstrap, n)
    draws = resolve_rng(rng).integers(0, n, size=(n_bootstrap, n))
    boot = np.array([float(statistic_fn([payloads[i] for i in row])) for row in draws], dtype=float)
    ci_low, ci_high = percentile_interval(boot, confidence_level)
    return BootstrapCIResult(observed, ci_low, ci_high, confidence_level, n_bootstrap, n)
