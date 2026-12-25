"""Shared helpers for :mod:`farm.stats`."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

ArrayLike = Sequence[float] | np.ndarray
RngLike = None | int | np.random.Generator
Statistic = str | Callable[[np.ndarray], float]


def as_float_1d(values: Any) -> np.ndarray:
    return np.asarray(values, dtype=float).reshape(-1)


def maybe_drop_nan(arr: np.ndarray, drop_nan: bool) -> np.ndarray:
    return arr[np.isfinite(arr)] if drop_nan else arr


def resolve_rng(rng: RngLike) -> np.random.Generator:
    if rng is None:
        return np.random.default_rng()
    if isinstance(rng, (int, np.integer)):
        return np.random.default_rng(int(rng))
    if isinstance(rng, np.random.Generator):
        return rng
    raise TypeError(f"rng must be None, int, or numpy.random.Generator; got {type(rng).__name__}.")


def check_confidence_level(confidence_level: float) -> None:
    if not 0.0 < float(confidence_level) < 1.0:
        raise ValueError(f"confidence_level must be in (0, 1); got {confidence_level}.")


def check_n_bootstrap(n_bootstrap: int) -> None:
    if int(n_bootstrap) < 1:
        raise ValueError(f"n_bootstrap must be >= 1; got {n_bootstrap}.")


def resolve_statistic(statistic: Statistic) -> Callable[[np.ndarray], float]:
    if callable(statistic):
        return lambda arr: float(statistic(arr))
    if statistic == "mean":
        return lambda arr: float(np.mean(arr)) if arr.size else float("nan")
    if statistic == "median":
        return lambda arr: float(np.median(arr)) if arr.size else float("nan")
    raise ValueError(f"statistic must be 'mean', 'median', or a callable; got {statistic!r}.")


def percentile_interval(samples: np.ndarray, confidence_level: float) -> tuple[float, float]:
    finite = samples[np.isfinite(samples)]
    if finite.size == 0:
        return float("nan"), float("nan")
    alpha = 1.0 - confidence_level
    lo = float(np.percentile(finite, 100.0 * alpha / 2.0))
    hi = float(np.percentile(finite, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi
