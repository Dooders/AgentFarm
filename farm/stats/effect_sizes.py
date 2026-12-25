"""Cohen's d / dz and Cliff's delta."""

from __future__ import annotations

import numpy as np

from farm.stats._util import ArrayLike, as_float_1d, maybe_drop_nan

_NAN = float("nan")


def _zero_var_value(zero_var: str) -> float:
    if zero_var not in {"zero", "nan"}:
        raise ValueError(f"zero_var must be 'zero' or 'nan'; got {zero_var!r}.")
    return 0.0 if zero_var == "zero" else _NAN


def cohens_d(a: ArrayLike, b: ArrayLike, *, drop_nan: bool = False, zero_var: str = "zero") -> float:
    """Independent Cohen's d with pooled SD (``ddof=1``)."""
    fallback = _zero_var_value(zero_var)
    aa, bb = maybe_drop_nan(as_float_1d(a), drop_nan), maybe_drop_nan(as_float_1d(b), drop_nan)
    n_a, n_b = int(aa.size), int(bb.size)
    if n_a < 2 or n_b < 2:
        return _NAN
    pooled = ((n_a - 1) * float(np.var(aa, ddof=1)) + (n_b - 1) * float(np.var(bb, ddof=1))) / (n_a + n_b - 2)
    if pooled <= 0.0 or not np.isfinite(pooled):
        return fallback if pooled == 0.0 else _NAN
    return float((float(np.mean(aa)) - float(np.mean(bb))) / np.sqrt(pooled))


def cohens_dz(a: ArrayLike, b: ArrayLike | None = None, *, drop_nan: bool = False, zero_var: str = "zero") -> float:
    """Paired Cohen's dz. ``b is None`` treats ``a`` as a precomputed delta vector."""
    fallback = _zero_var_value(zero_var)
    if b is None:
        delta = maybe_drop_nan(as_float_1d(a), drop_nan)
    else:
        aa, bb = as_float_1d(a), as_float_1d(b)
        if aa.shape != bb.shape:
            raise ValueError(f"paired inputs must have equal length; got {aa.size} vs {bb.size}.")
        delta = aa - bb
        delta = delta[np.isfinite(delta)] if drop_nan else delta
    if delta.size < 2 or not np.all(np.isfinite(delta)):
        return _NAN
    sd = float(np.std(delta, ddof=1))
    if sd == 0.0:
        return fallback
    return float(np.mean(delta) / sd) if np.isfinite(sd) else _NAN


def cliffs_delta(a: ArrayLike, b: ArrayLike, *, drop_nan: bool = False) -> float:
    """Cliff's delta in ``[-1, 1]``."""
    aa, bb = maybe_drop_nan(as_float_1d(a), drop_nan), maybe_drop_nan(as_float_1d(b), drop_nan)
    if aa.size == 0 or bb.size == 0 or not np.all(np.isfinite(aa)) or not np.all(np.isfinite(bb)):
        return _NAN
    b_sorted = np.sort(bb)
    n_gt = np.searchsorted(b_sorted, aa, side="left")
    n_lt = bb.size - np.searchsorted(b_sorted, aa, side="right")
    return float((np.sum(n_gt) - np.sum(n_lt)) / (aa.size * bb.size))
