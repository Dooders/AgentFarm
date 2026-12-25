"""Multiple-comparison corrections that preserve NaNs and original order."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _as_pvalues(p_values: Sequence[float] | np.ndarray) -> np.ndarray:
    return np.asarray(p_values, dtype=float).reshape(-1)


def holm_adjust(p_values: Sequence[float] | np.ndarray) -> list[float]:
    """Holm–Bonferroni step-down adjusted p-values in the original order.

    Non-finite entries stay NaN and are excluded from the family size.
    """
    p = _as_pvalues(p_values)
    out = np.full(p.shape, np.nan, dtype=float)
    finite = np.isfinite(p)
    pf = p[finite]
    m = int(pf.size)
    if m == 0:
        return out.tolist()
    order = np.argsort(pf, kind="mergesort")
    adj_sorted = np.empty(m, dtype=float)
    running = 0.0
    for rank in range(m):
        raw = min(1.0, float(pf[order[rank]]) * (m - rank))
        running = max(running, raw)
        adj_sorted[rank] = running
    adj = np.empty(m, dtype=float)
    adj[order] = adj_sorted
    out[finite] = adj
    return out.tolist()


def bh_adjust(p_values: Sequence[float] | np.ndarray) -> list[float]:
    """Benjamini–Hochberg FDR adjusted p-values in the original order.

    Non-finite entries stay NaN and are excluded from the family size.
    """
    p = _as_pvalues(p_values)
    out = np.full(p.shape, np.nan, dtype=float)
    finite = np.isfinite(p)
    pf = p[finite]
    m = int(pf.size)
    if m == 0:
        return out.tolist()
    order = np.argsort(pf, kind="mergesort")
    ranked = pf[order]
    adj_sorted = ranked * (m / np.arange(1, m + 1, dtype=float))
    adj_sorted = np.minimum.accumulate(adj_sorted[::-1])[::-1]
    adj_sorted = np.minimum(adj_sorted, 1.0)
    adj = np.empty(m, dtype=float)
    adj[order] = adj_sorted
    out[finite] = adj
    return out.tolist()


def bh_reject(p_values: Sequence[float] | np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Boolean mask of BH rejections at level ``alpha``. NaNs are not rejected."""
    adj = np.asarray(bh_adjust(p_values), dtype=float)
    return np.isfinite(adj) & (adj <= float(alpha))
