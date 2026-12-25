"""Aggregation helpers for repeated-run recombination experiments.

This module provides a thin, numpy-first analysis layer on top of the JSON
artefacts produced by :func:`~farm.core.decision.training.crossover_search.run_crossover_search`.
It covers two main use-cases:

1. **Loading** – read one or many ``manifest.json`` files (one per seed run)
   into a flat list of metric dictionaries.
2. **Summary stats** – compute per-condition *mean ± std* and *count* for any
   numeric metric column.

Significance tests and bootstrap confidence intervals live in :mod:`farm.stats`.

Typical workflow
----------------
::

    from farm.core.decision.training.recombination_stats import (
        load_manifest_entries,
        aggregate_conditions,
    )
    from farm.stats import bootstrap_ci, welch_ttest

    # Load two seed-run directories into a combined table.
    rows = load_manifest_entries(["run_seed0/manifest.json",
                                  "run_seed1/manifest.json"])

    # Summarise by (crossover_mode, finetune_regime).
    summaries = aggregate_conditions(
        rows, group_by=("crossover_mode", "finetune_regime")
    )
    for key, s in summaries.items():
        print(key, s.mean_primary_metric, "±", s.std_primary_metric)

    # Compare crossover vs distill-only on primary_metric.
    crossover_vals = [r["primary_metric"] for r in rows
                      if r["crossover_mode"] == "weighted"]
    distill_vals   = [r["primary_metric"] for r in rows
                      if r["crossover_mode"] == "random"]
    result = welch_ttest(crossover_vals, distill_vals)
    print(result)

Public API
----------
- :class:`ConditionSummary`    – named summary statistics for one condition
- :func:`load_manifest_entries` – parse manifest.json file(s) → list of dicts
- :func:`compute_condition_summary` – mean/std/min/max/count for a metric list
- :func:`aggregate_conditions` – group rows and return per-key summaries
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# ---------------------------------------------------------------------------
# Numeric metric keys present in every ManifestEntry / manifest row.
# ---------------------------------------------------------------------------

NUMERIC_METRIC_KEYS: Tuple[str, ...] = (
    "primary_metric",
    "child_vs_parent_a_agreement",
    "child_vs_parent_b_agreement",
    "oracle_agreement",
    "kl_divergence_a",
    "kl_divergence_b",
    "mse_a",
    "mse_b",
    "cosine_a",
    "cosine_b",
)


def _json_safe(obj: Any) -> Any:
    """Recursively map non-finite floats to ``None`` for strict JSON (``allow_nan=False``)."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass
class ConditionSummary:
    """Descriptive statistics for one experimental condition across N runs.

    Attributes
    ----------
    condition_key:
        A tuple of ``(group_field, value)`` pairs that identify the condition,
        e.g. ``(("crossover_mode", "weighted"), ("finetune_regime", "long"))``.
    n_runs:
        Number of rows (individual children/seeds) aggregated.
    mean_primary_metric, std_primary_metric:
        Mean and sample standard deviation of ``primary_metric`` across runs.
        Returns ``float("nan")`` when ``n_runs < 2`` for std.
    mean_agree_a, std_agree_a:
        Statistics for ``child_vs_parent_a_agreement``.
    mean_agree_b, std_agree_b:
        Statistics for ``child_vs_parent_b_agreement``.
    mean_oracle_agreement, std_oracle_agreement:
        Statistics for ``oracle_agreement`` (``None`` values are skipped).
    n_degenerate:
        Count of rows marked ``degenerate=True``.
    extra:
        Any additional per-metric stats computed via
        :func:`compute_condition_summary`.
    """

    condition_key: Tuple[Tuple[str, Any], ...]
    n_runs: int
    mean_primary_metric: float
    std_primary_metric: float
    mean_agree_a: float
    std_agree_a: float
    mean_agree_b: float
    std_agree_b: float
    mean_oracle_agreement: float
    std_oracle_agreement: float
    n_degenerate: int
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serialisable representation."""
        return _json_safe(
            {
                "condition_key": list(self.condition_key),
                "n_runs": self.n_runs,
                "mean_primary_metric": self.mean_primary_metric,
                "std_primary_metric": self.std_primary_metric,
                "mean_agree_a": self.mean_agree_a,
                "std_agree_a": self.std_agree_a,
                "mean_agree_b": self.mean_agree_b,
                "std_agree_b": self.std_agree_b,
                "mean_oracle_agreement": self.mean_oracle_agreement,
                "std_oracle_agreement": self.std_oracle_agreement,
                "n_degenerate": self.n_degenerate,
                **self.extra,
            }
        )


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------


def load_manifest_entries(
    sources: Union[str, Sequence[str]],
) -> List[Dict[str, Any]]:
    """Load manifest rows from one or more ``manifest.json`` paths.

    Each ``manifest.json`` (written by :func:`run_crossover_search`) is a JSON
    array of :class:`~farm.core.decision.training.crossover_search.ManifestEntry`
    dictionaries.  This function concatenates all rows from all files into a
    single flat list so that callers can aggregate across seeds / reruns.

    Parameters
    ----------
    sources:
        A single file path string **or** an iterable of file path strings.
        Each file must contain a JSON array (the manifest).

    Returns
    -------
    List[Dict[str, Any]]
        Flat list of manifest-row dictionaries, one per evaluated child.
        A ``"_source_file"`` key is injected into every row so that the
        origin of each row can be traced.

    Raises
    ------
    FileNotFoundError
        If a path does not exist.
    ValueError
        If a file does not parse as a JSON array.
    """
    if isinstance(sources, str):
        sources = [sources]

    rows: List[Dict[str, Any]] = []
    for path in sources:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, list):
            raise ValueError(
                f"{path!r} does not contain a JSON array; got {type(data).__name__}."
            )
        for row in data:
            if not isinstance(row, dict):
                raise ValueError(
                    f"{path!r}: each manifest row must be a JSON object; got {type(row).__name__}."
                )
            row = dict(row)
            row.setdefault("_source_file", path)
            rows.append(row)
    return rows


def load_eval_reports(
    paths: Sequence[str],
) -> List[Dict[str, Any]]:
    """Load individual ``eval_report.json`` files into a flat list.

    Use this when you have a collection of ``eval_report.json`` files rather
    than a ``manifest.json``.  The returned dicts contain the full report
    including ``"comparisons"`` and ``"summary"`` sections; metric extraction
    is left to the caller.

    Parameters
    ----------
    paths:
        Iterable of absolute or relative file paths to ``eval_report.json``
        files.

    Returns
    -------
    List[Dict[str, Any]]
        One dict per file, with an added ``"_source_file"`` key.
    """
    reports: List[Dict[str, Any]] = []
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        data = dict(data)
        data.setdefault("_source_file", path)
        reports.append(data)
    return reports


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------


def compute_condition_summary(
    values: Sequence[Optional[float]],
) -> Dict[str, float]:
    """Compute descriptive statistics for a sequence of scalar metric values.

    All statistics use **sample** standard deviation (ddof=1) so they are
    unbiased estimators when ``len(values) >= 2``.

    Parameters
    ----------
    values:
        Numeric observations (e.g. primary_metric values across N seeds).
        ``None`` and ``float("nan")`` values are dropped before computation.

    Returns
    -------
    Dict[str, float]
        Keys: ``mean``, ``std``, ``min``, ``max``, ``count``.
        ``std`` is ``float("nan")`` when fewer than two finite values remain.
    """
    arr = np.array(
        [float(v) for v in values if v is not None and not math.isnan(float(v))],
        dtype=float,
    )
    n = len(arr)
    if n == 0:
        return {"mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan"), "count": 0}
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n >= 2 else float("nan")
    return {
        "mean": mean,
        "std": std,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "count": n,
    }


def aggregate_conditions(
    rows: Sequence[Dict[str, Any]],
    group_by: Sequence[str] = ("crossover_mode", "finetune_regime"),
    extra_metrics: Sequence[str] = (),
) -> Dict[Tuple[Tuple[str, Any], ...], ConditionSummary]:
    """Group manifest rows by condition and return per-condition summaries.

    Parameters
    ----------
    rows:
        Flat list of manifest-row dicts as returned by
        :func:`load_manifest_entries`.
    group_by:
        Column names to group on.  Defaults to
        ``("crossover_mode", "finetune_regime")``.
    extra_metrics:
        Additional numeric keys from each row to include in
        :attr:`ConditionSummary.extra` as ``{"<key>": compute_condition_summary(...)}``.

    Returns
    -------
    Dict[Tuple[Tuple[str, Any], ...], ConditionSummary]
        Mapping from condition key tuple → :class:`ConditionSummary`.  The key
        is a tuple of ``(field_name, value)`` pairs in ``group_by`` order, e.g.
        ``(("crossover_mode", "weighted"), ("finetune_regime", "long"))``.
    """
    # Group rows.
    groups: Dict[Tuple[Tuple[str, Any], ...], List[Dict[str, Any]]] = {}
    for row in rows:
        key = tuple((col, row.get(col)) for col in group_by)
        groups.setdefault(key, []).append(row)

    summaries: Dict[Tuple[Tuple[str, Any], ...], ConditionSummary] = {}
    for key, group_rows in groups.items():
        pm = [r.get("primary_metric") for r in group_rows]
        aa = [r.get("child_vs_parent_a_agreement") for r in group_rows]
        ab = [r.get("child_vs_parent_b_agreement") for r in group_rows]
        oa = [r.get("oracle_agreement") for r in group_rows]
        n_degen = sum(1 for r in group_rows if r.get("degenerate", False))

        pm_s = compute_condition_summary(pm)
        aa_s = compute_condition_summary(aa)
        ab_s = compute_condition_summary(ab)
        oa_s = compute_condition_summary(oa)

        extra: Dict[str, Any] = {}
        for metric in extra_metrics:
            vals = [r.get(metric) for r in group_rows]
            extra[metric] = compute_condition_summary(vals)

        summaries[key] = ConditionSummary(
            condition_key=key,
            n_runs=len(group_rows),
            mean_primary_metric=pm_s["mean"],
            std_primary_metric=pm_s["std"],
            mean_agree_a=aa_s["mean"],
            std_agree_a=aa_s["std"],
            mean_agree_b=ab_s["mean"],
            std_agree_b=ab_s["std"],
            mean_oracle_agreement=oa_s["mean"],
            std_oracle_agreement=oa_s["std"],
            n_degenerate=n_degen,
            extra=extra,
        )

    return summaries
