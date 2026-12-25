"""Unit tests for farm/core/decision/training/recombination_stats.py.

All tests use fixed toy numbers so results are deterministic and do not require
any ML training or file I/O beyond temporary files.

Covers:
- load_manifest_entries: valid paths, multiple files, missing file, bad JSON.
- load_eval_reports: basic loading.
- compute_condition_summary: mean/std/min/max/count, NaN handling, single value.
- aggregate_conditions: grouping, n_degenerate, extra_metrics.
- ConditionSummary.to_dict round-trip.
- __init__.py exports.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import pytest

from farm.core.decision.training.recombination_stats import (
    NUMERIC_METRIC_KEYS,
    ConditionSummary,
    aggregate_conditions,
    compute_condition_summary,
    load_eval_reports,
    load_manifest_entries,
)

pytestmark = pytest.mark.filterwarnings(
    "ignore:Precision loss occurred in moment calculation:RuntimeWarning"
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_manifest_row(
    mode: str = "weighted",
    regime: str = "short",
    primary: float = 0.80,
    agree_a: float = 0.82,
    agree_b: float = 0.80,
    oracle: float = 0.90,
    degenerate: bool = False,
    seed: int = 0,
) -> Dict[str, Any]:
    """Minimal manifest row dict matching ManifestEntry.to_dict() schema."""
    return {
        "child_id": f"000_{mode}_a0p50_s{seed}_{regime}",
        "crossover_mode": mode,
        "crossover_alpha": 0.5,
        "crossover_seed": seed,
        "finetune_regime": regime,
        "finetune_epochs": 5,
        "finetune_lr": 1e-3,
        "finetune_quantization_applied": "none",
        "child_pt_path": f"/tmp/child_{seed}.pt",
        "eval_report_path": f"/tmp/eval_{seed}.json",
        "run_config_path": f"/tmp/run_config_{seed}.json",
        "primary_metric": primary,
        "child_vs_parent_a_agreement": agree_a,
        "child_vs_parent_b_agreement": agree_b,
        "oracle_agreement": oracle,
        "kl_divergence_a": 0.3,
        "kl_divergence_b": 0.4,
        "mse_a": 0.5,
        "mse_b": 0.6,
        "cosine_a": 0.85,
        "cosine_b": 0.80,
        "degenerate": degenerate,
    }


def _write_manifest(rows: List[Dict[str, Any]], path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(rows, fh)


# ---------------------------------------------------------------------------
# Tests: load_manifest_entries
# ---------------------------------------------------------------------------


class TestLoadManifestEntries:
    def test_single_file(self):
        rows = [_make_manifest_row(mode="weighted"), _make_manifest_row(mode="random")]
        with tempfile.NamedTemporaryFile(
            suffix=".json", mode="w", delete=False, encoding="utf-8"
        ) as fh:
            json.dump(rows, fh)
            path = fh.name
        try:
            result = load_manifest_entries(path)
            assert len(result) == 2
            assert result[0]["crossover_mode"] == "weighted"
            assert result[1]["crossover_mode"] == "random"
        finally:
            os.unlink(path)

    def test_source_file_key_injected(self):
        rows = [_make_manifest_row()]
        with tempfile.NamedTemporaryFile(
            suffix=".json", mode="w", delete=False, encoding="utf-8"
        ) as fh:
            json.dump(rows, fh)
            path = fh.name
        try:
            result = load_manifest_entries(path)
            assert result[0]["_source_file"] == path
        finally:
            os.unlink(path)

    def test_multiple_files_concatenated(self):
        rows_a = [_make_manifest_row(mode="weighted", seed=0)]
        rows_b = [_make_manifest_row(mode="random", seed=1)]
        with tempfile.TemporaryDirectory() as tmp:
            path_a = os.path.join(tmp, "manifest_a.json")
            path_b = os.path.join(tmp, "manifest_b.json")
            _write_manifest(rows_a, path_a)
            _write_manifest(rows_b, path_b)
            result = load_manifest_entries([path_a, path_b])
        assert len(result) == 2
        modes = {r["crossover_mode"] for r in result}
        assert modes == {"weighted", "random"}

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            load_manifest_entries("/nonexistent/path/manifest.json")

    def test_non_array_json_raises(self):
        with tempfile.NamedTemporaryFile(
            suffix=".json", mode="w", delete=False, encoding="utf-8"
        ) as fh:
            json.dump({"not": "an array"}, fh)
            path = fh.name
        try:
            with pytest.raises(ValueError, match="JSON array"):
                load_manifest_entries(path)
        finally:
            os.unlink(path)

    def test_non_object_row_raises(self):
        with tempfile.NamedTemporaryFile(
            suffix=".json", mode="w", delete=False, encoding="utf-8"
        ) as fh:
            json.dump([{"ok": True}, "bad"], fh)
            path = fh.name
        try:
            with pytest.raises(ValueError, match="JSON object"):
                load_manifest_entries(path)
        finally:
            os.unlink(path)

    def test_empty_manifest(self):
        with tempfile.NamedTemporaryFile(
            suffix=".json", mode="w", delete=False, encoding="utf-8"
        ) as fh:
            json.dump([], fh)
            path = fh.name
        try:
            result = load_manifest_entries(path)
            assert result == []
        finally:
            os.unlink(path)


# ---------------------------------------------------------------------------
# Tests: load_eval_reports
# ---------------------------------------------------------------------------


class TestLoadEvalReports:
    def test_loads_reports(self):
        report = {
            "schema_version": "1.0",
            "comparisons": {
                "child_vs_parent_a": {"action_agreement": 0.82},
            },
            "summary": {},
        }
        with tempfile.NamedTemporaryFile(
            suffix=".json", mode="w", delete=False, encoding="utf-8"
        ) as fh:
            json.dump(report, fh)
            path = fh.name
        try:
            result = load_eval_reports([path])
            assert len(result) == 1
            assert result[0]["schema_version"] == "1.0"
            assert result[0]["_source_file"] == path
        finally:
            os.unlink(path)


# ---------------------------------------------------------------------------
# Tests: compute_condition_summary
# ---------------------------------------------------------------------------


class TestComputeConditionSummary:
    def test_known_values(self):
        # mean([0.8, 0.9, 0.7]) = 0.8, std ≈ 0.1
        s = compute_condition_summary([0.8, 0.9, 0.7])
        assert abs(s["mean"] - 0.8) < 1e-9
        assert abs(s["std"] - 0.1) < 1e-9
        assert s["min"] == pytest.approx(0.7)
        assert s["max"] == pytest.approx(0.9)
        assert s["count"] == 3

    def test_single_value(self):
        s = compute_condition_summary([0.75])
        assert s["mean"] == pytest.approx(0.75)
        assert math.isnan(s["std"])  # ddof=1 undefined for N=1
        assert s["count"] == 1

    def test_nan_values_dropped(self):
        s = compute_condition_summary([0.8, float("nan"), 0.9, None])
        assert s["count"] == 2
        assert abs(s["mean"] - 0.85) < 1e-9

    def test_empty(self):
        s = compute_condition_summary([])
        assert s["count"] == 0
        assert math.isnan(s["mean"])

    def test_all_none(self):
        s = compute_condition_summary([None, None])
        assert s["count"] == 0

    def test_two_values_std(self):
        # std([0.6, 0.8], ddof=1) = 0.1*sqrt(2) ≈ 0.14142
        s = compute_condition_summary([0.6, 0.8])
        assert s["std"] == pytest.approx(math.sqrt(0.02), rel=1e-6)


# ---------------------------------------------------------------------------
# Tests: aggregate_conditions
# ---------------------------------------------------------------------------


class TestAggregateConditions:
    def _make_rows(self):
        return [
            _make_manifest_row(mode="weighted", regime="short", primary=0.80, seed=0),
            _make_manifest_row(mode="weighted", regime="short", primary=0.82, seed=1),
            _make_manifest_row(mode="random", regime="short", primary=0.70, seed=0),
            _make_manifest_row(mode="random", regime="short", primary=0.72, seed=1),
            _make_manifest_row(mode="weighted", regime="short", degenerate=True, primary=0.60, seed=2),
        ]

    def test_grouping_by_mode_only(self):
        rows = self._make_rows()
        summaries = aggregate_conditions(rows, group_by=["crossover_mode"])
        keys_str = {dict(k)["crossover_mode"] for k in summaries}
        assert keys_str == {"weighted", "random"}

    def test_n_runs_correct(self):
        rows = self._make_rows()
        summaries = aggregate_conditions(rows, group_by=["crossover_mode"])
        weighted_key = next(k for k in summaries if dict(k)["crossover_mode"] == "weighted")
        assert summaries[weighted_key].n_runs == 3  # three weighted rows

    def test_n_degenerate(self):
        rows = self._make_rows()
        summaries = aggregate_conditions(rows, group_by=["crossover_mode"])
        weighted_key = next(k for k in summaries if dict(k)["crossover_mode"] == "weighted")
        assert summaries[weighted_key].n_degenerate == 1

    def test_mean_primary_metric(self):
        rows = self._make_rows()
        summaries = aggregate_conditions(rows, group_by=["crossover_mode"])
        random_key = next(k for k in summaries if dict(k)["crossover_mode"] == "random")
        s = summaries[random_key]
        assert s.mean_primary_metric == pytest.approx(0.71)

    def test_extra_metrics(self):
        rows = self._make_rows()
        summaries = aggregate_conditions(
            rows, group_by=["crossover_mode"], extra_metrics=["kl_divergence_a"]
        )
        any_key = next(iter(summaries))
        assert "kl_divergence_a" in summaries[any_key].extra
        assert "mean" in summaries[any_key].extra["kl_divergence_a"]

    def test_to_dict_serialisable(self):
        rows = self._make_rows()
        summaries = aggregate_conditions(rows, group_by=["crossover_mode"])
        for s in summaries.values():
            d = s.to_dict()
            assert isinstance(d, dict)
            assert "n_runs" in d
            json.dumps(d)  # must be JSON-serialisable (no NaN in this case)

    def test_to_dict_strict_json_when_single_observation(self):
        rows = [_make_manifest_row(mode="solo", regime="short", primary=0.8, seed=0)]
        summaries = aggregate_conditions(
            rows, group_by=["crossover_mode"], extra_metrics=["mse_a"]
        )
        d = next(iter(summaries.values())).to_dict()
        assert d["std_primary_metric"] is None
        assert d["mse_a"]["std"] is None
        json.dumps(d, allow_nan=False)


# ---------------------------------------------------------------------------
# Tests: NUMERIC_METRIC_KEYS constant
# ---------------------------------------------------------------------------


class TestNumericMetricKeys:
    def test_contains_primary(self):
        assert "primary_metric" in NUMERIC_METRIC_KEYS

    def test_contains_agreement_keys(self):
        assert "child_vs_parent_a_agreement" in NUMERIC_METRIC_KEYS
        assert "child_vs_parent_b_agreement" in NUMERIC_METRIC_KEYS

    def test_is_tuple(self):
        assert isinstance(NUMERIC_METRIC_KEYS, tuple)


# ---------------------------------------------------------------------------
# Tests: __init__.py exports
# ---------------------------------------------------------------------------


class TestAggregateCrossoverStatsScript:
    """Smoke-test the CLI script (path hacks + argparse)."""

    @staticmethod
    def _repo_root() -> Path:
        return Path(__file__).resolve().parents[2]

    def test_metric_mse_a_prints_numeric_mean(self, tmp_path):
        rows = [_make_manifest_row()]
        manifest = tmp_path / "manifest.json"
        manifest.write_text(json.dumps(rows), encoding="utf-8")
        script = self._repo_root() / "scripts" / "aggregate_crossover_stats.py"
        proc = subprocess.run(
            [sys.executable, str(script), str(manifest), "--metric", "mse_a"],
            cwd=str(self._repo_root()),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, proc.stderr
        assert "0.5000" in proc.stdout

    def test_invalid_metric_argparse_error(self, tmp_path):
        rows = [_make_manifest_row()]
        manifest = tmp_path / "manifest.json"
        manifest.write_text(json.dumps(rows), encoding="utf-8")
        script = self._repo_root() / "scripts" / "aggregate_crossover_stats.py"
        proc = subprocess.run(
            [sys.executable, str(script), str(manifest), "--metric", "not_a_field"],
            cwd=str(self._repo_root()),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 2


class TestInitExports:
    def test_all_public_symbols_importable(self):
        from farm.core.decision.training import (  # noqa: F401
            NUMERIC_METRIC_KEYS,
            aggregate_conditions,
            compute_condition_summary,
            load_eval_reports,
            load_manifest_entries,
        )
