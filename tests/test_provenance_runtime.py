"""Tests for farm.provenance.runtime metadata collection."""

from __future__ import annotations

import os
import random
import subprocess
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as distribution_version
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from farm.provenance.runtime import (
    CORE_PACKAGE_NAMES,
    UNKNOWN_REVISION,
    begin_run_provenance,
    clear_runtime_provenance_cache,
    collect_runtime_provenance,
)

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


@pytest.fixture(autouse=True)
def _reset_provenance_cache():
    clear_runtime_provenance_cache()
    yield
    clear_runtime_provenance_cache()


def _rng_snapshot():
    snapshot = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
    }
    if torch is not None:
        snapshot["torch"] = torch.random.get_rng_state()
        if torch.cuda.is_available():
            snapshot["torch_cuda"] = torch.cuda.get_rng_state()
    return snapshot


def _assert_rng_unchanged(before):
    assert random.getstate() == before["python"]
    after_numpy = np.random.get_state()
    before_numpy = before["numpy"]
    assert after_numpy[0] == before_numpy[0]
    assert np.array_equal(after_numpy[1], before_numpy[1])
    assert after_numpy[2:] == before_numpy[2:]
    if torch is not None:
        assert torch.equal(torch.random.get_rng_state(), before["torch"])
        if torch.cuda.is_available():
            assert torch.equal(torch.cuda.get_rng_state(), before["torch_cuda"])


class TestCollectRuntimeProvenance:
    def test_collects_required_fields_inside_git_checkout(self):
        provenance = collect_runtime_provenance()

        assert set(provenance) >= {
            "git_revision",
            "git_dirty",
            "python_version",
            "package_versions",
            "platform",
            "processor",
            "cpu_count",
            "pythonhashseed",
        }
        assert provenance["python_version"]
        assert provenance["platform"]
        assert provenance["processor"]
        assert provenance["cpu_count"] is None or provenance["cpu_count"] >= 1
        assert provenance["pythonhashseed"] == os.environ.get("PYTHONHASHSEED")

        repo_root = Path(__file__).resolve().parents[1]
        expected_revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            text=True,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=repo_root,
                text=True,
            ).strip()
        )
        assert provenance["git_revision"] == expected_revision
        assert provenance["git_dirty"] is dirty

    def test_package_versions_cover_curated_core_packages(self):
        versions = collect_runtime_provenance()["package_versions"]
        assert tuple(versions) == CORE_PACKAGE_NAMES
        assert versions["agentfarm"]
        assert versions["numpy"]
        assert versions["sqlalchemy"]
        for name, value in versions.items():
            assert value is None or isinstance(value, str), name

    def test_missing_package_records_none(self):
        def _version(name):
            if name == "tianshou":
                raise PackageNotFoundError(name)
            return distribution_version(name)

        with patch("farm.provenance.runtime.version", side_effect=_version):
            versions = collect_runtime_provenance()["package_versions"]
        assert versions["tianshou"] is None
        assert versions["numpy"]

    def test_outside_git_checkout_falls_back_cleanly(self, tmp_path):
        with patch("farm.provenance.runtime._repo_root", return_value=tmp_path):
            provenance = collect_runtime_provenance()
        assert provenance["git_revision"] == UNKNOWN_REVISION
        assert provenance["git_dirty"] is None
        assert provenance["python_version"]
        assert provenance["package_versions"]["numpy"]

    def test_git_failures_fall_back_cleanly(self, tmp_path):
        (tmp_path / ".git").mkdir()
        with (
            patch("farm.provenance.runtime._repo_root", return_value=tmp_path),
            patch("farm.provenance.runtime._git_output", return_value=None),
        ):
            provenance = collect_runtime_provenance()
        assert provenance["git_revision"] == UNKNOWN_REVISION
        assert provenance["git_dirty"] is None

    def test_collection_does_not_mutate_rngs(self):
        before = _rng_snapshot()
        collect_runtime_provenance()
        _assert_rng_unchanged(before)

    def test_cached_snapshot_is_stable(self):
        first = collect_runtime_provenance()
        second = collect_runtime_provenance()
        assert first == second
        first["git_revision"] = "mutated"
        first["package_versions"]["numpy"] = "mutated"
        cached = collect_runtime_provenance()
        assert cached["git_revision"] != "mutated"
        assert cached["package_versions"]["numpy"] != "mutated"

    def test_begin_run_provenance_resamples_git_state(self):
        with patch("farm.provenance.runtime._git_state", return_value=("aaa", False)):
            first = begin_run_provenance()
        with patch("farm.provenance.runtime._git_state", return_value=("bbb", True)):
            cached = collect_runtime_provenance()
            second = begin_run_provenance()
        assert first["git_revision"] == "aaa"
        assert cached["git_revision"] == "aaa"
        assert second["git_revision"] == "bbb"
        assert second["git_dirty"] is True

    def test_git_decode_error_falls_back_without_raising(self):
        with patch(
            "farm.provenance.runtime.subprocess.run",
            side_effect=UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid"),
        ):
            provenance = collect_runtime_provenance()
        assert provenance["git_revision"] == UNKNOWN_REVISION
        assert provenance["git_dirty"] is None
        assert provenance["python_version"]

    def test_collection_failure_returns_fallback(self):
        with patch(
            "farm.provenance.runtime._cached_runtime_provenance",
            side_effect=RuntimeError("boom"),
        ):
            provenance = collect_runtime_provenance()
        assert provenance["git_revision"] == UNKNOWN_REVISION
        assert provenance["git_dirty"] is None
        assert set(provenance["package_versions"]) == set(CORE_PACKAGE_NAMES)
