"""Tests for pre-registration manifest creation, hashing, and resume checks."""

from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from farm.provenance.preregistration import (
    HASHED_FIELDS,
    PREREGISTRATION_FILENAME,
    PreregistrationError,
    PreregistrationMismatchError,
    atomic_write_json,
    build_preregistration,
    content_hash_for,
    effective_environment_seed,
    load_preregistration,
    record_preregistration,
)

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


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


def _record(tmp_path: Path, **overrides):
    payload = {
        "runner": "UnitTestRunner",
        "arms": ["control", "treatment"],
        "seeds": [1, 2, 3],
        "primary_endpoint": "final_population",
        "planned_analysis": "paired_ttest",
        "correction_method": "holm_adjust",
        "parameters": {"num_steps": 10},
    }
    payload.update(overrides)
    return record_preregistration(tmp_path, **payload)


def test_build_preregistration_hashes_planned_fields_only():
    first = build_preregistration(
        runner="UnitTestRunner",
        arms=["a"],
        seeds=[7],
        primary_endpoint="delta_true",
        planned_analysis="bootstrap_ci",
        correction_method=None,
        parameters={"ticks": 10},
        created_at="2026-01-01T00:00:00+00:00",
        git_revision="aaa",
    )
    second = build_preregistration(
        runner="UnitTestRunner",
        arms=["a"],
        seeds=[7],
        primary_endpoint="delta_true",
        planned_analysis="bootstrap_ci",
        correction_method=None,
        parameters={"ticks": 10},
        created_at="2026-12-25T00:00:00+00:00",
        git_revision="bbb",
    )
    assert first.content_hash == second.content_hash
    assert first.content_hash == content_hash_for(first.hashed_payload())
    assert set(first.hashed_payload()) == set(HASHED_FIELDS)
    assert "created_at" not in first.hashed_payload()
    assert "git_revision" not in first.hashed_payload()


def test_content_hash_changes_when_seeds_change():
    baseline = build_preregistration(runner="R", arms=["a"], seeds=[1], primary_endpoint="x")
    changed = build_preregistration(runner="R", arms=["a"], seeds=[2], primary_endpoint="x")
    assert baseline.content_hash != changed.content_hash


def test_record_writes_preregistration_json(tmp_path):
    manifest = _record(tmp_path)
    path = tmp_path / PREREGISTRATION_FILENAME
    assert path.is_file()
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["primary_endpoint"] == "final_population"
    assert loaded["arms"] == ["control", "treatment"]
    assert loaded["seeds"] == [1, 2, 3]
    assert loaded["planned_analysis"] == "paired_ttest"
    assert loaded["correction_method"] == "holm_adjust"
    assert loaded["content_hash"] == manifest.content_hash
    assert loaded["created_at"]
    assert loaded["git_revision"]
    assert loaded["hashed_fields"] == list(HASHED_FIELDS)


def test_missing_primary_endpoint_warns_and_records_null(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="farm.provenance.preregistration"):
        manifest = record_preregistration(
            tmp_path,
            runner="ExperimentRunner",
            arms=["default"],
            seeds=[0],
        )
    assert manifest is not None
    assert manifest.primary_endpoint is None
    loaded = json.loads((tmp_path / PREREGISTRATION_FILENAME).read_text(encoding="utf-8"))
    assert loaded["primary_endpoint"] is None
    assert "primary_endpoint=null" in caplog.text


def test_resume_match_keeps_original_created_at(tmp_path):
    first = _record(tmp_path)
    original = (tmp_path / PREREGISTRATION_FILENAME).read_text(encoding="utf-8")
    second = _record(tmp_path)
    assert second is not None
    assert second.created_at == first.created_at
    assert second.content_hash == first.content_hash
    assert (tmp_path / PREREGISTRATION_FILENAME).read_text(encoding="utf-8") == original


def test_resume_mismatch_refuses_to_continue(tmp_path):
    _record(tmp_path)
    with pytest.raises(PreregistrationMismatchError, match="preregistration mismatch"):
        _record(tmp_path, seeds=[9, 9, 9])


def test_replace_existing_overwrites_mismatched_manifest(tmp_path):
    _record(tmp_path)
    replaced = record_preregistration(
        tmp_path,
        runner="UnitTestRunner",
        arms=["control", "treatment"],
        seeds=[9],
        primary_endpoint="final_population",
        planned_analysis="paired_ttest",
        correction_method="holm_adjust",
        parameters={"num_steps": 10},
        replace_existing=True,
    )
    assert replaced is not None
    loaded = json.loads((tmp_path / PREREGISTRATION_FILENAME).read_text(encoding="utf-8"))
    assert loaded["seeds"] == [9]


def test_corrupt_manifest_is_rejected(tmp_path):
    path = tmp_path / PREREGISTRATION_FILENAME
    path.write_text("{not-json", encoding="utf-8")
    with pytest.raises(PreregistrationError, match="could not read"):
        load_preregistration(tmp_path)


def test_tampered_hash_is_rejected(tmp_path):
    _record(tmp_path)
    path = tmp_path / PREREGISTRATION_FILENAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["seeds"] = [42]
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(PreregistrationError, match="content hash mismatch"):
        load_preregistration(tmp_path)


def test_atomic_write_replaces_destination(tmp_path):
    target = tmp_path / "out.json"
    atomic_write_json(target, {"ok": True})
    assert json.loads(target.read_text(encoding="utf-8")) == {"ok": True}
    leftovers = [path for path in tmp_path.iterdir() if path.name.startswith(".preregistration_")]
    assert leftovers == []


def test_atomic_write_cleans_temp_file_on_replace_failure(tmp_path):
    target = tmp_path / "out.json"
    with patch("farm.provenance.preregistration.os.replace", side_effect=OSError("boom")):
        with pytest.raises(OSError, match="boom"):
            atomic_write_json(target, {"ok": True})
    assert not target.exists()
    leftovers = [path for path in tmp_path.iterdir() if path.name.startswith(".preregistration_")]
    assert leftovers == []


def test_record_does_not_touch_python_numpy_or_torch_rng(tmp_path):
    before = _rng_snapshot()
    _record(tmp_path)
    _assert_rng_unchanged(before)


def test_effective_environment_seed_treats_zero_fallback_as_absent():
    assert effective_environment_seed(None, 0) is None
    assert effective_environment_seed(None, 7) == 7
    assert effective_environment_seed(0, 7) == 0


def test_record_skips_when_results_dir_is_missing():
    assert record_preregistration(None, runner="R", arms=["a"], seeds=[1]) is None
    assert record_preregistration("", runner="R", arms=["a"], seeds=[1]) is None


def test_written_file_is_not_the_temp_name(tmp_path):
    _record(tmp_path)
    names = set(os.listdir(tmp_path))
    assert PREREGISTRATION_FILENAME in names
    assert not any(name.endswith(".tmp") for name in names)
