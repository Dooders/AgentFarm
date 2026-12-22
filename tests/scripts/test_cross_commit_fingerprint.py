"""Tests for the cross-commit fingerprint comparison helper."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.ci.cross_commit_fingerprint import (
    compare_reports,
    copy_fingerprint_script,
    farm_file_is_inside,
    first_divergent_step,
    parse_args,
)


def _report(root: Path, final_hash: str, step_hash: str = "aaa") -> dict:
    return {
        "farm_file": str(root / "farm" / "__init__.py"),
        "commit": "abc",
        "scenarios": [
            {
                "name": "seed11-train",
                "snapshot_hashes": {"1": step_hash, "20": step_hash},
                "final_hash": final_hash,
            }
        ],
    }


def test_parse_args_requires_base_and_forwards_fingerprint_flags() -> None:
    args = parse_args(["--base", "origin/dev", "--allow-mismatch", "--", "--steps", "4"])
    assert args.base == "origin/dev"
    assert args.allow_mismatch is True
    assert args.fingerprint_args == ["--", "--steps", "4"]


def test_farm_file_is_inside_rejects_other_trees(tmp_path: Path) -> None:
    head = tmp_path / "head"
    other = tmp_path / "other"
    (head / "farm").mkdir(parents=True)
    (other / "farm").mkdir(parents=True)
    farm_file = head / "farm" / "__init__.py"
    farm_file.write_text("", encoding="utf-8")
    assert farm_file_is_inside(str(farm_file), head) is True
    assert farm_file_is_inside(str(farm_file), other) is False


def test_copy_fingerprint_script_overwrites_baseline_hasher(tmp_path: Path) -> None:
    head = tmp_path / "head"
    base = tmp_path / "base"
    (head / "scripts").mkdir(parents=True)
    (base / "scripts").mkdir(parents=True)
    (head / "scripts" / "fingerprint_simulation.py").write_text("HEAD_SCRIPT\n", encoding="utf-8")
    (head / "scripts" / "__init__.py").write_text("HEAD_INIT\n", encoding="utf-8")
    (base / "scripts" / "fingerprint_simulation.py").write_text("BASE_SCRIPT\n", encoding="utf-8")

    copy_fingerprint_script(head, base)

    assert (base / "scripts" / "fingerprint_simulation.py").read_text(encoding="utf-8") == "HEAD_SCRIPT\n"
    assert (base / "scripts" / "__init__.py").read_text(encoding="utf-8") == "HEAD_INIT\n"


def test_compare_reports_matches_identical_hashes(tmp_path: Path) -> None:
    base_root = tmp_path / "base"
    head_root = tmp_path / "head"
    (base_root / "farm").mkdir(parents=True)
    (head_root / "farm").mkdir(parents=True)
    errors = compare_reports(
        _report(base_root, "same"),
        _report(head_root, "same"),
        base_root=base_root,
        head_root=head_root,
    )
    assert errors == []


def test_compare_reports_detects_hash_and_import_mismatches(tmp_path: Path) -> None:
    base_root = tmp_path / "base"
    head_root = tmp_path / "head"
    (base_root / "farm").mkdir(parents=True)
    (head_root / "farm").mkdir(parents=True)
    head_report = _report(head_root, "changed", step_hash="bbb")
    errors = compare_reports(
        _report(base_root, "same"),
        head_report,
        base_root=base_root,
        head_root=head_root,
    )
    assert any("seed11-train" in error and "step 1" in error for error in errors)

    stolen = _report(head_root, "same")
    stolen["farm_file"] = str(base_root / "farm" / "__init__.py")
    import_errors = compare_reports(
        _report(base_root, "same"),
        stolen,
        base_root=base_root,
        head_root=head_root,
    )
    assert any("head imported farm" in error for error in import_errors)


def test_first_divergent_step_reports_final_when_snapshots_match() -> None:
    base = {"snapshot_hashes": {"1": "aaa"}, "final_hash": "one"}
    head = {"snapshot_hashes": {"1": "aaa"}, "final_hash": "two"}
    assert first_divergent_step(base, head) == "final"
    assert first_divergent_step(base, base) is None


@pytest.mark.determinism
def test_cross_commit_fingerprint_matches_the_same_commit() -> None:
    from scripts.ci.cross_commit_fingerprint import compare_checkout_to_base

    repo_root = Path(__file__).resolve().parents[2]
    _base_report, _head_report, errors = compare_checkout_to_base(
        repo_root=repo_root,
        base="HEAD",
        fingerprint_args=[
            "--environment",
            "testing",
            "--steps",
            "4",
            "--snapshot-steps",
            "1,4",
            "--scenario",
            "seed11-train",
        ],
    )
    assert errors == []
