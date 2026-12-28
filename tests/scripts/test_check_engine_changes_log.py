"""Tests for the engine-changes log pull-request check."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from scripts.ci.check_engine_changes_log import (
    ENGINE_CHANGES_LOG,
    FINGERPRINT_LABEL,
    OPT_OUT_BODY_MARKER,
    OPT_OUT_LABEL,
    added_engine_change_row,
    count_table_data_rows,
    evaluate,
    is_guarded_path,
    list_changed_files,
    main,
)

_BASE_LOG = """\
# Engine changes

| Merged | PR | What changed | Results | Experiments affected |
|---|---|---|---|---|
| 2026-12-27 | [#1303](https://github.com/Dooders/AgentFarm/pull/1303) | Existing row. | Unchanged. | Default runs. |
"""

_NEW_ROW = (
    "| 2026-12-28 | [#1400](https://github.com/Dooders/AgentFarm/pull/1400) | "
    "New behaviour. | Results change. | Default runs. |\n"
)

_CORE_FILE = "farm/core/environment.py"
_CONFIG_FILE = "farm/config/default.yaml"
_CHECKPOINT_FILE = "farm/runners/intrinsic_evolution_checkpoint.py"


def _log_with_new_row() -> str:
    return _BASE_LOG + _NEW_ROW


def test_fingerprint_label_without_new_row_fails_even_with_opt_out() -> None:
    result = evaluate(
        changed_files=[_CORE_FILE],
        labels=[FINGERPRINT_LABEL, OPT_OUT_LABEL],
        pr_body=OPT_OUT_BODY_MARKER,
        base_log=_BASE_LOG,
        head_log=_BASE_LOG,
    )
    assert result.ok is False
    assert FINGERPRINT_LABEL in result.message
    assert "opt-out is not allowed" in result.message
    assert ENGINE_CHANGES_LOG in result.message
    assert "| Merged | PR | What changed | Results | Experiments affected |" in result.message


def test_fingerprint_label_with_new_row_passes() -> None:
    result = evaluate(
        changed_files=[_CORE_FILE],
        labels=[FINGERPRINT_LABEL],
        pr_body="",
        base_log=_BASE_LOG,
        head_log=_log_with_new_row(),
    )
    assert result.ok is True
    assert result.added_row is True


def test_core_path_without_row_or_opt_out_fails_with_clear_message() -> None:
    result = evaluate(
        changed_files=[_CORE_FILE, "tests/test_environment.py"],
        labels=[],
        pr_body="",
        base_log=_BASE_LOG,
        head_log=_BASE_LOG,
    )
    assert result.ok is False
    assert _CORE_FILE in result.message
    assert OPT_OUT_LABEL in result.message
    assert "Add a row in this format:" in result.message
    assert "|---|---|---|---|---|" in result.message


def test_core_path_with_opt_out_label_passes() -> None:
    result = evaluate(
        changed_files=[_CORE_FILE],
        labels=[OPT_OUT_LABEL],
        pr_body="",
        base_log=_BASE_LOG,
        head_log=_BASE_LOG,
    )
    assert result.ok is True
    assert result.opted_out is True


def test_core_path_with_opt_out_body_marker_passes() -> None:
    result = evaluate(
        changed_files=[_CONFIG_FILE],
        labels=[],
        pr_body=f"Refactor only.\n\n{OPT_OUT_BODY_MARKER}\n",
        base_log=_BASE_LOG,
        head_log=_BASE_LOG,
    )
    assert result.ok is True


def test_core_path_with_new_row_passes() -> None:
    result = evaluate(
        changed_files=[_CHECKPOINT_FILE],
        labels=[],
        pr_body="",
        base_log=_BASE_LOG,
        head_log=_log_with_new_row(),
    )
    assert result.ok is True
    assert result.guarded_files == (_CHECKPOINT_FILE,)


@pytest.mark.parametrize(
    "changed_files",
    [
        ["tests/test_environment.py"],
        ["docs/guides/continuous-integration.md"],
        ["benchmarks/run_benchmarks.py"],
        ["scripts/ci/check_engine_changes_log.py"],
        ["farm/charts/chart_simulation.py"],
        ["farm/core/visualization.py", "farm/core/analysis.py", "farm/core/decision/README.md"],
        ["farm/config/README.md"],
    ],
)
def test_non_core_paths_pass_without_row(changed_files: list[str]) -> None:
    result = evaluate(
        changed_files=changed_files,
        labels=[],
        pr_body="",
        base_log=_BASE_LOG,
        head_log=_BASE_LOG,
    )
    assert result.ok is True
    assert result.guarded_files == ()


def test_editing_existing_log_text_is_not_a_new_row() -> None:
    edited = _BASE_LOG.replace("Existing row.", "Existing row, wording tweak.")
    assert count_table_data_rows(_BASE_LOG) == 1
    assert count_table_data_rows(edited) == 1
    assert added_engine_change_row(_BASE_LOG, edited) is False

    result = evaluate(
        changed_files=[_CORE_FILE, ENGINE_CHANGES_LOG],
        labels=[],
        pr_body="",
        base_log=_BASE_LOG,
        head_log=edited,
    )
    assert result.ok is False
    assert "does not count" in result.message


def test_adding_a_real_table_row_counts() -> None:
    head = _log_with_new_row()
    assert added_engine_change_row(_BASE_LOG, head) is True
    result = evaluate(
        changed_files=[_CORE_FILE, ENGINE_CHANGES_LOG],
        labels=[],
        pr_body="",
        base_log=_BASE_LOG,
        head_log=head,
    )
    assert result.ok is True


@pytest.mark.parametrize(
    ("path", "guarded"),
    [
        ("farm/core/observations.py", True),
        ("farm/config/schema.py", True),
        ("farm/runners/intrinsic_evolution_checkpoint.py", True),
        ("farm/runners/experiment_runner.py", False),
        ("tests/core/test_environment.py", False),
        ("farm/core/visualization.py", False),
    ],
)
def test_guarded_path_selection(path: str, guarded: bool) -> None:
    assert is_guarded_path(path) is guarded


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)


def _init_repo(repo: Path) -> None:
    _git(repo, "init")
    _git(repo, "config", "user.email", "ci@example.com")
    _git(repo, "config", "user.name", "CI")
    (repo / "docs" / "research").mkdir(parents=True)
    (repo / "farm" / "core").mkdir(parents=True)
    (repo / ENGINE_CHANGES_LOG).write_text(_BASE_LOG, encoding="utf-8")
    (repo / _CORE_FILE).write_text("BASE = 1\n", encoding="utf-8")
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base")
    _git(repo, "branch", "-M", "dev")


def test_cli_fails_when_core_file_changes_without_row(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    _git(repo, "checkout", "-b", "feature")
    (repo / _CORE_FILE).write_text("BASE = 2\n", encoding="utf-8")
    _git(repo, "add", _CORE_FILE)
    _git(repo, "commit", "-m", "change core")

    exit_code = main(["--repo", str(repo), "--base", "dev", "--head", "HEAD"])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert _CORE_FILE in captured.err
    assert OPT_OUT_LABEL in captured.err


def test_cli_passes_when_core_file_changes_and_row_is_added(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    _git(repo, "checkout", "-b", "feature")
    (repo / _CORE_FILE).write_text("BASE = 2\n", encoding="utf-8")
    (repo / ENGINE_CHANGES_LOG).write_text(_log_with_new_row(), encoding="utf-8")
    _git(repo, "add", _CORE_FILE, ENGINE_CHANGES_LOG)
    _git(repo, "commit", "-m", "change core and log")

    exit_code = main(["--repo", str(repo), "--base", "dev", "--head", "HEAD"])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "passed" in captured.out


def test_cli_reads_labels_file(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    _git(repo, "checkout", "-b", "feature")
    (repo / _CORE_FILE).write_text("BASE = 2\n", encoding="utf-8")
    _git(repo, "add", _CORE_FILE)
    _git(repo, "commit", "-m", "change core")
    labels_file = tmp_path / "labels.txt"
    labels_file.write_text(f"{OPT_OUT_LABEL}\n", encoding="utf-8")

    exit_code = main(
        [
            "--repo",
            str(repo),
            "--base",
            "dev",
            "--head",
            "HEAD",
            "--labels-file",
            str(labels_file),
        ]
    )
    assert exit_code == 0


def test_list_changed_files_includes_rename_source(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    _git(repo, "checkout", "-b", "feature")
    (repo / "farm").mkdir(exist_ok=True)
    _git(repo, "mv", _CORE_FILE, "farm/environment.py")
    _git(repo, "commit", "-m", "rename core file out of farm/core")

    changed = list_changed_files(repo, "dev", "HEAD")
    assert _CORE_FILE in changed
    assert "farm/environment.py" in changed


def test_cli_fails_when_guarded_file_is_renamed_away(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    _git(repo, "checkout", "-b", "feature")
    _git(repo, "mv", _CORE_FILE, "farm/environment.py")
    _git(repo, "commit", "-m", "rename core file out of farm/core")

    exit_code = main(["--repo", str(repo), "--base", "dev", "--head", "HEAD"])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert _CORE_FILE in captured.err


def test_cli_ignores_base_commits_after_branch_point(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_repo(repo)
    _git(repo, "checkout", "-b", "feature")
    (repo / "README.md").write_text("docs only\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "docs only")

    _git(repo, "checkout", "dev")
    (repo / _CORE_FILE).write_text("BASE = 2\n", encoding="utf-8")
    (repo / ENGINE_CHANGES_LOG).write_text(_log_with_new_row(), encoding="utf-8")
    _git(repo, "add", _CORE_FILE, ENGINE_CHANGES_LOG)
    _git(repo, "commit", "-m", "later dev engine change")

    _git(repo, "checkout", "feature")
    exit_code = main(["--repo", str(repo), "--base", "dev", "--head", "HEAD"])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "passed" in captured.out
