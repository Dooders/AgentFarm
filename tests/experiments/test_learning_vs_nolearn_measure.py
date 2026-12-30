"""Unit tests for learning-versus-no-learning database lookup helpers."""

from pathlib import Path

import pytest

from farm.experiments.learning_vs_nolearn.measure import (
    clear_simulation_databases,
    find_db,
    resolve_run_dir,
)


def test_find_db_returns_the_only_database(tmp_path: Path) -> None:
    db = tmp_path / "simulation_abc.db"
    db.write_bytes(b"")
    assert find_db(tmp_path) == db


def test_find_db_rejects_two_databases(tmp_path: Path) -> None:
    (tmp_path / "simulation_aaa.db").write_bytes(b"")
    (tmp_path / "simulation_zzz.db").write_bytes(b"")
    with pytest.raises(RuntimeError, match="multiple simulation DBs"):
        find_db(tmp_path)


def test_clear_simulation_databases_removes_db_and_sidecars(tmp_path: Path) -> None:
    (tmp_path / "simulation_old.db").write_bytes(b"old")
    (tmp_path / "simulation_old.db-wal").write_bytes(b"wal")
    (tmp_path / "keep.txt").write_text("keep", encoding="utf-8")
    clear_simulation_databases(tmp_path)
    assert list(tmp_path.glob("simulation_*.db*")) == []
    assert (tmp_path / "keep.txt").read_text(encoding="utf-8") == "keep"


def test_resolve_run_dir_falls_back_to_repo_layout(tmp_path: Path) -> None:
    raw_main = tmp_path / "raw" / "main"
    run_dir = raw_main / "learning__1001"
    run_dir.mkdir(parents=True)
    resolved = resolve_run_dir(
        "/original/machine/experiments/learning_vs_nolearn/raw/main/learning__1001",
        arm="learning",
        seed=1001,
        raw_main=raw_main,
    )
    assert resolved == run_dir
