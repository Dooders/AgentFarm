"""Regression tests for releasing disk databases after close (#1275)."""

from __future__ import annotations

import gc
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import pytest
from sqlalchemy import event

from farm.config import SimulationConfig
from farm.core.simulation import run_simulation
from farm.database.data_logging import DataLogger
from farm.database.database import SimulationDatabase

pytestmark = [pytest.mark.unit, pytest.mark.db]


def _count_disk_dbs() -> int:
    return sum(1 for obj in gc.get_objects() if type(obj) is SimulationDatabase)


def _count_loggers() -> int:
    return sum(1 for obj in gc.get_objects() if isinstance(obj, DataLogger))


def _collect() -> None:
    gc.collect()
    gc.collect()


def _sqlite_pragma(db_path: Path, name: str):
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute(f"PRAGMA {name}").fetchone()[0]
    finally:
        conn.close()


def _sqlite_count(db_path: Path, table_name: str) -> int:
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
    finally:
        conn.close()


def _run_cleaned_disk_simulation(path: Path, steps: int = 2, seed: int = 42) -> Path:
    config = SimulationConfig.from_centralized_config(environment="testing")
    config.seed = seed
    config.database.use_in_memory_db = False
    config.database.persist_db_on_completion = False

    environment = run_simulation(
        num_steps=steps,
        config=config,
        path=str(path),
        save_config=False,
        seed=seed,
        disable_console_logging=True,
    )
    db = getattr(environment, "db", None)
    db_path = Path(db.db_path) if db is not None else None
    try:
        environment.cleanup()
    finally:
        if db is not None:
            db.close()
        environment.db = None
        del db
        del environment
    _collect()
    assert db_path is not None
    return db_path


def test_close_releases_disk_database_and_logger(tmp_path: Path):
    _collect()
    baseline_dbs = _count_disk_dbs()
    baseline_loggers = _count_loggers()

    db_path = tmp_path / "disk_release.db"
    db = SimulationDatabase(str(db_path), simulation_id="disk_release")
    db.add_simulation_record(
        simulation_id="disk_release",
        start_time=datetime.now(UTC),
        status="running",
        parameters={"seed": 42},
    )
    db.save_configuration({"seed": 42, "note": "disk-release"})
    pragmas_before = db.get_current_pragmas()
    listener = db._sqlite_pragma_listener
    engine = db.engine

    assert event.contains(engine, "connect", listener)
    db.close()
    db.close()  # idempotent
    db.cleanup()  # cleanup shares the close() release path

    assert db._closed is True
    assert db.logger.db is None
    assert db._sqlite_pragma_listener is None
    assert event.contains(engine, "connect", listener) is False

    del listener
    del engine
    del db
    _collect()

    assert _count_disk_dbs() == baseline_dbs
    assert _count_loggers() == baseline_loggers
    assert db_path.is_file()
    assert _sqlite_count(db_path, "simulation_config") >= 1
    assert str(_sqlite_pragma(db_path, "journal_mode")).lower() == str(pragmas_before["journal_mode"]).lower()

    reopened = SimulationDatabase(str(db_path), simulation_id="disk_release")
    try:
        pragmas_after = reopened.get_current_pragmas()
        assert pragmas_after["journal_mode"] == pragmas_before["journal_mode"]
        assert pragmas_after["foreign_keys"] == 1
        assert reopened.get_configuration()["note"] == "disk-release"
        reopened.close()
        reopened.close()
    finally:
        del reopened
        _collect()

    assert _count_disk_dbs() == baseline_dbs
    assert _count_loggers() == baseline_loggers


def test_cleanup_releases_disk_database_and_logger(tmp_path: Path):
    _collect()
    baseline_dbs = _count_disk_dbs()
    baseline_loggers = _count_loggers()

    db_path = tmp_path / "disk_cleanup.db"
    db = SimulationDatabase(str(db_path), simulation_id="disk_cleanup")
    listener = db._sqlite_pragma_listener
    engine = db.engine
    db.cleanup()
    db.cleanup()

    assert db._closed is True
    assert db.logger.db is None
    assert db._sqlite_pragma_listener is None
    assert event.contains(engine, "connect", listener) is False

    del listener
    del engine
    del db
    _collect()

    assert _count_disk_dbs() == baseline_dbs
    assert _count_loggers() == baseline_loggers
    assert db_path.is_file()


def test_cleaned_disk_simulation_releases_database_and_keeps_file(tmp_path: Path):
    _collect()
    baseline_dbs = _count_disk_dbs()
    baseline_loggers = _count_loggers()

    db_path = _run_cleaned_disk_simulation(tmp_path, steps=2)

    assert _count_disk_dbs() == baseline_dbs
    assert _count_loggers() == baseline_loggers
    assert db_path.is_file()
    step_rows = _sqlite_count(db_path, "simulation_steps")
    agent_rows = _sqlite_count(db_path, "agents")
    assert step_rows >= 1
    assert agent_rows >= 1

    reopened = SimulationDatabase(str(db_path), simulation_id="disk_sim_reopen")
    try:
        pragmas = reopened.get_current_pragmas()
        assert pragmas["foreign_keys"] == 1
        assert "journal_mode" in pragmas
        assert reopened.get_table_row_count("simulation_steps") == step_rows
        assert reopened.get_table_row_count("agents") == agent_rows
        reopened.close()
        reopened.close()
    finally:
        del reopened
        _collect()

    assert _count_disk_dbs() == baseline_dbs
    assert _count_loggers() == baseline_loggers
    assert db_path.is_file()
    assert _sqlite_count(db_path, "simulation_steps") == step_rows


def test_sequential_cleaned_disk_simulations_do_not_accumulate(tmp_path: Path):
    _collect()
    baseline_dbs = _count_disk_dbs()
    baseline_loggers = _count_loggers()

    for index in range(2):
        run_dir = tmp_path / f"run_{index}"
        run_dir.mkdir()
        db_path = _run_cleaned_disk_simulation(run_dir, steps=2, seed=42 + index)
        assert db_path.is_file()
        assert _count_disk_dbs() == baseline_dbs
        assert _count_loggers() == baseline_loggers


def test_cleanup_logs_flush_errors_without_raising(tmp_path: Path):
    db_path = tmp_path / "cleanup_flush_error.db"
    db = SimulationDatabase(str(db_path), simulation_id="cleanup_flush_error")
    try:
        with (
            patch.object(db.logger, "flush_all_buffers", side_effect=RuntimeError("flush boom")),
            patch("farm.database.database.logger") as mock_logger,
        ):
            db.cleanup()

        mock_logger.error.assert_called()
        error_messages = [
            call.args[0] for call in mock_logger.error.call_args_list if call.args
        ]
        assert any("flush boom" in str(message) for message in error_messages)
        assert db._closed is True
    finally:
        db.close()


def test_flush_all_buffers_warns_when_closed_with_pending_data(tmp_path: Path):
    db_path = tmp_path / "late_flush.db"
    db = SimulationDatabase(str(db_path), simulation_id="late_flush")
    try:
        db.logger.log_agent_action(step_number=0, agent_id="late_agent", action_type="move")
        assert db.logger.needs_flush is True
        db.logger.db = None

        with patch("farm.database.data_logging.logger") as mock_logger:
            db.logger.flush_all_buffers()

        mock_logger.warning.assert_called()
        warning_events = [
            call.args[0] for call in mock_logger.warning.call_args_list if call.args
        ]
        assert "flush_all_buffers_after_close" in warning_events
        assert db.logger.needs_flush is True
    finally:
        db.logger.db = db
        db.close()
