"""Regression tests for releasing in-memory databases after close (#1274)."""

from __future__ import annotations

import gc
import tempfile
import threading
from pathlib import Path

import pytest

from farm.config import SimulationConfig
from farm.core.simulation import run_simulation
from farm.database.database import InMemorySimulationDatabase, SimulationDatabase

pytestmark = [pytest.mark.unit, pytest.mark.db]


def _count_inmemory_dbs() -> int:
    return sum(1 for obj in gc.get_objects() if isinstance(obj, InMemorySimulationDatabase))


def _monitor_memory_threads() -> list[threading.Thread]:
    threads = []
    for thread in threading.enumerate():
        target = getattr(thread, "_target", None)
        target_name = getattr(target, "__name__", "") if target is not None else ""
        if thread.is_alive() and (thread.name == "monitor_memory" or target_name == "monitor_memory"):
            threads.append(thread)
    return threads


def _collect() -> None:
    gc.collect()
    gc.collect()


def _run_cleaned_inmemory_simulation(steps: int = 2, seed: int = 42) -> None:
    config = SimulationConfig.from_centralized_config(environment="testing")
    config.seed = seed
    config.database.use_in_memory_db = True
    config.database.persist_db_on_completion = False
    config.database.in_memory_db_memory_limit_mb = 100

    with tempfile.TemporaryDirectory() as temp_dir:
        environment = run_simulation(
            num_steps=steps,
            config=config,
            path=temp_dir,
            save_config=False,
            seed=seed,
            disable_console_logging=True,
        )
        db = getattr(environment, "db", None)
        try:
            environment.cleanup()
        finally:
            if db is not None:
                db.close()
            environment.db = None
            del db
            del environment
    _collect()


def test_close_releases_inmemory_database_and_monitor_thread():
    db = InMemorySimulationDatabase(memory_limit_mb=100, simulation_id="release_unit")
    thread = db._memory_monitor_thread
    assert thread is not None
    assert thread.is_alive()

    db.close()
    db.close()  # idempotent
    del db
    _collect()

    assert not thread.is_alive()
    assert _count_inmemory_dbs() == 0
    assert _monitor_memory_threads() == []


def test_one_cleaned_inmemory_simulation_releases_database():
    _collect()
    _run_cleaned_inmemory_simulation(steps=2)

    assert _count_inmemory_dbs() == 0
    assert _monitor_memory_threads() == []


def test_three_cleaned_inmemory_simulations_do_not_accumulate():
    _collect()
    monitor_counts = []
    for _ in range(3):
        _run_cleaned_inmemory_simulation(steps=2)
        assert _count_inmemory_dbs() == 0
        monitor_counts.append(len(_monitor_memory_threads()))

    assert monitor_counts == [0, 0, 0]


def test_disk_database_close_is_idempotent_and_reusable(tmp_path: Path):
    db_path = tmp_path / "disk_release.db"
    db = SimulationDatabase(str(db_path), simulation_id="disk_release")
    db.close()
    db.close()

    reopened = SimulationDatabase(str(db_path), simulation_id="disk_release")
    try:
        pragmas = reopened.get_current_pragmas()
        assert "journal_mode" in pragmas
    finally:
        reopened.close()
