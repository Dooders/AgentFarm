"""Tests for simulation_config provenance columns, save/load, and schema upgrade."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pytest
from sqlalchemy import create_engine, inspect, text

from farm.config import SimulationConfig
from farm.database.database import SimulationDatabase
from farm.database.models import Base
from farm.database.utilities import (
    SIMULATION_CONFIG_PROVENANCE_COLUMNS,
    create_database_schema,
    ensure_simulation_config_provenance_columns,
)
from farm.provenance.runtime import CORE_PACKAGE_NAMES, clear_runtime_provenance_cache


PROVENANCE_COLUMN_NAMES = tuple(name for name, _ddl in SIMULATION_CONFIG_PROVENANCE_COLUMNS)


@pytest.fixture(autouse=True)
def _reset_provenance_cache():
    clear_runtime_provenance_cache()
    yield
    clear_runtime_provenance_cache()


def _legacy_sqlite_db(path: Path, config: dict) -> None:
    """Create a pre-provenance SQLite file with the historical simulation_config schema."""
    conn = sqlite3.connect(path)
    try:
        conn.executescript(
            """
            CREATE TABLE simulations (
                simulation_id VARCHAR(64) PRIMARY KEY,
                experiment_id VARCHAR(64),
                start_time DATETIME,
                end_time DATETIME,
                status VARCHAR(50),
                parameters JSON,
                results_summary JSON,
                simulation_db_path VARCHAR(255)
            );
            CREATE TABLE simulation_config (
                simulation_id VARCHAR(64),
                config_id INTEGER PRIMARY KEY,
                timestamp INTEGER NOT NULL,
                config_data VARCHAR(4096) NOT NULL
            );
            """
        )
        conn.execute(
            "INSERT INTO simulations (simulation_id, status, parameters) VALUES (?, ?, ?)",
            ("legacy-sim", "completed", json.dumps(config)),
        )
        conn.execute(
            "INSERT INTO simulation_config (simulation_id, timestamp, config_data) VALUES (?, ?, ?)",
            ("legacy-sim", 1, json.dumps(config)),
        )
        conn.commit()
    finally:
        conn.close()


class TestSaveAndLoadProvenance:
    def test_save_configuration_records_provenance_and_plain_config(self, tmp_path):
        db_path = tmp_path / "sim.db"
        db = SimulationDatabase(str(db_path), simulation_id="sim-1")
        config = SimulationConfig()
        config_dict = config.to_dict()
        original = json.loads(json.dumps(config_dict))
        db.add_simulation_record(
            simulation_id="sim-1",
            start_time=datetime.now(timezone.utc),
            status="running",
            parameters=config_dict,
        )

        db.save_configuration(config_dict)

        loaded = db.get_configuration()
        provenance = db.get_provenance()
        db.close()

        assert loaded == original
        assert config_dict == original
        assert "git_revision" not in loaded
        assert provenance["git_revision"]
        assert provenance["git_dirty"] in (True, False)
        assert provenance["python_version"]
        assert provenance["platform"]
        assert provenance["processor"]
        assert set(provenance["package_versions"]) == set(CORE_PACKAGE_NAMES)
        restored = SimulationConfig.from_dict(loaded)
        assert restored.agent_behavior.max_movement == config.agent_behavior.max_movement
        assert loaded["environment.width"] == config.environment.width

        conn = sqlite3.connect(db_path)
        try:
            row = conn.execute(
                "SELECT config_data, git_revision, git_dirty, python_version, package_versions "
                "FROM simulation_config"
            ).fetchone()
        finally:
            conn.close()
        stored_config = json.loads(row[0])
        assert stored_config["environment.width"] == config.environment.width
        assert row[1] == provenance["git_revision"]
        assert json.loads(row[4])["numpy"]

    def test_latest_readers_break_timestamp_ties_with_config_id(self, tmp_path):
        db_path = tmp_path / "ties.db"
        db = SimulationDatabase(str(db_path), simulation_id="sim-tie")
        db.add_simulation_record(
            simulation_id="sim-tie",
            start_time=datetime.now(timezone.utc),
            status="running",
            parameters={"seed": 1},
        )
        db.save_configuration({"seed": 1})
        db.save_configuration({"seed": 2})
        try:
            assert db.get_configuration()["seed"] == 2
            assert db.get_provenance()["git_revision"]
        finally:
            db.close()

    def test_get_configuration_still_returns_empty_dict_when_missing(self, tmp_path):
        db = SimulationDatabase(str(tmp_path / "empty.db"), simulation_id="sim-empty")
        try:
            assert db.get_configuration() == {}
            assert db.get_provenance() == {}
        finally:
            db.close()

    def test_effective_config_json_exceeds_legacy_varchar_limit(self):
        payload = json.dumps(SimulationConfig().to_dict())
        assert len(payload) > 4096


class TestSchemaUpgrade:
    def test_fresh_schema_includes_provenance_columns(self, tmp_path):
        engine = create_engine(f"sqlite:///{tmp_path / 'fresh.db'}")
        create_database_schema(engine, Base)
        columns = {column["name"] for column in inspect(engine).get_columns("simulation_config")}
        assert "config_data" in columns
        for name in PROVENANCE_COLUMN_NAMES:
            assert name in columns
        engine.dispose()

    def test_legacy_sqlite_db_upgrades_on_open_and_is_idempotent(self, tmp_path):
        db_path = tmp_path / "legacy.db"
        legacy_config = {"environment.width": 12, "environment.height": 8, "seed": 7}
        _legacy_sqlite_db(db_path, legacy_config)

        db = SimulationDatabase(str(db_path), simulation_id="legacy-sim")
        try:
            columns = {column["name"] for column in inspect(db.engine).get_columns("simulation_config")}
            for name in PROVENANCE_COLUMN_NAMES:
                assert name in columns
            assert db.get_configuration() == legacy_config
            provenance = db.get_provenance()
            assert provenance["git_revision"] is None
            assert provenance["package_versions"] is None

            db.save_configuration(legacy_config)
            upgraded = db.get_provenance()
            assert upgraded["git_revision"]
            assert upgraded["python_version"]
            assert db.get_configuration() == legacy_config
        finally:
            db.close()

        db_again = SimulationDatabase(str(db_path), simulation_id="legacy-sim")
        try:
            columns = [column["name"] for column in inspect(db_again.engine).get_columns("simulation_config")]
            for name in PROVENANCE_COLUMN_NAMES:
                assert columns.count(name) == 1
            ensure_simulation_config_provenance_columns(db_again.engine)
            columns_after = [column["name"] for column in inspect(db_again.engine).get_columns("simulation_config")]
            assert columns_after == columns
        finally:
            db_again.close()

    def test_ensure_columns_is_noop_without_simulation_config_table(self, tmp_path):
        engine = create_engine(f"sqlite:///{tmp_path / 'no_table.db'}")
        with engine.begin() as connection:
            connection.execute(text("CREATE TABLE unrelated (id INTEGER PRIMARY KEY)"))
        ensure_simulation_config_provenance_columns(engine)
        assert "simulation_config" not in inspect(engine).get_table_names()
        engine.dispose()
