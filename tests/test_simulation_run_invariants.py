"""Short run_simulation smoke checks against persisted SQLite state."""

import json
import sqlite3

import pytest

from farm.config import SimulationConfig
from farm.config.config import (
    DatabaseConfig,
    EnvironmentConfig,
    PopulationConfig,
    ResourceConfig,
)
from farm.core.simulation import run_simulation
from farm.provenance.runtime import clear_runtime_provenance_cache, collect_runtime_provenance
from farm.utils.identity import Identity


@pytest.mark.unit
@pytest.mark.db
def test_run_simulation_persisted_db_invariants(tmp_path):
    """Run a few steps into tmp_path and assert DB rows stay internally consistent."""
    simulation_id = str(Identity().simulation_id(prefix="inv"))
    num_steps = 5
    seed = 12345

    config = SimulationConfig(
        environment=EnvironmentConfig(width=50, height=50),
        resources=ResourceConfig(initial_resources=50),
        population=PopulationConfig(
            system_agents=2,
            independent_agents=2,
            control_agents=0,
        ),
        database=DatabaseConfig(use_in_memory_db=False),
    )
    config.seed = seed

    out_dir = tmp_path / "sim_out"
    out_dir.mkdir()
    path_str = str(out_dir)

    env = run_simulation(
        num_steps=num_steps,
        config=config,
        path=path_str,
        simulation_id=simulation_id,
        seed=seed,
    )

    db_file = out_dir / f"simulation_{simulation_id}.db"
    assert db_file.is_file(), f"expected database at {db_file}"

    con = sqlite3.connect(str(db_file))
    try:
        simulation_row = con.execute(
            "SELECT status, end_time, results_summary FROM simulations WHERE simulation_id = ?",
            (simulation_id,),
        ).fetchone()
        assert simulation_row is not None, (
            f"expected simulations row for simulation_id {simulation_id}"
        )
        status, end_time, _rs = simulation_row
        assert status == "completed"
        assert end_time is not None

        cnt, lo, hi = con.execute(
            "SELECT COUNT(*), MIN(step_number), MAX(step_number) FROM simulation_steps WHERE simulation_id = ?",
            (simulation_id,),
        ).fetchone()
        # One metrics row per environment.time at update(): 0..num_steps after loop + final update.
        assert cnt == num_steps + 1
        assert lo == 0
        assert hi == num_steps

        last_pop = con.execute(
            "SELECT total_agents FROM simulation_steps WHERE simulation_id = ? ORDER BY step_number DESC LIMIT 1",
            (simulation_id,),
        ).fetchone()[0]
        agent_rows = con.execute(
            "SELECT COUNT(*) FROM agents WHERE simulation_id = ?",
            (simulation_id,),
        ).fetchone()[0]
        assert last_pop == agent_rows

        first_pop = con.execute(
            "SELECT total_agents FROM simulation_steps WHERE simulation_id = ? ORDER BY step_number ASC LIMIT 1",
            (simulation_id,),
        ).fetchone()[0]
        births, deaths = con.execute(
            "SELECT COALESCE(SUM(births), 0), COALESCE(SUM(deaths), 0) FROM simulation_steps WHERE simulation_id = ?",
            (simulation_id,),
        ).fetchone()
        assert first_pop + births - deaths == last_pop

        cfg_raw, git_revision, git_dirty, python_version, package_versions = con.execute(
            "SELECT config_data, git_revision, git_dirty, python_version, package_versions "
            "FROM simulation_config WHERE simulation_id = ? ORDER BY timestamp DESC LIMIT 1",
            (simulation_id,),
        ).fetchone()
        cfg = json.loads(cfg_raw)
        assert cfg.get("seed") == seed
        assert git_revision
        assert git_dirty in (0, 1)
        assert python_version
        versions = json.loads(package_versions)
        assert versions.get("numpy")
        restored = SimulationConfig.from_dict(cfg)
        assert restored.seed == seed
        assert restored.environment.width == 50

        config_json = out_dir / "config.json"
        assert config_json.is_file()
        saved_config = json.loads(config_json.read_text())
        assert saved_config.get("seed") == seed
        assert "git_revision" not in saved_config
        assert saved_config["environment.width"] == 50
    finally:
        con.close()

    env.cleanup()


@pytest.mark.unit
@pytest.mark.db
def test_run_simulation_snapshots_provenance_before_writing_artifacts(tmp_path, monkeypatch):
    """git_dirty must be sampled before the run creates its database or config.json."""
    clear_runtime_provenance_cache()
    events: list[str] = []
    real_collect = collect_runtime_provenance

    def _tracking_collect():
        events.append("provenance")
        return real_collect()

    monkeypatch.setattr("farm.core.simulation.collect_runtime_provenance", _tracking_collect)

    original_open = open

    def _tracking_open(file, *args, **kwargs):
        if str(file).endswith("config.json"):
            events.append("config.json")
        return original_open(file, *args, **kwargs)

    monkeypatch.setattr("builtins.open", _tracking_open)

    config = SimulationConfig(
        environment=EnvironmentConfig(width=20, height=20),
        resources=ResourceConfig(initial_resources=10),
        population=PopulationConfig(system_agents=1, independent_agents=1, control_agents=0),
        database=DatabaseConfig(use_in_memory_db=False),
    )
    out_dir = tmp_path / "prov_order"
    out_dir.mkdir()
    env = run_simulation(
        num_steps=1,
        config=config,
        path=str(out_dir),
        simulation_id="prov-order",
        seed=1,
    )
    try:
        assert events[0] == "provenance"
        assert "config.json" in events
        assert events.index("provenance") < events.index("config.json")
        db_file = next(out_dir.glob("simulation_*.db"))
        assert db_file.is_file()
    finally:
        env.cleanup()
        clear_runtime_provenance_cache()
