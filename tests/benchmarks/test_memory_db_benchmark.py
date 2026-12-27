"""Regression tests for nested SimulationConfig writes in the memory_db benchmark."""

from unittest.mock import patch

import pytest

from benchmarks.core.experiments import ExperimentContext
from benchmarks.implementations.memory_db_benchmark import (
    DATABASE_ARMS,
    STRAY_FLAT_CONFIG_ATTRS,
    MemoryDBBenchmark,
)


def _context(tmp_path) -> ExperimentContext:
    return ExperimentContext(
        run_id="memory_db_test",
        output_dir=str(tmp_path),
        run_dir=str(tmp_path / "run"),
        iteration_index=0,
        seed=42,
        instruments=[],
        extras={},
    )


def _assert_no_stray_flat_attrs(config) -> None:
    stray = [name for name in STRAY_FLAT_CONFIG_ATTRS if name in config.__dict__]
    assert stray == [], f"SimulationConfig grew unused flat attributes: {stray}"


@pytest.fixture
def benchmark(tmp_path):
    bench = MemoryDBBenchmark(num_steps=7, num_agents=31)
    bench.setup(_context(tmp_path))
    try:
        yield bench
    finally:
        bench.teardown(_context(tmp_path))


def test_setup_writes_nested_simulation_config_fields(benchmark):
    config = benchmark.config
    assert config is not None
    assert config.environment.width == 100
    assert config.environment.height == 100
    assert config.population.system_agents == 10
    assert config.population.independent_agents == 10
    assert config.population.control_agents == 11
    assert config.resources.initial_resources == 20
    assert config.simulation_steps == 7
    _assert_no_stray_flat_attrs(config)


@pytest.mark.parametrize(
    ("arm", "use_in_memory_db", "persist_db_on_completion"),
    [
        ("disk", False, True),
        ("in_memory", True, False),
        ("in_memory_persist", True, True),
    ],
)
def test_each_arm_sets_nested_database_fields(
    benchmark, arm, use_in_memory_db, persist_db_on_completion
):
    assert DATABASE_ARMS[arm] == (use_in_memory_db, persist_db_on_completion)
    benchmark.apply_database_arm(arm)
    config = benchmark.config
    assert config is not None
    assert config.database.use_in_memory_db is use_in_memory_db
    assert config.database.persist_db_on_completion is persist_db_on_completion
    _assert_no_stray_flat_attrs(config)


def test_execute_once_applies_each_arm_before_running(benchmark, tmp_path):
    captured = []

    def fake_run_simulation(*, num_steps, config, path, save_config):
        captured.append(
            {
                "path": path,
                "use_in_memory_db": config.database.use_in_memory_db,
                "persist_db_on_completion": config.database.persist_db_on_completion,
                "width": config.environment.width,
                "system_agents": config.population.system_agents,
                "stray": [name for name in STRAY_FLAT_CONFIG_ATTRS if name in config.__dict__],
            }
        )
        return object()

    with patch(
        "benchmarks.implementations.memory_db_benchmark.run_simulation",
        side_effect=fake_run_simulation,
    ):
        results = benchmark.execute_once(_context(tmp_path))

    assert [entry["use_in_memory_db"] for entry in captured] == [False, True, True]
    assert [entry["persist_db_on_completion"] for entry in captured] == [True, False, True]
    assert all(entry["width"] == 100 for entry in captured)
    assert all(entry["system_agents"] == 10 for entry in captured)
    assert all(entry["stray"] == [] for entry in captured)
    assert set(results) >= {
        "disk_time",
        "memory_time",
        "memory_persist_time",
        "disk_to_memory_speedup",
        "disk_to_memory_persist_speedup",
    }
