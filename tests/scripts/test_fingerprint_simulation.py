"""Tests for the cross-commit simulation fingerprint script."""

from __future__ import annotations

import random
import subprocess
import sys

import numpy as np
import pytest
import torch

from scripts.fingerprint_simulation import (
    DEFAULT_SEEDS,
    capture_fingerprint_state,
    capture_rng_state,
    canonicalize,
    default_scenarios,
    hash_snapshot,
    parse_args,
    run_scenario,
)


def test_import_does_not_rewrite_import_hooks() -> None:
    script = (
        "import sys\n"
        "before_path = list(sys.path)\n"
        "before_meta = list(sys.meta_path)\n"
        "import scripts.fingerprint_simulation\n"
        "assert sys.path == before_path\n"
        "assert all(finder in sys.meta_path for finder in before_meta)\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True)


def test_default_scenarios_cover_required_matrix() -> None:
    scenarios = default_scenarios()
    train_seeds = [scenario["seed"] for scenario in scenarios if scenario["train"] and scenario["agents"] is None]
    assert train_seeds == list(DEFAULT_SEEDS)
    assert any(not scenario["train"] for scenario in scenarios)
    assert any(scenario["agents"] and scenario["agents"] > 30 for scenario in scenarios)


def test_hash_snapshot_is_stable_and_detects_weight_and_rng_changes() -> None:
    torch.manual_seed(0)
    weights = {"layer.weight": torch.tensor([1.0, 2.0, 3.0])}
    snapshot = {
        "time": 1,
        "agents": [{"id": "a", "policy": {"policy_state_dict": weights}}],
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
        },
    }
    first = hash_snapshot(snapshot)
    second = hash_snapshot(snapshot)
    assert first == second

    altered_weights = {
        "time": 1,
        "agents": [{"id": "a", "policy": {"policy_state_dict": {"layer.weight": torch.tensor([1.0, 2.0, 3.5])}}}],
        "rng": snapshot["rng"],
    }
    assert hash_snapshot(altered_weights) != first

    random.random()
    altered_rng = dict(snapshot)
    altered_rng["rng"] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    assert hash_snapshot(altered_rng) != first


def test_canonicalize_hashes_array_bytes_not_object_ids() -> None:
    left = canonicalize(np.array([1.0, 2.0], dtype=np.float32))
    right = canonicalize(np.array([1.0, 2.0], dtype=np.float32))
    changed = canonicalize(np.array([1.0, 2.5], dtype=np.float32))
    assert left == right
    assert left != changed


def test_parse_args_accepts_scenario_filter() -> None:
    args = parse_args(["--scenario", "seed11-train", "--json", "--steps", "4"])
    assert args.scenario_names == ["seed11-train"]
    assert args.json is True
    assert args.steps == 4


@pytest.mark.determinism
def test_fingerprint_capture_includes_policy_weights_and_rng() -> None:
    result = run_scenario(
        scenario={"name": "seed11-train", "seed": 11, "train": True, "agents": None},
        environment_name="testing",
        steps=4,
        snapshot_steps=(1, 4),
    )
    assert set(result["snapshot_hashes"]) == {"1", "4"}
    assert result["final_hash"]
    assert result["snapshot_hashes"]["1"] != result["snapshot_hashes"]["4"]


@pytest.mark.determinism
def test_identical_fingerprint_runs_match_and_seed_change_diverges() -> None:
    kwargs = {
        "environment_name": "testing",
        "steps": 4,
        "snapshot_steps": (1, 4),
    }
    first = run_scenario(scenario={"name": "a", "seed": 11, "train": True, "agents": None}, **kwargs)
    second = run_scenario(scenario={"name": "a", "seed": 11, "train": True, "agents": None}, **kwargs)
    other_seed = run_scenario(scenario={"name": "b", "seed": 22, "train": True, "agents": None}, **kwargs)
    assert first["snapshot_hashes"] == second["snapshot_hashes"]
    assert first["final_hash"] == second["final_hash"]
    assert first["final_hash"] != other_seed["final_hash"]


@pytest.mark.determinism
def test_live_capture_records_policy_and_generators() -> None:
    from farm.config import SimulationConfig
    from farm.core.simulation import run_simulation

    config = SimulationConfig.from_centralized_config(environment="testing")
    config.database.use_in_memory_db = True
    config.database.persist_db_on_completion = False
    captured = {}

    def on_step_end(environment, _step_index):
        captured["state"] = capture_fingerprint_state(environment)

    env = run_simulation(
        num_steps=2,
        config=config,
        path=None,
        save_config=False,
        seed=11,
        disable_console_logging=True,
        on_step_end=on_step_end,
    )
    try:
        state = captured["state"]
        assert "rng" in state
        rng = capture_rng_state()
        assert set(state["rng"]) >= {"python", "numpy", "torch"}
        assert rng["python"] is not None
        learning_agents = [agent for agent in state["agents"] if agent["policy"] is not None]
        assert learning_agents, "expected at least one agent with policy weights"
        policy_state = learning_agents[0]["policy"]["policy_state_dict"]
        assert policy_state, "policy_state_dict should not be empty"
    finally:
        env.cleanup()
