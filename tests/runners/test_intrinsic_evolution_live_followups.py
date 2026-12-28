"""Live intrinsic-evolution follow-ups: random-arm births, birth logs, kept checkpoints."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from farm.config import SimulationConfig
from farm.core.decision.decision import TIANSHOU_AVAILABLE
from farm.runners import intrinsic_evolution_experiment as experiment_module
from farm.runners.intrinsic_evolution_checkpoint import load_checkpoint_payload, read_checkpoint_meta
from farm.runners.intrinsic_evolution_experiment import (
    BIRTH_LOG_FILENAME,
    InitialConditionsConfig,
    IntrinsicEvolutionExperiment,
    IntrinsicEvolutionExperimentConfig,
    IntrinsicEvolutionPolicy,
)

SEED = 11
FOUNDERS = 6
MAX_POPULATION = 10
FOUNDER_FOOD = 40
COLONY_STEPS = 40

requires_tianshou = pytest.mark.skipif(not TIANSHOU_AVAILABLE, reason="Tianshou required for live DQN modules")


def _breeding_config() -> SimulationConfig:
    config = SimulationConfig.from_centralized_config(environment="testing")
    config.debug = False
    config.verbose_logging = False
    config.seed = SEED
    population = config.population
    for agent_type in ("system_agents", "control_agents", "order_agents", "chaos_agents"):
        setattr(population, agent_type, 0)
    population.independent_agents = FOUNDERS
    population.max_population = MAX_POPULATION
    config.agent_behavior.initial_resource_level = FOUNDER_FOOD
    config.database.use_in_memory_db = True
    return config


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _opening_sequence(agent, draws: int = 12) -> list:
    rng = agent.behavior._control_arm_rng
    clone = random.Random()
    clone.setstate(rng.getstate())
    actions = ["a", "b", "c", "d"]
    return [clone.choice(actions) for _ in range(draws)]


@requires_tianshou
@pytest.mark.ml
def test_random_control_arm_births_get_independent_action_streams(tmp_path, monkeypatch):
    founder_ids: set[str] = set()
    opening_streams: dict[str, list] = {}
    real_run_simulation = experiment_module.run_simulation

    def _record(agent) -> None:
        if agent.agent_id not in opening_streams:
            opening_streams[agent.agent_id] = _opening_sequence(agent)

    def capturing_run(*args, **kwargs):
        original_ready = kwargs.get("on_environment_ready")

        def _on_environment_ready(environment):
            if original_ready is not None:
                original_ready(environment)
            founder_ids.update(agent.agent_id for agent in environment.alive_agent_objects)
            for agent in environment.alive_agent_objects:
                _record(agent)
            installed_add = environment.add_agent

            def _add_and_record(*add_args, **add_kwargs):
                installed_add(*add_args, **add_kwargs)
                for agent in environment.alive_agent_objects:
                    _record(agent)

            environment.add_agent = _add_and_record

        kwargs["on_environment_ready"] = _on_environment_ready
        return real_run_simulation(*args, **kwargs)

    monkeypatch.setattr(experiment_module, "run_simulation", capturing_run)
    IntrinsicEvolutionExperiment(
        _breeding_config(),
        IntrinsicEvolutionExperimentConfig(
            num_steps=COLONY_STEPS,
            snapshot_interval=COLONY_STEPS,
            install_default_initial_diversity=False,
            initial_conditions=InitialConditionsConfig(profile="legacy"),
            policy=IntrinsicEvolutionPolicy(
                mutation_rate=0.0,
                mutation_scale=0.0,
                selection_pressure="none",
                log_births=True,
                seed=SEED,
            ),
            output_dir=str(tmp_path),
            seed=SEED,
            control_arm="random",
        ),
    ).run()

    births = _read_jsonl(tmp_path / BIRTH_LOG_FILENAME)
    newborn_ids = [row["child_id"] for row in births]
    assert newborn_ids, "founders should have bred"
    assert founder_ids
    assert set(newborn_ids).isdisjoint(founder_ids)

    founder_streams = [tuple(opening_streams[agent_id]) for agent_id in founder_ids]
    newborn_streams = [tuple(opening_streams[agent_id]) for agent_id in newborn_ids]
    assert len(set(founder_streams)) == len(founder_streams)
    assert len(set(newborn_streams)) == len(newborn_streams)
    assert set(newborn_streams).isdisjoint(set(founder_streams))


@requires_tianshou
@pytest.mark.ml
def test_log_births_writes_one_row_per_offspring(tmp_path):
    dose = 0.5
    IntrinsicEvolutionExperiment(
        _breeding_config(),
        IntrinsicEvolutionExperimentConfig(
            num_steps=COLONY_STEPS,
            snapshot_interval=COLONY_STEPS,
            install_default_initial_diversity=False,
            initial_conditions=InitialConditionsConfig(profile="legacy"),
            policy=IntrinsicEvolutionPolicy(
                mutation_rate=0.0,
                mutation_scale=0.0,
                selection_pressure="none",
                inheritance_mode="dose",
                warmstart_dose=dose,
                log_births=True,
                seed=SEED,
            ),
            output_dir=str(tmp_path),
            seed=SEED,
        ),
    ).run()

    rows = _read_jsonl(tmp_path / BIRTH_LOG_FILENAME)
    assert rows, "founders should have bred"
    child_ids = [row["child_id"] for row in rows]
    assert len(child_ids) == len(set(child_ids))
    for row in rows:
        assert row["mode"] == "dose"
        assert row["dose"] == dose
        assert "outcome" in row
        assert row["parent_id"]
        assert row["child_id"]


@requires_tianshou
@pytest.mark.ml
def test_keep_checkpoint_retains_final_step_when_interval_does_not_divide(tmp_path):
    num_steps = 5
    checkpoint_interval = 3
    assert num_steps % checkpoint_interval != 0

    IntrinsicEvolutionExperiment(
        _breeding_config(),
        IntrinsicEvolutionExperimentConfig(
            num_steps=num_steps,
            snapshot_interval=num_steps,
            checkpoint_interval=checkpoint_interval,
            install_default_initial_diversity=False,
            initial_conditions=InitialConditionsConfig(profile="legacy"),
            output_dir=str(tmp_path),
            seed=SEED,
            keep_checkpoint=True,
        ),
    ).run()

    meta = read_checkpoint_meta(str(tmp_path))
    assert meta is not None
    assert meta.logical_step == num_steps
    payload = load_checkpoint_payload(str(tmp_path))
    assert payload is not None
    assert payload["logical_step"] == num_steps
