"""Regression tests for bounded genome-id cache growth (#1277)."""

from __future__ import annotations

import pytest

from farm.config import SimulationConfig
from farm.config.config import EnvironmentConfig, PopulationConfig
from farm.core.agent import AgentComponentConfig, AgentFactory
from farm.core.environment import Environment
from farm.core.simulation import create_services_from_environment


def _make_environment(*, db_path: str | None, cache_cap: int = 6) -> tuple[Environment, AgentFactory]:
    config = SimulationConfig(
        environment=EnvironmentConfig(width=20, height=20),
        population=PopulationConfig(system_agents=0, independent_agents=0, control_agents=0),
        max_steps=20,
        seed=42,
    )
    environment = Environment(
        width=20,
        height=20,
        resource_distribution={"amount": 5},
        config=config,
        db_path=db_path,
    )
    environment._genome_id_cache_cap = cache_cap
    factory = AgentFactory(create_services_from_environment(environment))
    return environment, factory


def _add_agent(environment: Environment, factory: AgentFactory, agent_id: str, genome_id: str | None = None):
    agent = factory.create_default_agent(
        agent_id=agent_id,
        position=(1.0, 1.0),
        initial_resources=5.0,
        config=AgentComponentConfig.from_simulation_config(environment.config),
        environment=environment,
    )
    if genome_id is not None:
        agent.state._state = agent.state._state.model_copy(update={"genome_id": genome_id})
    environment.add_agent(agent, flush_immediately=True)
    return agent


def _seed_live_agents(environment: Environment, factory: AgentFactory, count: int, prefix: str) -> list:
    return [_add_agent(environment, factory, f"{prefix}_{index}") for index in range(count)]


@pytest.fixture
def db_environment():
    environment, factory = _make_environment(db_path=":memory:", cache_cap=6)
    try:
        yield environment, factory
    finally:
        environment.cleanup()


@pytest.fixture
def no_db_environment():
    environment, factory = _make_environment(db_path=None, cache_cap=6)
    try:
        yield environment, factory
    finally:
        environment.cleanup()


def test_dead_genome_id_is_not_reassigned_after_removal(db_environment):
    environment, factory = db_environment
    first = _add_agent(environment, factory, "agent_first")
    dead_genome_id = first.genome_id
    environment.remove_agent(first)

    second = _add_agent(environment, factory, "agent_second")

    assert dead_genome_id == "::1"
    assert second.genome_id == "::2"
    assert second.genome_id != dead_genome_id


def test_dead_genome_id_is_not_reassigned_after_cache_eviction(db_environment):
    environment, factory = db_environment
    live = _seed_live_agents(environment, factory, 6, "seed")
    historical_ids = {agent.genome_id for agent in live}

    for cycle in range(20):
        victim = live.pop(0)
        environment.remove_agent(victim)
        newborn = _add_agent(environment, factory, f"cycle_{cycle}")
        assert newborn.genome_id not in historical_ids
        historical_ids.add(newborn.genome_id)
        live.append(newborn)

    assert environment._genome_id_cache_complete is False
    assert environment._genome_id_cache == {agent.genome_id for agent in environment.agent_objects}
    assert "::1" not in environment._genome_id_cache

    # Model a restarted identity registry: uniqueness must still come from the DB.
    environment.identity._genome_id_registry.clear()
    environment._genome_id_cache = {
        agent.genome_id for agent in environment.agent_objects if agent.genome_id
    }
    environment._genome_id_cache_complete = False

    restarted = _add_agent(environment, factory, "after_eviction")
    assert restarted.genome_id not in historical_ids
    assert restarted.genome_id == f"::{len(historical_ids) + 1}"


def test_genome_id_cache_stays_bounded_over_deaths_and_births(db_environment):
    environment, factory = db_environment
    _seed_live_agents(environment, factory, 6, "seed")

    cache_sizes = []
    assigned_count = 6
    for cycle in range(40):
        victim = environment.agent_objects[0]
        environment.remove_agent(victim)
        _add_agent(environment, factory, f"churn_{cycle}")
        assigned_count += 1
        cache_sizes.append(len(environment._genome_id_cache))
        live_ids = {agent.genome_id for agent in environment.agent_objects}
        assert live_ids <= environment._genome_id_cache
        assert len(environment._genome_id_cache) <= max(
            environment._genome_id_cache_cap, len(environment.agents)
        )

    assert max(cache_sizes) <= environment._genome_id_cache_cap
    assert cache_sizes[-1] <= environment._genome_id_cache_cap
    # 6 seeds + 40 births assigned IDs; the cache must not retain all of them.
    assert len(environment._genome_id_cache) < assigned_count


def test_dead_genome_id_is_not_reassigned_without_database(no_db_environment):
    environment, factory = no_db_environment
    live = _seed_live_agents(environment, factory, 6, "nodb")
    historical_ids = {agent.genome_id for agent in live}
    dead_genome_id = live[0].genome_id

    for cycle in range(20):
        victim = live.pop(0)
        environment.remove_agent(victim)
        newborn = _add_agent(environment, factory, f"nodb_cycle_{cycle}")
        assert newborn.genome_id not in historical_ids
        historical_ids.add(newborn.genome_id)
        live.append(newborn)

    assert dead_genome_id not in {agent.genome_id for agent in environment.agent_objects}
    assert environment._genome_id_cache_complete is False
    assert len(environment._genome_id_cache) <= max(environment._genome_id_cache_cap, len(environment.agents))

    newborn = _add_agent(environment, factory, "nodb_after_eviction")
    assert newborn.genome_id != dead_genome_id
    assert newborn.genome_id not in historical_ids


def test_dead_preset_genome_id_is_not_reassigned_without_database(no_db_environment):
    environment, factory = no_db_environment
    preset = _add_agent(environment, factory, "preset_agent", genome_id="::10")
    live = [preset] + _seed_live_agents(environment, factory, 5, "nodb_preset")
    historical_ids = {agent.genome_id for agent in live}

    for cycle in range(20):
        victim = live.pop(0)
        environment.remove_agent(victim)
        newborn = _add_agent(environment, factory, f"nodb_preset_cycle_{cycle}")
        assert newborn.genome_id != "::10"
        assert newborn.genome_id not in historical_ids
        historical_ids.add(newborn.genome_id)
        live.append(newborn)

    assert "::10" not in environment._genome_id_cache
    assert environment._genome_id_cache_complete is False
    assert environment.identity._genome_id_registry.get("::", 0) >= 10

    newborn = _add_agent(environment, factory, "nodb_preset_after_eviction")
    assert newborn.genome_id != "::10"
    assert newborn.genome_id not in historical_ids
