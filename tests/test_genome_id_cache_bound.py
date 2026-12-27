"""Regression tests for bounded genome-id cache growth (#1277)."""

from __future__ import annotations

from unittest.mock import patch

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


def _add_agent(
    environment: Environment,
    factory: AgentFactory,
    agent_id: str,
    genome_id: str | None = None,
    *,
    parent_ids: list[str] | None = None,
    flush_immediately: bool = True,
):
    agent = factory.create_default_agent(
        agent_id=agent_id,
        position=(1.0, 1.0),
        initial_resources=5.0,
        config=AgentComponentConfig.from_simulation_config(environment.config),
        environment=environment,
    )
    updates = {}
    if genome_id is not None:
        updates["genome_id"] = genome_id
    if parent_ids is not None:
        updates["parent_ids"] = parent_ids
    if updates:
        agent.state._state = agent.state._state.model_copy(update=updates)
    environment.add_agent(agent, flush_immediately=flush_immediately)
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


def test_trim_skips_live_genome_scan_for_initial_agents_below_cap():
    config = SimulationConfig(
        environment=EnvironmentConfig(width=40, height=40),
        population=PopulationConfig(system_agents=0, independent_agents=0, control_agents=0),
        max_steps=20,
        seed=42,
    )
    seed_environment = Environment(
        width=40,
        height=40,
        resource_distribution={"amount": 5},
        config=config,
        db_path=None,
    )
    factory = AgentFactory(create_services_from_environment(seed_environment))
    initial_agents = [
        factory.create_default_agent(
            agent_id=f"bulk_{index}",
            position=(1.0, 1.0),
            initial_resources=5.0,
            config=AgentComponentConfig.from_simulation_config(config),
            environment=seed_environment,
        )
        for index in range(500)
    ]
    seed_environment.cleanup()

    call_count = 0
    original = Environment._live_genome_ids

    def _counting_live_genome_ids(self):
        nonlocal call_count
        call_count += 1
        return original(self)

    try:
        with patch.object(Environment, "_live_genome_ids", _counting_live_genome_ids):
            environment = Environment(
                width=40,
                height=40,
                resource_distribution={"amount": 5},
                config=config,
                db_path=None,
                initial_agents=initial_agents,
            )
        try:
            assert len(environment.agents) == 500
            assert len(environment._genome_id_cache) == 500
            assert environment._genome_id_cache_cap == 1024
            assert call_count == 0
        finally:
            environment.cleanup()
    finally:
        for agent in initial_agents:
            if getattr(agent, "environment", None) is seed_environment:
                agent.environment = None


def test_buffered_dead_offspring_genome_ids_are_not_reissued(db_environment):
    environment, factory = db_environment
    parent = _add_agent(environment, factory, "parent")
    historical_ids = {parent.genome_id}
    offspring = []
    for index in range(8):
        child = _add_agent(
            environment,
            factory,
            f"child_{index}",
            parent_ids=[parent.agent_id],
            flush_immediately=False,
        )
        historical_ids.add(child.genome_id)
        offspring.append(child)

    for child in offspring:
        environment.remove_agent(child)

    environment._trim_genome_id_cache()
    assert environment._genome_id_cache_complete is False
    assert parent.genome_id in environment._genome_id_cache

    for index in range(4):
        child = _add_agent(
            environment,
            factory,
            f"later_child_{index}",
            parent_ids=[parent.agent_id],
            flush_immediately=False,
        )
        assert child.genome_id not in historical_ids
        historical_ids.add(child.genome_id)

    assert historical_ids == {parent.genome_id} | {
        f"{parent.agent_id}:{counter}" for counter in range(1, 13)
    }


def test_shared_preset_genome_id_stays_live_after_one_holder_is_removed(no_db_environment):
    environment, factory = no_db_environment
    first = _add_agent(environment, factory, "shared_a", genome_id="shared-preset")
    second = _add_agent(environment, factory, "shared_b", genome_id="shared-preset")
    extras = _seed_live_agents(environment, factory, 6, "shared_extra")

    for extra in extras[:3]:
        environment.remove_agent(extra)

    environment.remove_agent(first)
    environment.remove_agent(first)  # already unregistered; must not drop the remaining holder

    assert second.genome_id in environment._live_genome_ids()
    environment._trim_genome_id_cache()
    assert second.genome_id in environment._genome_id_cache
    assert second.agent_id in environment._agent_objects


def test_preset_parentless_genome_id_advances_generated_counter(no_db_environment):
    environment, factory = no_db_environment
    preset = _add_agent(environment, factory, "preset_five", genome_id="::5")
    generated = _add_agent(environment, factory, "generated_parentless")

    assert preset.genome_id == "::5"
    assert generated.genome_id == "::6"
    assert environment.identity._genome_id_registry.get("::", 0) >= 6
