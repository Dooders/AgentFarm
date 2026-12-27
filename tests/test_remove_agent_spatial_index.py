"""Regression tests for dropping dead agents from SpatialIndex on removal (#1276)."""

from __future__ import annotations

import gc

import pytest

from farm.config import SimulationConfig
from farm.config.config import EnvironmentConfig, PopulationConfig
from farm.core.agent import AgentCore, AgentFactory
from farm.core.agent.config.component_configs import AgentComponentConfig
from farm.core.environment import Environment
from farm.core.simulation import create_services_from_environment


def _count_agent_cores_for_environment(environment: Environment) -> int:
    gc.collect()
    return sum(
        1
        for obj in gc.get_objects()
        if isinstance(obj, AgentCore) and getattr(obj, "environment", None) is environment
    )


def _make_environment_with_agents(agent_count: int = 5) -> tuple[Environment, AgentFactory, list[AgentCore]]:
    config = SimulationConfig(
        environment=EnvironmentConfig(width=20, height=20),
        population=PopulationConfig(system_agents=0, independent_agents=0, control_agents=0),
        max_steps=10,
        seed=42,
    )
    environment = Environment(
        width=20,
        height=20,
        resource_distribution={"amount": 5},
        config=config,
        db_path=":memory:",
    )
    factory = AgentFactory(create_services_from_environment(environment))
    agent_config = AgentComponentConfig.from_simulation_config(config)
    agents: list[AgentCore] = []
    for index in range(agent_count):
        agent = factory.create_default_agent(
            agent_id=environment.get_next_agent_id(),
            position=(float(index), float(index)),
            initial_resources=5.0,
            config=agent_config,
            environment=environment,
        )
        environment.add_agent(agent)
        agents.append(agent)
    environment.spatial_index.update()
    return environment, factory, agents


@pytest.fixture
def populated_environment():
    environment, factory, agents = _make_environment_with_agents()
    try:
        yield environment, factory, agents
    finally:
        environment.cleanup()


def test_terminate_drops_dead_agent_from_spatial_index_without_birth(populated_environment):
    """After terminate() and update() with no birth, live counts match and the dead agent is gone."""
    environment, _factory, agents = populated_environment
    dead_agent = agents[0]
    dead_agent_id = dead_agent.agent_id
    surviving_ids = {agent.agent_id for agent in agents[1:]}

    dead_agent.terminate()
    agents[0] = None
    del dead_agent

    environment.spatial_index.update()
    gc.collect()

    live_agent_count = len(environment.agent_objects)
    agent_core_count = _count_agent_cores_for_environment(environment)
    spatial_index_count = len(environment.spatial_index._agents)
    spatial_index_ids = {agent.agent_id for agent in environment.spatial_index._agents}

    assert live_agent_count == agent_core_count == spatial_index_count
    assert live_agent_count == len(surviving_ids)
    assert dead_agent_id not in spatial_index_ids
    assert spatial_index_ids == surviving_ids
    assert all(agent.agent_id != dead_agent_id for agent in environment.spatial_index._agents)


def test_later_birth_adds_new_agent_to_spatial_index_and_queries(populated_environment):
    """A birth after removal still registers the new agent and spatial queries find it."""
    environment, factory, agents = populated_environment
    dead_agent = agents[0]
    dead_agent_id = dead_agent.agent_id

    dead_agent.terminate()
    agents[0] = None
    del dead_agent
    environment.spatial_index.update()

    birth_position = (10.0, 10.0)
    newborn = factory.create_default_agent(
        agent_id=environment.get_next_agent_id(),
        position=birth_position,
        initial_resources=5.0,
        config=AgentComponentConfig.from_simulation_config(environment.config),
        environment=environment,
    )
    environment.add_agent(newborn)
    environment.spatial_index.update()
    gc.collect()

    spatial_index_ids = {agent.agent_id for agent in environment.spatial_index._agents}
    nearby = environment.spatial_index.get_nearby(birth_position, 1.0, ["agents"])
    nearby_ids = {agent.agent_id for agent in nearby["agents"]}

    assert newborn.agent_id in spatial_index_ids
    assert dead_agent_id not in spatial_index_ids
    assert newborn.agent_id in nearby_ids
    assert dead_agent_id not in nearby_ids
    assert len(environment.agent_objects) == len(environment.spatial_index._agents)
    assert _count_agent_cores_for_environment(environment) == len(environment.agent_objects)
