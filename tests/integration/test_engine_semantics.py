"""Engine-level regression tests for movement and perception semantics."""

import pytest
import torch

from farm.config import SimulationConfig
from farm.core.action import ActionType, move_action
from farm.core.agent import AgentComponentConfig, AgentFactory, AgentServices
from farm.core.channels import Channel
from farm.core.environment import Environment
from farm.core.hyperparameter_chromosome import default_reward_weights
from farm.core.observations import ObservationConfig
from farm.core.resources import Resource
from farm.core.services.implementations import EnvironmentValidationService
from farm.core.simulation import run_simulation


@pytest.fixture
def moving_environment():
    config = SimulationConfig()
    config.agent_behavior.max_movement = 3
    environment = Environment(
        width=30,
        height=30,
        resource_distribution={"amount": 0},
        config=config,
        db_path=None,
    )
    services = AgentServices(spatial_service=environment.spatial_service)
    agent = AgentFactory(services).create_default_agent(
        "moving",
        (10.0, 10.0),
        config=AgentComponentConfig.from_simulation_config(config),
        environment=environment,
    )
    environment.add_agent(agent)
    try:
        yield environment, agent
    finally:
        environment.cleanup()


def test_agents_move(moving_environment, monkeypatch):
    environment, agent = moving_environment
    monkeypatch.setattr("farm.core.action.random.choice", lambda _: (1, 0))
    old_position = agent.position
    assert agent.config.movement.max_movement == 3
    assert isinstance(agent.services.validation_service, EnvironmentValidationService)
    assert agent.get_component("movement").validation_service is agent.validation_service

    environment.reset()
    environment.step(int(ActionType.MOVE))

    assert agent.position == (old_position[0] + agent.config.movement.max_movement, old_position[1])
    assert agent.get_component("movement").position == agent.position
    assert agent in environment.get_nearby_agents(agent.position, 0.1)
    assert agent not in environment.get_nearby_agents(old_position, 0.1)


def test_move_rejects_out_of_bounds_target(moving_environment, monkeypatch):
    _, agent = moving_environment
    agent.position = (0.0, 0.0)
    monkeypatch.setattr("farm.core.action.random.choice", lambda _: (-1, 0))

    result = move_action(agent)

    assert not result["success"]
    assert result["details"]["validation_service_available"]
    assert agent.position == agent.get_component("movement").position == (0.0, 0.0)


def test_add_agent_preserves_explicit_validation(moving_environment):
    environment, _ = moving_environment
    validation = EnvironmentValidationService(environment)
    services = AgentServices(
        spatial_service=environment.spatial_service,
        validation_service=validation,
    )
    agent = AgentFactory(services).create_default_agent("explicit", (5.0, 5.0), environment=environment)

    environment.add_agent(agent)

    assert agent.validation_service is validation
    assert agent.get_component("movement").validation_service is validation


@pytest.mark.parametrize("agent_position", [(8.0, 9.0), (25.0, 20.0)])
@pytest.mark.parametrize("observation_radius", [6, 4])
@pytest.mark.parametrize("use_simulation_config", [True, False])
def test_resources_channel_sees_nearby_resources(agent_position, observation_radius, use_simulation_config):
    """Every resource in range shows up at its own cell of the RESOURCES channel.

    Covers agents built from the simulation config and agents built with the default
    component config, whose ``perception_radius`` differs from the observation window.
    """
    config = SimulationConfig()
    config.observation = ObservationConfig(R=observation_radius)
    # (dx, dy) from the agent, including the outermost row and column of the window
    offsets = [(2, 0), (0, -2), (-2, 2), (-observation_radius, 0), (0, observation_radius)]
    environment = Environment(
        width=40,
        height=40,
        resource_distribution={"amount": 0},
        config=config,
        db_path=None,
        max_resource=10.0,
    )
    try:
        environment.resources = [
            Resource(
                resource_id=index,
                position=(agent_position[0] + dx, agent_position[1] + dy),
                amount=5.0,
                regeneration_rate=0.0,
            )
            for index, (dx, dy) in enumerate(offsets)
        ]
        services = AgentServices(spatial_service=environment.spatial_service)
        agent = AgentFactory(services).create_default_agent(
            "probe",
            agent_position,
            config=AgentComponentConfig.from_simulation_config(config) if use_simulation_config else None,
            environment=environment,
        )
        environment.add_agent(agent)
        environment.spatial_index.set_references(list(environment._agent_objects.values()), environment.resources)
        environment.spatial_index.update()

        resources_layer = agent._create_observation()[Channel.RESOURCES]

        size = 2 * observation_radius + 1
        expected = torch.zeros((size, size))
        for dx, dy in offsets:
            expected[observation_radius + dy, observation_radius + dx] = 0.5
        assert resources_layer.shape == (size, size)
        assert torch.allclose(resources_layer, expected)
    finally:
        environment.cleanup()


def _agent_transitions(agent) -> list[dict]:
    algorithm = getattr(getattr(agent.behavior, "decision_module", None), "algorithm", None)
    if algorithm is None:
        return []
    buffer = getattr(algorithm, "replay_buffer", None)
    if buffer is not None and hasattr(buffer, "buffer"):
        return list(buffer.buffer)
    memory = getattr(algorithm, "memory", None)
    if memory is None:
        return []
    return [
        {"reward": item[2], "done": item[4]}
        for item in memory
    ]


def test_every_death_stores_a_terminal_transition():
    """Every death stores exactly one ``done=True`` transition with the death penalty."""
    config = SimulationConfig.from_centralized_config(environment="development")
    config.database.use_in_memory_db = True
    config.database.persist_db_on_completion = False
    config.resources.initial_resources = 0
    known = {}

    def remember(environment):
        for agent in environment._agent_objects.values():
            known[agent.agent_id] = agent

    environment = run_simulation(
        num_steps=45,
        config=config,
        path=None,
        save_config=False,
        seed=22,
        disable_console_logging=True,
        on_environment_ready=remember,
        on_step_end=lambda env, _step: remember(env),
    )
    try:
        dead = [agent for agent in known.values() if not agent.alive]
        assert dead, "expected starvation deaths in a zero-resource run"
        death_penalty = default_reward_weights()["reward_death_penalty"]
        terminal_count = 0
        for agent in known.values():
            terminals = [transition for transition in _agent_transitions(agent) if transition["done"]]
            if agent.alive:
                assert terminals == []
            else:
                assert len(terminals) == 1
                assert terminals[0]["reward"] <= -death_penalty
                terminal_count += 1
        assert terminal_count == len(dead)
    finally:
        environment.cleanup()
