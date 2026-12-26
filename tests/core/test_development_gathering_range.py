"""#1234: development gathering_range matches the observation window."""

from __future__ import annotations

from farm.config import SimulationConfig
from farm.core.action import gather_action
from farm.core.agent import AgentComponentConfig, AgentFactory
from farm.core.environment import Environment
from farm.core.observations import ObservationConfig
from farm.core.resources import Resource
from farm.core.simulation import create_services_from_environment


def _development_config() -> SimulationConfig:
    return SimulationConfig.from_centralized_config(environment="development", use_cache=False)


def _default_config() -> SimulationConfig:
    return SimulationConfig.from_centralized_config(environment="default", use_cache=False)


def _environment(config: SimulationConfig) -> Environment:
    return Environment(
        width=config.environment.width,
        height=config.environment.height,
        resource_distribution={"amount": 0},
        config=config,
        db_path=None,
    )


def _agent(environment: Environment, position: tuple[float, float]):
    services = create_services_from_environment(environment)
    agent = AgentFactory(services).create_default_agent(
        "gatherer",
        position,
        initial_resources=0.0,
        config=AgentComponentConfig.from_simulation_config(environment.config),
        environment=environment,
    )
    environment.add_agent(agent)
    return agent


def _place_only_resource(environment: Environment, position: tuple[float, float]) -> Resource:
    resource = Resource(
        resource_id=1,
        position=position,
        amount=10.0,
        max_amount=10.0,
        regeneration_rate=0.0,
    )
    environment.resources = [resource]
    environment.spatial_index.set_references(
        list(environment._agent_objects.values()),
        environment.resources,
    )
    environment.spatial_index.update()
    return resource


def test_development_gathering_range_matches_observation_window():
    development = _development_config()
    default = _default_config()
    observation_radius = ObservationConfig().R

    assert development.environment.width == 50
    assert development.environment.height == 50
    assert observation_radius == 6
    assert development.agent_behavior.gathering_range == 6
    assert default.agent_behavior.gathering_range == 30
    assert AgentComponentConfig.from_simulation_config(development).action.gathering_range == 6
    assert AgentComponentConfig.from_simulation_config(default).action.gathering_range == 30
    assert AgentComponentConfig.default().action.gathering_range == 30


def test_development_agent_beyond_perception_window_cannot_gather():
    config = _development_config()
    perception_radius = ObservationConfig().R
    environment = _environment(config)
    try:
        agent = _agent(environment, (25.0, 25.0))
        resource = _place_only_resource(environment, (25.0 + perception_radius + 1, 25.0))

        result = gather_action(agent)

        assert agent.config.action.gathering_range == 6
        assert result["success"] is False
        assert result["details"]["gathering_range"] == 6
        assert resource.amount == 10.0
    finally:
        environment.cleanup()


def test_development_agent_within_gathering_range_can_gather():
    config = _development_config()
    gathering_range = config.agent_behavior.gathering_range
    environment = _environment(config)
    try:
        agent = _agent(environment, (25.0, 25.0))
        resource = _place_only_resource(environment, (25.0 + gathering_range, 25.0))

        result = gather_action(agent)

        assert gathering_range == 6
        assert agent.config.action.gathering_range == 6
        assert result["success"] is True
        assert result["details"]["gathering_range"] == 6
        assert resource.amount < 10.0
        assert agent.resource_level > 0.0
    finally:
        environment.cleanup()
