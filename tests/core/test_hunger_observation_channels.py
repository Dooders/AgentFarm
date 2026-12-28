"""Opt-in SELF_RESOURCES and SELF_STARVATION channels (issue #1345)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from farm.config import SimulationConfig
from farm.config.config import EnvironmentConfig, PopulationConfig, ResourceConfig
from farm.core.agent import AgentComponentConfig, AgentFactory, AgentServices
from farm.core.channels import (
    DEFAULT_OBSERVATION_CHANNELS,
    NUM_CHANNELS,
    build_channel_registry,
    get_channel_registry,
    opt_in_channel_names,
    registered_channel_names,
    resolve_observation_channels,
)
from farm.core.environment import Environment
from farm.core.observations import AgentObservation, ObservationConfig

HUNGER = ["SELF_RESOURCES", "SELF_STARVATION"]
WITH_HUNGER = [*DEFAULT_OBSERVATION_CHANNELS, *HUNGER]


def _agent_with(level: float, counter: int, threshold: int = 10) -> SimpleNamespace:
    resource = SimpleNamespace(
        level=level, starvation_counter=counter, config=SimpleNamespace(starvation_threshold=threshold)
    )
    return SimpleNamespace(get_component=lambda name: resource if name == "resource" else None)


def _perceive(agent_object, channels=WITH_HUNGER, **config) -> tuple[AgentObservation, torch.Tensor]:
    observation = AgentObservation(ObservationConfig(R=3, fov_radius=3, **config), build_channel_registry(channels))
    observation.perceive_world(
        world_layers={"RESOURCES": torch.zeros(8, 8)},
        agent_world_pos=(4, 4),
        self_hp01=1.0,
        allies=[],
        enemies=[],
        agent_object=agent_object,
    )
    return observation, observation.tensor()


@pytest.fixture
def hunger_env():
    config = SimulationConfig(
        environment=EnvironmentConfig(width=16, height=16),
        population=PopulationConfig(system_agents=0, independent_agents=0, control_agents=0),
        resources=ResourceConfig(initial_resources=4, max_resource_amount=10),
        max_steps=8,
        seed=7,
    )
    config.observation = ObservationConfig(R=3, fov_radius=3, channels=WITH_HUNGER)
    env = Environment(
        width=16, height=16, resource_distribution={"amount": 2}, config=config, db_path=":memory:", seed=7
    )
    yield env
    env.cleanup()


def _add_learner(env: Environment):
    services = AgentServices(
        spatial_service=env.spatial_service,
        time_service=getattr(env, "time_service", None),
        metrics_service=getattr(env, "metrics_service", None),
        logging_service=getattr(env, "logging_service", None),
        validation_service=getattr(env, "validation_service", None),
        lifecycle_service=getattr(env, "lifecycle_service", None),
    )
    agent = AgentFactory(services).create_learning_agent(
        "learner",
        (4.0, 4.0),
        initial_resources=10.0,
        config=AgentComponentConfig.from_simulation_config(env.config),
        environment=env,
    )
    env.add_agent(agent)
    return agent


@pytest.mark.unit
def test_hunger_channels_are_off_by_default_and_outside_the_registry():
    assert opt_in_channel_names() == HUNGER
    assert not set(HUNGER) & set(resolve_observation_channels(None))
    assert not set(HUNGER) & set(registered_channel_names())
    assert get_channel_registry().num_channels == NUM_CHANNELS == 13


@pytest.mark.unit
def test_hunger_channels_resolve_by_name_and_keep_list_order():
    assert resolve_observation_channels(WITH_HUNGER) == WITH_HUNGER
    registry = build_channel_registry(WITH_HUNGER)
    assert [registry.get_index(name) for name in HUNGER] == [6, 7]
    with pytest.raises(ValueError, match="unknown channel 'SELF_HUNGER'"):
        resolve_observation_channels(["SELF_HP", "SELF_HUNGER"])


@pytest.mark.unit
@pytest.mark.parametrize(
    "level, counter, food, starvation",
    [
        (0.0, 0, 0.0, 0.0),
        (10.0, 0, 0.5, 0.0),
        (30.0, 0, 0.75, 0.0),
        (0.0, 4, 0.0, 0.4),
        (0.0, 12, 0.0, 1.0),
        # Just ate: the counter has not reset yet, but the agent is not starving.
        (10.0, 6, 0.5, 0.0),
    ],
)
@pytest.mark.parametrize("storage_mode", ["hybrid", "dense"])
def test_each_value_fills_its_plane(level, counter, food, starvation, storage_mode):
    _, tensor = _perceive(_agent_with(level, counter), storage_mode=storage_mode)
    assert torch.allclose(tensor[6], torch.full((7, 7), food))
    assert torch.allclose(tensor[7], torch.full((7, 7), starvation))


@pytest.mark.unit
def test_values_are_rewritten_each_tick_not_carried_over():
    observation, _ = _perceive(_agent_with(0.0, 5))
    observation.perceive_world(
        world_layers={"RESOURCES": torch.zeros(8, 8)},
        agent_world_pos=(4, 4),
        self_hp01=1.0,
        allies=[],
        enemies=[],
        agent_object=_agent_with(10.0, 0),
    )
    tensor = observation.tensor()
    assert float(tensor[6].max()) == pytest.approx(0.5)
    assert float(tensor[7].max()) == 0.0


@pytest.mark.unit
def test_planes_stay_zero_without_an_agent():
    _, tensor = _perceive(None)
    assert float(tensor[6:8].abs().sum()) == 0.0


@pytest.mark.unit
def test_hunger_planes_leave_the_default_planes_unchanged():
    agent = _agent_with(5.0, 2)
    _, default = _perceive(agent, channels=list(DEFAULT_OBSERVATION_CHANNELS))
    _, extended = _perceive(agent)
    assert torch.equal(extended[:6], default)


@pytest.mark.unit
def test_agent_and_environment_observations_both_show_hunger(hunger_env):
    agent = _add_learner(hunger_env)
    resource = agent.get_component("resource")
    assert hunger_env.observation_space().shape[0] == 8

    for level, counter in ((10.0, 0), (0.0, 3)):
        resource.level = level
        resource.starvation_counter = counter
        agent._invalidate_obs_cache()
        expected = (level / (level + 10.0), counter / resource.config.starvation_threshold)
        for tensor in (agent._create_observation().cpu().numpy(), hunger_env.observe(agent.agent_id)):
            assert tensor.shape[0] == 8
            np.testing.assert_allclose(tensor[6], expected[0], rtol=1e-6)
            np.testing.assert_allclose(tensor[7], expected[1], rtol=1e-6)
