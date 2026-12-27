"""Default six-channel observation set (issue #1229)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from farm.config import SimulationConfig
from farm.config.config import EnvironmentConfig, PopulationConfig, ResourceConfig
from farm.core.agent import AgentComponentConfig, AgentFactory, AgentServices
from farm.core.channels import (
    DEFAULT_NUM_OBSERVATION_CHANNELS,
    DEFAULT_OBSERVATION_CHANNELS,
    NUM_CHANNELS,
    coerce_goal_world_pos,
    coerce_landmarks_world,
    get_channel_registry,
    registered_channel_names,
    resolve_observation_channels,
)
from farm.core.environment import Environment
from farm.core.observations import AgentObservation, ObservationConfig

GOLD_CHANNEL_ORDER = registered_channel_names()
THIRTEEN_CHANNEL_ENV = [name for name in GOLD_CHANNEL_ORDER if name not in ("GOAL", "LANDMARKS")]


def _sim_config(*, channels=None, seed: int = 11) -> SimulationConfig:
    config = SimulationConfig(
        environment=EnvironmentConfig(width=20, height=20),
        population=PopulationConfig(system_agents=0, independent_agents=0, control_agents=0),
        resources=ResourceConfig(initial_resources=4, max_resource_amount=10),
        max_steps=4,
        seed=seed,
    )
    if channels is None:
        config.observation = ObservationConfig(R=6, fov_radius=6)
    else:
        config.observation = ObservationConfig(R=6, fov_radius=6, channels=list(channels))
    return config


def _make_env(config: SimulationConfig) -> Environment:
    return Environment(
        width=config.environment.width,
        height=config.environment.height,
        resource_distribution={"amount": 3},
        config=config,
        db_path=":memory:",
        seed=config.seed,
    )


def _add_learning_agent(env: Environment, agent_id: str = "learner"):
    services = AgentServices(
        spatial_service=env.spatial_service,
        time_service=getattr(env, "time_service", None),
        metrics_service=getattr(env, "metrics_service", None),
        logging_service=getattr(env, "logging_service", None),
        validation_service=getattr(env, "validation_service", None),
        lifecycle_service=getattr(env, "lifecycle_service", None),
    )
    agent = AgentFactory(services).create_learning_agent(
        agent_id,
        (6.0, 6.0),
        initial_resources=8.0,
        config=AgentComponentConfig.from_simulation_config(env.config),
        environment=env,
    )
    env.add_agent(agent)
    return agent


@pytest.mark.unit
def test_default_environment_observation_space_and_tensor_are_six_channels():
    env = _make_env(_sim_config())
    try:
        assert resolve_observation_channels(None) == list(DEFAULT_OBSERVATION_CHANNELS)
        assert env.resolved_observation_channels == list(DEFAULT_OBSERVATION_CHANNELS)
        assert env.num_observation_channels == DEFAULT_NUM_OBSERVATION_CHANNELS == 6
        assert env.observation_space().shape == (6, 13, 13)
        assert get_channel_registry().num_channels == NUM_CHANNELS == 13

        agent = _add_learning_agent(env)
        live = agent.get_component("perception").get_observation_tensor()
        observed = env.observe(agent.agent_id)
        assert tuple(live.shape) == (6, 13, 13)
        assert observed.shape == (6, 13, 13)
    finally:
        env.cleanup()


@pytest.mark.unit
def test_six_default_planes_match_thirteen_channel_environment():
    env_six = _make_env(_sim_config(seed=19))
    env_full = _make_env(_sim_config(channels=THIRTEEN_CHANNEL_ENV, seed=19))
    try:
        agent_six = _add_learning_agent(env_six, "six")
        agent_full = _add_learning_agent(env_full, "full")
        env_six.spatial_index.update()
        env_full.spatial_index.update()

        live_six = (
            agent_six.get_component("perception").get_observation_tensor().detach().cpu().numpy()
        )
        live_full = (
            agent_full.get_component("perception").get_observation_tensor().detach().cpu().numpy()
        )
        observed_six = np.ascontiguousarray(env_six.observe(agent_six.agent_id))
        observed_full = np.ascontiguousarray(env_full.observe(agent_full.agent_id))

        assert live_six.shape[0] == 6
        assert live_full.shape[0] == len(THIRTEEN_CHANNEL_ENV)
        for compact_index, name in enumerate(DEFAULT_OBSERVATION_CHANNELS):
            full_index = env_full.channel_registry.get_index(name)
            np.testing.assert_array_equal(live_six[compact_index], live_full[full_index])
            np.testing.assert_array_equal(observed_six[compact_index], observed_full[full_index])
    finally:
        env_six.cleanup()
        env_full.cleanup()


@pytest.mark.unit
@pytest.mark.parametrize("channel", ["GOAL", "LANDMARKS"])
def test_enabling_goal_or_landmarks_without_world_source_raises(channel):
    channels = list(DEFAULT_OBSERVATION_CHANNELS) + [channel]
    with pytest.raises(ValueError, match=rf"{channel}.*world source"):
        _make_env(_sim_config(channels=channels))


@pytest.mark.unit
def test_configured_goal_world_pos_populates_goal_plane():
    channels = list(DEFAULT_OBSERVATION_CHANNELS) + ["GOAL"]
    config = _sim_config(channels=channels)
    config.observation.goal_world_pos = (8, 6)
    env = _make_env(config)
    try:
        agent = _add_learning_agent(env)
        env.spatial_index.update()
        observed = np.ascontiguousarray(env.observe(agent.agent_id))
        live = (
            agent.get_component("perception").get_observation_tensor().detach().cpu().numpy()
        )
        goal_idx = env.channel_registry.get_index("GOAL")
        # Agent starts at (6, 6) with R=6, so world (8, 6) maps to local (8, 6).
        assert observed[goal_idx, 8, 6] == pytest.approx(1.0)
        assert float(observed[goal_idx].sum()) == pytest.approx(1.0)
        assert live[goal_idx, 8, 6] == pytest.approx(1.0)
        assert float(live[goal_idx].sum()) == pytest.approx(1.0)
    finally:
        env.cleanup()


@pytest.mark.unit
def test_configured_landmarks_world_populates_landmarks_plane():
    channels = list(DEFAULT_OBSERVATION_CHANNELS) + ["LANDMARKS"]
    config = _sim_config(channels=channels)
    config.observation.landmarks_world = [(6, 8, 0.75)]
    env = _make_env(config)
    try:
        agent = _add_learning_agent(env)
        env.spatial_index.update()
        observed = np.ascontiguousarray(env.observe(agent.agent_id))
        landmark_idx = env.channel_registry.get_index("LANDMARKS")
        # Agent starts at (6, 6) with R=6, so world (6, 8) maps to local (6, 8).
        assert observed[landmark_idx, 6, 8] == pytest.approx(0.75)

        agent.position = (6.0, 7.0)  # Agent positions are (x, y)
        env.spatial_index.update()
        moved = np.ascontiguousarray(env.observe(agent.agent_id))
        live = (
            agent.get_component("perception").get_observation_tensor().detach().cpu().numpy()
        )
        # After moving to world (y, x) = (7, 6), landmark (6, 8) maps to local (5, 8).
        assert moved[landmark_idx, 5, 8] == pytest.approx(0.75)
        assert moved[landmark_idx, 6, 8] == pytest.approx(0.0)
        assert live[landmark_idx, 5, 8] == pytest.approx(0.75)
        assert live[landmark_idx, 6, 8] == pytest.approx(0.0)
    finally:
        env.cleanup()


@pytest.mark.unit
def test_numpy_goal_world_pos_populates_goal_plane():
    assert coerce_goal_world_pos(np.array([8, 6])) == (8, 6)
    assert coerce_goal_world_pos((np.int64(8), np.int64(6))) == (8, 6)
    assert coerce_goal_world_pos((float("nan"), 6)) is None
    assert coerce_landmarks_world([(6, 8, float("nan"))]) == []
    assert coerce_landmarks_world([(6, 8, 1.5)]) == []
    assert coerce_landmarks_world([(6, 8, 0.75)]) == [(6, 8, 0.75)]

    channels = list(DEFAULT_OBSERVATION_CHANNELS) + ["GOAL"]
    config = _sim_config(channels=channels)
    config.observation.goal_world_pos = (8, 6)
    env = _make_env(config)
    try:
        env.observation_config.goals = np.array([8, 6])
        env.observation_config.goal_world_pos = None
        env.config.observation.goals = np.array([8, 6])
        env.config.observation.goal_world_pos = None
        serialized = env.config.to_dict()
        json.dumps(serialized)
        assert serialized["observation"]["goals"] in ((8, 6), [8, 6])
        agent = _add_learning_agent(env)
        env.spatial_index.update()
        observed = np.ascontiguousarray(env.observe(agent.agent_id))
        goal_idx = env.channel_registry.get_index("GOAL")
        assert observed[goal_idx, 8, 6] == pytest.approx(1.0)
    finally:
        env.cleanup()


@pytest.mark.unit
@pytest.mark.parametrize(
    "channel,source_attr,source_value",
    [
        ("GOAL", "goals", []),
        ("GOAL", "goals", True),
        ("GOAL", "goals", "8,6"),
        ("LANDMARKS", "landmarks_world", []),
        ("LANDMARKS", "landmarks", True),
    ],
)
def test_unusable_goal_or_landmarks_source_raises(channel, source_attr, source_value):
    channels = list(DEFAULT_OBSERVATION_CHANNELS) + [channel]
    config = _sim_config(channels=channels)
    setattr(config.observation, source_attr, source_value)
    with pytest.raises(ValueError, match=rf"{channel}.*world source"):
        _make_env(config)


@pytest.mark.unit
def test_direct_perceive_world_still_accepts_goal_and_landmarks():
    observation = AgentObservation(ObservationConfig(R=3, fov_radius=3, storage_mode="dense"))
    world = torch.zeros(8, 8)
    observation.perceive_world(
        world_layers={"RESOURCES": world, "OBSTACLES": world},
        agent_world_pos=(4, 4),
        self_hp01=1.0,
        allies=[],
        enemies=[],
        goal_world_pos=(5, 5),
        landmarks_world=[(4, 6, 1.0)],
    )
    tensor = observation.tensor()
    assert tensor.shape[0] == NUM_CHANNELS
    assert tensor[observation.registry.get_index("GOAL"), 4, 4].item() == pytest.approx(1.0)
    assert tensor[observation.registry.get_index("LANDMARKS"), 3, 5].item() == pytest.approx(1.0)


@pytest.mark.unit
def test_direct_perceive_world_accumulates_landmarks_unless_replace_is_set():
    observation = AgentObservation(ObservationConfig(R=3, fov_radius=3, storage_mode="dense"))
    world = torch.zeros(8, 8)
    kwargs = dict(
        world_layers={"RESOURCES": world, "OBSTACLES": world},
        agent_world_pos=(4, 4),
        self_hp01=1.0,
        allies=[],
        enemies=[],
    )
    observation.perceive_world(**kwargs, landmarks_world=[(6, 4, 0.6)])
    observation.perceive_world(**kwargs, landmarks_world=[(4, 6, 0.8)])
    landmarks = observation.tensor()[observation.registry.get_index("LANDMARKS")]
    assert landmarks[5, 3].item() == pytest.approx(0.6)
    assert landmarks[3, 5].item() == pytest.approx(0.8)

    observation.perceive_world(
        **kwargs,
        landmarks_world=[(4, 6, 0.8)],
        replace_landmarks_world=True,
    )
    replaced = observation.tensor()[observation.registry.get_index("LANDMARKS")]
    assert replaced[5, 3].item() == pytest.approx(0.0)
    assert replaced[3, 5].item() == pytest.approx(0.8)


@pytest.mark.unit
def test_perceive_world_positional_recent_damage_is_not_rebound_to_landmarks():
    observation = AgentObservation(ObservationConfig(R=3, fov_radius=3, storage_mode="dense"))
    world = torch.zeros(8, 8)
    observation.perceive_world(
        {"RESOURCES": world, "OBSTACLES": world},
        (4, 4),
        1.0,
        [],
        [],
        None,
        [(4, 4, 1.0)],
    )
    tensor = observation.tensor()
    assert tensor[observation.registry.get_index("DAMAGE_HEAT"), 3, 3].item() == pytest.approx(1.0)
    assert tensor[observation.registry.get_index("LANDMARKS"), 3, 3].item() == pytest.approx(0.0)
