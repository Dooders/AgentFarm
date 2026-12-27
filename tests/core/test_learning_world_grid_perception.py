"""Learning-agent perception reads environmental and temporal world grids (#1228)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from farm.config import SimulationConfig
from farm.config.config import EnvironmentConfig, PopulationConfig, ResourceConfig
from farm.core.agent import AgentComponentConfig, AgentFactory, AgentServices
from farm.core.channels import registered_channel_names
from farm.core.environment import Environment
from farm.core.observations import ObservationConfig

WORLD_GRID_CHANNELS = (
    "OBSTACLES",
    "TERRAIN_COST",
    "DAMAGE_HEAT",
    "TRAILS",
    "ALLY_SIGNAL",
)
TEMPORAL_CHANNELS = ("DAMAGE_HEAT", "TRAILS", "ALLY_SIGNAL")
ACTIVE_CHANNELS = [
    "SELF_HP",
    "ALLIES_HP",
    "ENEMIES_HP",
    "RESOURCES",
    "VISIBILITY",
    "KNOWN_EMPTY",
]
WORLD_GRID_RUN_CHANNELS = ACTIVE_CHANNELS + list(WORLD_GRID_CHANNELS)
ENV_CHANNELS_WITHOUT_NAVIGATION = [
    name for name in registered_channel_names() if name not in ("GOAL", "LANDMARKS")
]
AGENT_POS = (4.0, 4.0)
WRITE_Y = 5
WRITE_X = 5
CHANNEL_VALUES = {
    "OBSTACLES": 1.0,
    "TERRAIN_COST": 0.5,
    "DAMAGE_HEAT": 0.8,
    "TRAILS": 0.7,
    "ALLY_SIGNAL": 0.6,
}


def _sim_config(*, channels=None, width: int = 16, height: int = 16, seed: int = 7) -> SimulationConfig:
    config = SimulationConfig(
        environment=EnvironmentConfig(width=width, height=height),
        population=PopulationConfig(system_agents=0, independent_agents=0, control_agents=0),
        resources=ResourceConfig(initial_resources=0, max_resource_amount=10),
        max_steps=8,
        seed=seed,
    )
    if channels is not None:
        config.observation = ObservationConfig(R=3, fov_radius=3, channels=list(channels))
    else:
        config.observation = ObservationConfig(R=3, fov_radius=3)
    return config


def _make_env(config: SimulationConfig) -> Environment:
    return Environment(
        width=config.environment.width,
        height=config.environment.height,
        resource_distribution={"amount": 0},
        config=config,
        db_path=":memory:",
        seed=config.seed,
    )


def _services(env: Environment) -> AgentServices:
    return AgentServices(
        spatial_service=env.spatial_service,
        time_service=getattr(env, "time_service", None),
        metrics_service=getattr(env, "metrics_service", None),
        logging_service=getattr(env, "logging_service", None),
        validation_service=getattr(env, "validation_service", None),
        lifecycle_service=getattr(env, "lifecycle_service", None),
    )


def _add_learning_agent(env: Environment, agent_id: str = "learner"):
    factory = AgentFactory(_services(env))
    agent = factory.create_learning_agent(
        agent_id,
        AGENT_POS,
        initial_resources=8.0,
        config=AgentComponentConfig.from_simulation_config(env.config),
        environment=env,
    )
    env.add_agent(agent)
    return agent


def _channel_index(env: Environment, name: str) -> int:
    return env.channel_registry.get_index(name)


def _live_tensor(agent) -> torch.Tensor:
    tensor = agent.get_component("perception").get_observation_tensor()
    assert isinstance(tensor, torch.Tensor)
    # Clone because AgentObservation reuses its dense cache on the next perceive.
    return tensor.detach().cpu().clone()


def _observe_tensor(env: Environment, agent) -> np.ndarray:
    return np.ascontiguousarray(env.observe(agent.agent_id))


def _assert_full_observation(env: Environment, live: torch.Tensor, observed: np.ndarray) -> None:
    expected_shape = (
        env.num_observation_channels,
        2 * env.observation_config.R + 1,
        2 * env.observation_config.R + 1,
    )
    assert tuple(live.shape) == expected_shape
    assert observed.shape == expected_shape
    # Guard against get_observation_tensor()'s swallowed-error fallback grid.
    assert tuple(live.shape) != (1, 11, 11)


def _write_channel(env: Environment, name: str, value: float, y: int = WRITE_Y, x: int = WRITE_X) -> None:
    if name in TEMPORAL_CHANNELS:
        env.deposit_temporal_events(name, [(y, x, value)], accumulate=False)
        return
    grid = np.zeros((env.height, env.width), dtype=np.float32)
    grid[y, x] = value
    env.set_environmental_layer(name, grid)


def _local_write_cell(env: Environment, agent) -> tuple[int, int]:
    radius = env.observation_config.R
    ax = int(np.floor(agent.position[0]))
    ay = int(np.floor(agent.position[1]))
    return (WRITE_Y - (ay - radius), WRITE_X - (ax - radius))


@pytest.fixture
def learning_world():
    env = _make_env(_sim_config())
    try:
        agent = _add_learning_agent(env)
        yield env, agent
    finally:
        env.cleanup()


@pytest.fixture
def world_grid_learning():
    env = _make_env(_sim_config(channels=WORLD_GRID_RUN_CHANNELS))
    try:
        agent = _add_learning_agent(env)
        yield env, agent
    finally:
        env.cleanup()


@pytest.mark.unit
def test_default_untouched_live_observation_matches_environment(learning_world):
    env, agent = learning_world
    live = _live_tensor(agent)
    observed = _observe_tensor(env, agent)
    _assert_full_observation(env, live, observed)
    np.testing.assert_allclose(live.numpy(), observed, rtol=0.0, atol=0.0)

    perception = agent.get_component("perception")
    layers = perception._create_world_layers()
    assert "RESOURCES" in layers
    for name in WORLD_GRID_CHANNELS:
        assert name not in layers
        assert name not in env.resolved_observation_channels
    for name in TEMPORAL_CHANNELS:
        assert env.temporal_grids.has_any_data(name) is False


@pytest.mark.unit
def test_untouched_default_run_skips_grid_window_reads(learning_world):
    env, agent = learning_world
    env_reads: list[str] = []
    temporal_reads: list[str] = []
    original_env_window = env.environmental_grids.get_window
    original_temporal_window = env.temporal_grids.get_window

    def _env_window(name, *args, **kwargs):
        env_reads.append(name)
        return original_env_window(name, *args, **kwargs)

    def _temporal_window(name, *args, **kwargs):
        temporal_reads.append(name)
        return original_temporal_window(name, *args, **kwargs)

    env.environmental_grids.get_window = _env_window
    env.temporal_grids.get_window = _temporal_window

    live = _live_tensor(agent)
    observed = _observe_tensor(env, agent)
    _assert_full_observation(env, live, observed)
    np.testing.assert_allclose(live.numpy(), observed, rtol=0.0, atol=0.0)

    assert env.environmental_grids.is_untouched("OBSTACLES")
    assert env.environmental_grids.is_untouched("TERRAIN_COST")
    assert env_reads == []
    assert temporal_reads == []

    shared = env._shared_zero_observation_window(7)
    shared_before = shared.clone()
    _live_tensor(agent)
    assert torch.equal(shared, shared_before)


@pytest.mark.unit
@pytest.mark.parametrize("channel_name", WORLD_GRID_CHANNELS)
def test_enabled_world_grid_channel_reaches_learning_agent(world_grid_learning, channel_name):
    env, agent = world_grid_learning
    value = CHANNEL_VALUES[channel_name]
    _write_channel(env, channel_name, value)

    live = _live_tensor(agent)
    observed = _observe_tensor(env, agent)
    _assert_full_observation(env, live, observed)

    index = _channel_index(env, channel_name)
    local_y, local_x = _local_write_cell(env, agent)
    assert live[index, local_y, local_x].item() == pytest.approx(value)
    assert observed[index, local_y, local_x] == pytest.approx(value)
    np.testing.assert_allclose(live[index].numpy(), observed[index], rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(live.numpy(), observed, rtol=0.0, atol=1e-6)

    if channel_name == "OBSTACLES":
        known_empty = _channel_index(env, "KNOWN_EMPTY")
        assert live[known_empty, local_y, local_x].item() == pytest.approx(0.0)
        assert observed[known_empty, local_y, local_x] == pytest.approx(0.0)


@pytest.mark.unit
def test_obstacles_known_empty_and_rotation_match_environment(world_grid_learning):
    env, agent = world_grid_learning
    _write_channel(env, "OBSTACLES", 1.0, y=4, x=5)

    unrotated_live = _live_tensor(agent)
    unrotated_observe = _observe_tensor(env, agent)
    _assert_full_observation(env, unrotated_live, unrotated_observe)
    np.testing.assert_allclose(unrotated_live.numpy(), unrotated_observe, rtol=0.0, atol=1e-6)

    # AgentCore stores heading on ``state``; both observation paths read
    # ``getattr(agent, "orientation", 0.0)``.
    agent.state.update_orientation(90.0)
    agent.orientation = 90.0
    rotated_live = _live_tensor(agent)
    rotated_observe = _observe_tensor(env, agent)
    _assert_full_observation(env, rotated_live, rotated_observe)
    np.testing.assert_allclose(rotated_live.numpy(), rotated_observe, rtol=0.0, atol=1e-6)

    obstacles = _channel_index(env, "OBSTACLES")
    assert not torch.equal(unrotated_live[obstacles], rotated_live[obstacles])
    known_empty = _channel_index(env, "KNOWN_EMPTY")
    np.testing.assert_allclose(
        rotated_live[known_empty].numpy(),
        rotated_observe[known_empty],
        rtol=0.0,
        atol=1e-6,
    )


@pytest.mark.unit
@pytest.mark.parametrize("disabled_channel", WORLD_GRID_CHANNELS)
def test_disabled_world_grid_channel_is_skipped_without_reads(disabled_channel):
    enabled = [name for name in ENV_CHANNELS_WITHOUT_NAVIGATION if name != disabled_channel]
    env = _make_env(_sim_config(channels=enabled))
    try:
        agent = _add_learning_agent(env)
        reads: list[str] = []
        original_env_window = env.environmental_grids.get_window
        original_temporal_window = env.temporal_grids.get_window
        original_has_any_data = env.temporal_grids.has_any_data

        def _env_window(name, *args, **kwargs):
            reads.append(name)
            return original_env_window(name, *args, **kwargs)

        def _temporal_window(name, *args, **kwargs):
            reads.append(name)
            return original_temporal_window(name, *args, **kwargs)

        def _has_any_data(name):
            reads.append(f"has_any_data:{name}")
            return original_has_any_data(name)

        env.environmental_grids.get_window = _env_window
        env.temporal_grids.get_window = _temporal_window
        env.temporal_grids.has_any_data = _has_any_data

        if disabled_channel in TEMPORAL_CHANNELS:
            env.temporal_grids.deposit(disabled_channel, [(WRITE_Y, WRITE_X, 1.0)], accumulate=False)
        else:
            grid = np.zeros((env.height, env.width), dtype=np.float32)
            grid[WRITE_Y, WRITE_X] = 1.0
            env.environmental_grids.set(disabled_channel, grid)

        live = _live_tensor(agent)
        layers = agent.get_component("perception")._create_world_layers()
        live_reads = list(reads)
        observed = _observe_tensor(env, agent)
        _assert_full_observation(env, live, observed)
        np.testing.assert_allclose(live.numpy(), observed, rtol=0.0, atol=1e-6)
        assert disabled_channel not in env.resolved_observation_channels
        assert live.shape[0] == len(enabled)
        assert disabled_channel not in layers
        assert disabled_channel not in live_reads
        assert f"has_any_data:{disabled_channel}" not in live_reads
    finally:
        env.cleanup()


@pytest.mark.unit
def test_all_world_grid_channels_disabled_still_builds_observation():
    env = _make_env(_sim_config(channels=ACTIVE_CHANNELS))
    try:
        agent = _add_learning_agent(env)
        live = _live_tensor(agent)
        observed = _observe_tensor(env, agent)
        _assert_full_observation(env, live, observed)
        np.testing.assert_allclose(live.numpy(), observed, rtol=0.0, atol=0.0)
        layers = agent.get_component("perception")._create_world_layers()
        for name in WORLD_GRID_CHANNELS:
            assert name not in layers
    finally:
        env.cleanup()


@pytest.mark.unit
def test_perception_reuses_buffers_after_world_grid_writes(world_grid_learning):
    env, agent = world_grid_learning
    perception = agent.get_component("perception")
    first = perception._create_world_layers()
    obstacle_ptr = first["OBSTACLES"].data_ptr()
    terrain_ptr = first["TERRAIN_COST"].data_ptr()

    _write_channel(env, "OBSTACLES", 1.0)
    _write_channel(env, "TERRAIN_COST", 0.5)
    _write_channel(env, "DAMAGE_HEAT", 0.8)

    second = perception._create_world_layers()
    assert second["OBSTACLES"].data_ptr() == obstacle_ptr
    assert second["TERRAIN_COST"].data_ptr() == terrain_ptr
    assert second["DAMAGE_HEAT"].data_ptr() == perception._temporal_layers["DAMAGE_HEAT"].data_ptr()
    local_y, local_x = _local_write_cell(env, agent)
    assert second["OBSTACLES"][local_y, local_x].item() == pytest.approx(1.0)
    assert second["TERRAIN_COST"][local_y, local_x].item() == pytest.approx(0.5)
    assert second["DAMAGE_HEAT"][local_y, local_x].item() == pytest.approx(0.8)
