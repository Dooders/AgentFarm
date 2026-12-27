"""Per-run observation channel sets (issue #1227)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from farm.config import SimulationConfig
from farm.config.config import EnvironmentConfig, PopulationConfig, ResourceConfig
from farm.core.agent import AgentComponentConfig, AgentFactory, AgentServices
from farm.core.channels import (
    BUILTIN_CHANNEL_NAMES,
    DEFAULT_OBSERVATION_CHANNELS,
    NUM_CHANNELS,
    ChannelBehavior,
    ChannelHandler,
    build_channel_registry,
    get_channel_registry,
    registered_channel_names,
    register_channel,
    resolve_observation_channels,
)
from farm.core.environment import Environment
from farm.core.observations import AgentObservation, ObservationConfig
from farm.core.policy_inheritance import apply_lamarckian_policy_warmstart
from farm.runners.intrinsic_evolution_checkpoint import (
    build_checkpoint_payload,
    restore_environment_from_checkpoint,
)
from farm.utils.logging.test_helpers import capture_logs

ACTIVE_CHANNELS = list(DEFAULT_OBSERVATION_CHANNELS)
CUSTOM_SUBSET = ["SELF_HP", "RESOURCES", "VISIBILITY", "KNOWN_EMPTY"]
# All registered channels except GOAL/LANDMARKS, which need a world source.
FULL_ENV_CHANNELS = [
    name for name in registered_channel_names() if name not in ("GOAL", "LANDMARKS")
]


def _sim_config(*, channels=None, width: int = 16, height: int = 16, seed: int = 7) -> SimulationConfig:
    config = SimulationConfig(
        environment=EnvironmentConfig(width=width, height=height),
        population=PopulationConfig(system_agents=0, independent_agents=0, control_agents=0),
        resources=ResourceConfig(initial_resources=4, max_resource_amount=10),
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
        resource_distribution={"amount": 2},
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
        (4.0, 4.0),
        initial_resources=8.0,
        config=AgentComponentConfig.from_simulation_config(env.config),
        environment=env,
    )
    env.add_agent(agent)
    return agent


def _first_conv2d(module: nn.Module) -> nn.Conv2d:
    for child in module.modules():
        if isinstance(child, nn.Conv2d):
            return child
    raise AssertionError("policy network has no Conv2d layer")


def _policy_module(agent) -> nn.Module:
    algorithm = agent.behavior.decision_module.algorithm
    policy = getattr(algorithm, "policy", None)
    if isinstance(policy, nn.Module):
        return policy
    model = getattr(algorithm, "model", None)
    if isinstance(model, nn.Module):
        return model
    raise AssertionError("learning agent has no policy module")


@pytest.mark.unit
def test_default_none_resolves_to_six_active_channels():
    assert resolve_observation_channels(None) == list(DEFAULT_OBSERVATION_CHANNELS)
    assert len(DEFAULT_OBSERVATION_CHANNELS) == 6
    assert len(registered_channel_names()) == NUM_CHANNELS
    registry = build_channel_registry(registered_channel_names())
    for index, name in enumerate(registered_channel_names()):
        assert registry.get_index(name) == index
        assert get_channel_registry().get_index(name) == index


@pytest.mark.unit
def test_direct_agent_observation_keeps_all_registered_channels():
    observation = AgentObservation(ObservationConfig(R=3, channels=list(ACTIVE_CHANNELS)))
    assert observation.registry.num_channels == NUM_CHANNELS
    assert observation.tensor().shape[0] == NUM_CHANNELS


@pytest.mark.unit
@pytest.mark.parametrize("channels", [ACTIVE_CHANNELS, CUSTOM_SUBSET])
def test_custom_channel_list_sets_consistent_channel_count(channels):
    config = _sim_config(channels=channels)
    env = _make_env(config)
    try:
        expected = len(channels)
        space = env.observation_space()
        assert space.shape[0] == expected
        assert env.num_observation_channels == expected
        assert env.observation_config.channels == list(channels)

        agent = _add_learning_agent(env)
        perception = agent.get_component("perception")
        tensor = perception.agent_observation.tensor()
        assert tuple(tensor.shape)[0] == expected
        env_obs = env.observe(agent.agent_id)
        assert env_obs.shape[0] == expected

        conv = _first_conv2d(_policy_module(agent))
        assert conv.in_channels == expected

        algorithm = agent.behavior.decision_module.algorithm
        algorithm.store_experience(env_obs, 0, 0.0, env_obs, False)
        replay = algorithm.replay_buffer
        stored_shape = getattr(replay, "_obs_shape", None)
        if stored_shape is None and len(replay) > 0:
            stored_shape = np.asarray(replay.buffer[0]["state"]).shape
        assert stored_shape is not None
        assert stored_shape[0] == expected
    finally:
        env.cleanup()


@pytest.mark.unit
def test_two_environments_with_different_channel_sets_do_not_interfere():
    env_small = _make_env(_sim_config(channels=ACTIVE_CHANNELS, seed=11))
    env_full = _make_env(_sim_config(channels=FULL_ENV_CHANNELS, seed=13))
    try:
        agent_small = _add_learning_agent(env_small, "small")
        agent_full = _add_learning_agent(env_full, "full")

        assert env_small.observation_space().shape[0] == len(ACTIVE_CHANNELS)
        assert env_full.observation_space().shape[0] == len(FULL_ENV_CHANNELS)
        small_obs = agent_small.get_component("perception").agent_observation.tensor()
        full_obs = agent_full.get_component("perception").agent_observation.tensor()
        assert small_obs.shape[0] == len(ACTIVE_CHANNELS)
        assert full_obs.shape[0] == len(FULL_ENV_CHANNELS)

        env_small.observe(agent_small.agent_id)
        env_full.observe(agent_full.agent_id)
        assert get_channel_registry().num_channels == NUM_CHANNELS
        assert env_small.channel_registry.get_index("KNOWN_EMPTY") == ACTIVE_CHANNELS.index("KNOWN_EMPTY")
        assert env_full.channel_registry.get_index("ALLY_SIGNAL") == FULL_ENV_CHANNELS.index("ALLY_SIGNAL")
        assert get_channel_registry().get_index("LANDMARKS") == 12
    finally:
        env_small.cleanup()
        env_full.cleanup()


@pytest.mark.unit
@pytest.mark.parametrize(
    "channels",
    [
        [name for name in ACTIVE_CHANNELS if name != "OBSTACLES"],
        ["SELF_HP", "RESOURCES", "KNOWN_EMPTY"],
    ],
)
def test_known_empty_updates_when_obstacles_or_visibility_disabled(channels):
    registry = build_channel_registry(channels)
    observation = AgentObservation(
        ObservationConfig(R=3, fov_radius=3, storage_mode="dense"),
        registry,
    )
    world = torch.zeros(8, 8)
    observation.perceive_world(
        world_layers={"RESOURCES": world, "OBSTACLES": world},
        agent_world_pos=(4, 4),
        self_hp01=1.0,
        allies=[],
        enemies=[],
    )
    known_empty = observation.tensor()[registry.get_index("KNOWN_EMPTY")]
    assert float(known_empty.sum().item()) > 0.0


@pytest.mark.unit
def test_writes_to_disabled_channels_raise_clear_errors():
    env = _make_env(_sim_config(channels=ACTIVE_CHANNELS))
    try:
        grid = np.zeros((env.height, env.width), dtype=np.float32)
        with pytest.raises(ValueError, match="OBSTACLES.*disabled"):
            env.set_environmental_layer("OBSTACLES", grid)
        with pytest.raises(ValueError, match="DAMAGE_HEAT.*disabled"):
            env.deposit_temporal_events("DAMAGE_HEAT", [(2, 2, 1.0)])

        # Unknown temporal names and missing temporal grids stay no-ops.
        env.deposit_temporal_events("NOT_A_CHANNEL", [(2, 2, 1.0)])
        env.temporal_grids = None
        env.deposit_temporal_events("DAMAGE_HEAT", [(2, 2, 1.0)])
    finally:
        env.cleanup()


@pytest.mark.unit
def test_parent_to_child_policy_warm_start_with_custom_channels():
    env = _make_env(_sim_config(channels=ACTIVE_CHANNELS))
    try:
        parent = _add_learning_agent(env, "parent")
        child = AgentFactory(_services(env)).create_learning_agent(
            "child",
            (4.0, 4.0),
            initial_resources=8.0,
            config=AgentComponentConfig.from_simulation_config(env.config),
            environment=env,
        )
        parent_conv = _first_conv2d(_policy_module(parent))
        child_conv = _first_conv2d(_policy_module(child))
        assert parent_conv.in_channels == len(ACTIVE_CHANNELS)
        assert child_conv.in_channels == len(ACTIVE_CHANNELS)

        with torch.no_grad():
            parent_conv.weight.fill_(0.25)
        reason = apply_lamarckian_policy_warmstart(parent, child)
        assert reason is None
        assert torch.allclose(child_conv.weight, parent_conv.weight)
    finally:
        env.cleanup()


@pytest.mark.unit
@pytest.mark.parametrize(
    "channels, match",
    [
        ([], "non-empty"),
        (["SELF_HP", "NOT_A_CHANNEL"], "unknown"),
        (["SELF_HP", "SELF_HP"], "duplicate"),
    ],
)
def test_invalid_channel_lists_raise_at_environment_creation(channels, match):
    config = _sim_config(channels=channels)
    with pytest.raises(ValueError, match=match):
        _make_env(config)


@pytest.mark.unit
def test_resolved_channel_list_is_recorded_in_saved_config():
    default_config = SimulationConfig(
        environment=EnvironmentConfig(width=12, height=12),
        population=PopulationConfig(system_agents=0, independent_agents=0, control_agents=0),
        seed=3,
    )
    assert default_config.observation is None
    env = Environment(
        width=12,
        height=12,
        resource_distribution={"amount": 1},
        config=default_config,
        db_path=":memory:",
        seed=3,
    )
    try:
        expected = list(DEFAULT_OBSERVATION_CHANNELS)
        assert default_config.observation is None
        assert env.config.observation is not None
        assert env.config.observation.channels == expected
        saved = env.config.to_dict()
        assert saved["observation"]["channels"] == expected
        restored = SimulationConfig.from_dict(saved)
        saved_again = restored.to_dict()
        assert saved_again["observation"]["dtype"] == "float32"
        SimulationConfig.from_dict(saved_again)
        if env.db is not None:
            env.db.save_configuration(saved)
    finally:
        env.cleanup()

    custom = _sim_config(channels=CUSTOM_SUBSET)
    env = _make_env(custom)
    try:
        assert custom.observation.channels == CUSTOM_SUBSET
        assert env.config.observation.channels == CUSTOM_SUBSET
        assert env.config.to_dict()["observation"]["channels"] == CUSTOM_SUBSET
    finally:
        env.cleanup()


@pytest.mark.unit
def test_shared_config_does_not_rewrite_another_environments_channels():
    shared = _sim_config(channels=ACTIVE_CHANNELS)
    env_first = _make_env(shared)
    shared.observation.channels = list(CUSTOM_SUBSET)
    env_second = _make_env(shared)
    try:
        assert env_first.config.observation.channels == ACTIVE_CHANNELS
        assert env_second.config.observation.channels == CUSTOM_SUBSET
        assert env_first.observation_space().shape[0] == len(ACTIVE_CHANNELS)
        assert env_second.observation_space().shape[0] == len(CUSTOM_SUBSET)
    finally:
        env_first.cleanup()
        env_second.cleanup()


@pytest.mark.unit
def test_add_agent_rejects_incompatible_observation_layout():
    env_small = _make_env(_sim_config(channels=ACTIVE_CHANNELS, seed=21))
    env_full = _make_env(_sim_config(channels=FULL_ENV_CHANNELS, seed=22))
    try:
        agent = _add_learning_agent(env_small, "migrant")
        with pytest.raises(ValueError, match="do not match this run's channels"):
            env_full.add_agent(agent)
    finally:
        env_small.cleanup()
        env_full.cleanup()


@pytest.mark.unit
def test_checkpoint_restore_rejects_mismatched_channel_order():
    config = _sim_config(channels=CUSTOM_SUBSET)
    payload = {
        "simulation_id": "channel-resume",
        "observation_channels": list(reversed(CUSTOM_SUBSET)),
        "resources": [],
        "agents": [],
    }
    with pytest.raises(ValueError, match="do not match restore config channels"):
        restore_environment_from_checkpoint(
            payload,
            config=config,
            path=None,
            policy=None,
            policy_rng=None,
        )


@pytest.mark.unit
def test_legacy_thirteen_channel_checkpoint_restores_zero_goal_and_landmark_planes():
    payload = {
        "simulation_id": "legacy-thirteen-channel-resume",
        "observation_channels": registered_channel_names(),
        "resources": [],
        "agents": [],
    }
    config = _sim_config(channels=None)
    with capture_logs() as logs:
        env = restore_environment_from_checkpoint(
            payload,
            config=config,
            path=None,
            policy=None,
            policy_rng=None,
        )
    try:
        expected = registered_channel_names()
        assert env.resolved_observation_channels == expected
        assert env.num_observation_channels == len(expected) == NUM_CHANNELS
        assert env.observation_space().shape[0] == NUM_CHANNELS
        assert env.config.observation.allow_missing_world_sources is False
        assert "allow_missing_world_sources" not in env.config.to_dict().get("observation", {})
        assert config.observation.channels is None

        agent = _add_learning_agent(env)
        env.spatial_index.update()
        observed = np.ascontiguousarray(env.observe(agent.agent_id))
        live = (
            agent.get_component("perception").get_observation_tensor().detach().cpu().numpy()
        )
        for name in ("GOAL", "LANDMARKS"):
            index = env.channel_registry.get_index(name)
            np.testing.assert_array_equal(observed[index], np.zeros_like(observed[index]))
            np.testing.assert_array_equal(live[index], np.zeros_like(live[index]))

        warning_events = [
            entry
            for entry in logs.entries
            if entry.get("event") == "observation_channels_missing_world_sources"
        ]
        assert warning_events
        assert set(warning_events[0].get("channels") or []) == {"GOAL", "LANDMARKS"}
    finally:
        env.cleanup()


class _ExtraRestoreChannel(ChannelHandler):
    def __init__(self):
        super().__init__("EXTRA_RESTORE_CHANNEL", ChannelBehavior.INSTANT)

    def process(self, observation, channel_idx, config, agent_world_pos, **kwargs):
        return None


@pytest.mark.unit
def test_legacy_thirteen_channel_restore_with_extra_registered_channel():
    registry = get_channel_registry()
    snapshot = registry.snapshot_state()
    register_channel(_ExtraRestoreChannel())
    try:
        assert "EXTRA_RESTORE_CHANNEL" in registered_channel_names()
        payload = {
            "simulation_id": "legacy-thirteen-channel-extra-registry",
            "observation_channels": list(BUILTIN_CHANNEL_NAMES),
            "resources": [],
            "agents": [],
        }
        config = _sim_config(channels=None)
        with capture_logs() as logs:
            env = restore_environment_from_checkpoint(
                payload,
                config=config,
                path=None,
                policy=None,
                policy_rng=None,
            )
        try:
            expected = list(BUILTIN_CHANNEL_NAMES)
            assert env.resolved_observation_channels == expected
            assert env.num_observation_channels == len(expected) == NUM_CHANNELS
            agent = _add_learning_agent(env)
            env.spatial_index.update()
            observed = np.ascontiguousarray(env.observe(agent.agent_id))
            for name in ("GOAL", "LANDMARKS"):
                index = env.channel_registry.get_index(name)
                np.testing.assert_array_equal(observed[index], np.zeros_like(observed[index]))
            warning_events = [
                entry
                for entry in logs.entries
                if entry.get("event") == "observation_channels_missing_world_sources"
            ]
            assert warning_events
        finally:
            env.cleanup()
    finally:
        registry.restore(snapshot)


@pytest.mark.unit
def test_modern_goal_checkpoint_without_world_source_still_raises():
    channels = list(DEFAULT_OBSERVATION_CHANNELS) + ["GOAL"]
    payload = {
        "simulation_id": "modern-goal-resume",
        "observation_channels": channels,
        "resources": [],
        "agents": [],
    }
    config = _sim_config(channels=channels)
    with pytest.raises(ValueError, match="GOAL.*world source"):
        restore_environment_from_checkpoint(
            payload,
            config=config,
            path=None,
            policy=None,
            policy_rng=None,
        )


@pytest.mark.unit
def test_legacy_checkpoint_without_observation_channels_restores_default_set():
    config = _sim_config(channels=None)
    payload = {
        "simulation_id": "legacy-channel-resume",
        "resources": [],
        "agents": [],
    }
    env = restore_environment_from_checkpoint(
        payload,
        config=config,
        path=None,
        policy=None,
        policy_rng=None,
    )
    try:
        expected = list(DEFAULT_OBSERVATION_CHANNELS)
        assert env.resolved_observation_channels == expected
        assert env.num_observation_channels == len(expected)
        assert env.observation_space().shape[0] == len(expected)
        assert config.observation.channels is None
    finally:
        env.cleanup()


@pytest.mark.unit
def test_checkpoint_restore_applies_saved_channels_without_mutating_caller_config():
    saved_config = _sim_config(channels=CUSTOM_SUBSET)
    saved_env = _make_env(saved_config)
    try:
        payload = build_checkpoint_payload(
            environment=saved_env,
            logical_step=0,
            num_steps_configured=8,
            total_sim_steps=8,
            effective_warmup=0,
            simulation_id="custom-channel-resume",
            policy_rng=None,
        )
    finally:
        saved_env.cleanup()

    assert payload["observation_channels"] == CUSTOM_SUBSET

    restore_config = _sim_config(channels=None)
    assert restore_config.observation.channels is None
    env = restore_environment_from_checkpoint(
        payload,
        config=restore_config,
        path=None,
        policy=None,
        policy_rng=None,
    )
    try:
        assert env.resolved_observation_channels == CUSTOM_SUBSET
        assert env.num_observation_channels == len(CUSTOM_SUBSET)
        assert env.observation_space().shape[0] == len(CUSTOM_SUBSET)
        assert env.config.observation.channels == CUSTOM_SUBSET
        assert restore_config.observation.channels is None
    finally:
        env.cleanup()
