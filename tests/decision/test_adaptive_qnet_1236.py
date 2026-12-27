"""Acceptance tests for issue #1236: default AdaptiveQNet input and shapes."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from farm.config import SimulationConfig
from farm.core.channels import DEFAULT_NUM_OBSERVATION_CHANNELS, DEFAULT_OBSERVATION_CHANNELS
from farm.core.decision.algorithms.tianshou import TianshouWrapper
from farm.core.simulation import run_simulation

# Measured on current 6-channel AdaptiveQNet with dqn_hidden_size=24.
# Conv flatten stays 64 x H x W; the first FC projection is h1=96.
_SPATIAL_CASES = (
    (3, 7, 3136, 363384),
    (6, 13, 10816, 1100664),
    (10, 21, 28224, 2771832),
)


def _first_conv2d(module: nn.Module) -> nn.Conv2d:
    for child in module.modules():
        if isinstance(child, nn.Conv2d):
            return child
    raise AssertionError("policy network has no Conv2d layer")


def _policy_model(agent) -> nn.Module:
    algorithm = agent.behavior.decision_module.algorithm
    policy = getattr(algorithm, "policy", None)
    model = getattr(policy, "model", None)
    if isinstance(model, nn.Module):
        return model
    if isinstance(policy, nn.Module):
        return policy
    raise AssertionError("learning agent has no policy model")


def _make_dqn(observation_shape: tuple[int, int, int]) -> TianshouWrapper:
    channels, height, width = observation_shape
    return TianshouWrapper(
        num_actions=8,
        algorithm_name="DQN",
        state_dim=channels * height * width,
        observation_shape=observation_shape,
    )


def _learning_agents(env) -> list:
    agents = []
    for agent in list(getattr(env, "agent_objects", []) or []):
        if getattr(getattr(agent, "behavior", None), "decision_module", None) is not None:
            agents.append(agent)
    return agents


def _live_observation_array(agent) -> np.ndarray | None:
    """Return the observation already built this step, without re-perceiving.

    ``get_observation_tensor()`` runs ``perceive_world()``, which shifts and
    decays persistent ``KNOWN_EMPTY`` memory. Reading the cached tensor keeps
    the acceptance check on the default development trajectory.
    """
    cached = getattr(agent, "_obs_cache", None)
    if getattr(agent, "_obs_cache_valid", False) and cached is not None:
        return np.asarray(cached.detach().cpu().numpy() if hasattr(cached, "detach") else cached)
    perception = getattr(agent, "get_component", lambda _name: None)("perception")
    observation = getattr(perception, "agent_observation", None) if perception is not None else None
    if observation is None:
        return None
    tensor = observation.tensor()
    return np.asarray(tensor.detach().cpu().numpy() if hasattr(tensor, "detach") else tensor)


@pytest.mark.unit
def test_default_development_adaptive_qnet_uses_six_live_channels():
    """Default development AdaptiveQNet reads 6 channels, each live on some step."""
    nonzero = {name: False for name in DEFAULT_OBSERVATION_CHANNELS}
    conv_in_channels: list[int] = []

    def on_step_end(env, step):
        del step
        learners = _learning_agents(env)
        assert learners, "development run produced no learning agents"
        if not conv_in_channels:
            model = _policy_model(learners[0])
            conv_in_channels.append(_first_conv2d(model).in_channels)
        for agent in list(getattr(env, "alive_agent_objects", []) or []):
            tensor = _live_observation_array(agent)
            if tensor is None:
                continue
            assert tensor.shape[0] == len(DEFAULT_OBSERVATION_CHANNELS)
            for index, name in enumerate(DEFAULT_OBSERVATION_CHANNELS):
                if float(np.max(np.abs(tensor[index]))) > 0.0:
                    nonzero[name] = True

    config = SimulationConfig.from_centralized_config(environment="development")
    env = run_simulation(
        num_steps=12,
        config=config,
        path=None,
        save_config=False,
        seed=42,
        disable_console_logging=True,
        on_step_end=on_step_end,
    )
    try:
        assert env.num_observation_channels == DEFAULT_NUM_OBSERVATION_CHANNELS == 6
        assert list(env.resolved_observation_channels) == list(DEFAULT_OBSERVATION_CHANNELS)
        assert conv_in_channels == [6]
        missing = [name for name, seen in nonzero.items() if not seen]
        assert missing == [], f"default channels stayed zero for the whole run: {missing}"
    finally:
        env.cleanup()


@pytest.mark.unit
@pytest.mark.parametrize("radius,side,flattened_size,param_count", _SPATIAL_CASES)
def test_adaptive_qnet_forward_shapes_and_measured_width(radius, side, flattened_size, param_count):
    del radius
    observation_shape = (6, side, side)
    wrapper = _make_dqn(observation_shape)
    model = wrapper.policy.model

    assert model.is_spatial is True
    assert _first_conv2d(model).in_channels == 6
    assert model.flattened_size == flattened_size
    assert model.q_layers[1].in_features == flattened_size
    assert model.q_layers[1].out_features == 96
    assert sum(parameter.numel() for parameter in model.parameters()) == param_count

    unbatched = torch.zeros(observation_shape, dtype=torch.float32)
    q_values, _ = model(unbatched)
    assert tuple(q_values.shape) == (1, 8)

    batched = torch.zeros((4, *observation_shape), dtype=torch.float32)
    batched_q, _ = model(batched)
    assert tuple(batched_q.shape) == (4, 8)
