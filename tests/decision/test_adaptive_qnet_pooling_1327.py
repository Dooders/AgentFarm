"""Issue #1327: optional 4x4 spatial average pooling on AdaptiveQNet."""

from __future__ import annotations

import gymnasium
import numpy as np
import pytest
import torch
from torch import nn

from farm.config import SimulationConfig
from farm.core.agent.config.component_configs import AgentComponentConfig
from farm.core.decision.algorithms.tianshou import TianshouWrapper
from farm.core.decision.config import DecisionConfig
from farm.core.decision.decision import DecisionModule
from farm.core.simulation import run_simulation


class _FakeAgent:
    def __init__(self, agent_id: str = "pool-agent") -> None:
        self.agent_id = agent_id

# hidden=24: h1=96, h2=48. hidden=128: h1=512, h2=256.
_DEFAULT_PARAMS = {24: 1_100_664, 128: 5_728_872}
_POOLED_PARAMS = {24: 160_632, 128: 715_368}
_DEFAULT_FLATTEN = 10_816
_POOLED_FLATTEN = 1_024
_ADAM_COPIES = 4  # online net, target net, Adam first moment, Adam second moment


def _param_count(model: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters()))


def _adam_footprint_mb(param_count: int) -> float:
    """Decimal MB covering online net, target net, and Adam state (float32)."""
    return param_count * _ADAM_COPIES * 4 / 1_000_000


def _first_linear(model: nn.Module) -> nn.Linear:
    for child in model.q_layers:
        if isinstance(child, nn.Linear):
            return child
    raise AssertionError("Q-head has no Linear layer")


def _make_dqn(
    observation_shape: tuple[int, int, int] = (6, 13, 13),
    *,
    hidden_size: int = 24,
    spatial_avg_pool: bool | None = None,
) -> TianshouWrapper:
    algorithm_config: dict = {"dqn_hidden_size": hidden_size, "device": "cpu"}
    if spatial_avg_pool is not None:
        algorithm_config["dqn_spatial_avg_pool"] = spatial_avg_pool
    channels, height, width = observation_shape
    return TianshouWrapper(
        num_actions=8,
        algorithm_name="DQN",
        state_dim=channels * height * width,
        observation_shape=observation_shape,
        algorithm_config=algorithm_config,
    )


def _state_dict_equal(left: nn.Module, right: nn.Module) -> None:
    left_state = left.state_dict()
    right_state = right.state_dict()
    assert list(left_state) == list(right_state)
    for key in left_state:
        assert torch.equal(left_state[key], right_state[key]), key


@pytest.mark.unit
@pytest.mark.parametrize("hidden_size", (24, 128))
def test_default_adaptive_qnet_matches_unpooled_param_counts(hidden_size):
    wrapper = _make_dqn(hidden_size=hidden_size)
    model = wrapper.policy.model
    linear = _first_linear(model)

    assert model.spatial_avg_pool is False
    assert not hasattr(model, "spatial_pool")
    assert model.flattened_size == _DEFAULT_FLATTEN
    assert linear.in_features == _DEFAULT_FLATTEN
    assert linear.out_features == max(8, hidden_size * 4)
    assert _param_count(model) == _DEFAULT_PARAMS[hidden_size]


@pytest.mark.unit
@pytest.mark.parametrize("hidden_size,expected_mb", ((24, 17.6), (128, 91.7)))
def test_default_adam_footprint_matches_issue_table(hidden_size, expected_mb):
    wrapper = _make_dqn(hidden_size=hidden_size)
    measured = _adam_footprint_mb(_param_count(wrapper.policy.model))
    assert measured == pytest.approx(expected_mb, abs=0.05)


@pytest.mark.unit
def test_pooling_off_matches_implicit_default_weights_and_forward():
    observation_shape = (6, 13, 13)
    obs = torch.linspace(-1.0, 1.0, steps=int(np.prod(observation_shape))).reshape(observation_shape)

    torch.manual_seed(123)
    implicit = _make_dqn(observation_shape)
    torch.manual_seed(123)
    explicit_off = _make_dqn(observation_shape, spatial_avg_pool=False)

    _state_dict_equal(implicit.policy.model, explicit_off.policy.model)
    implicit_q, _ = implicit.policy.model(obs)
    explicit_q, _ = explicit_off.policy.model(obs)
    assert torch.equal(implicit_q, explicit_q)


@pytest.mark.unit
@pytest.mark.parametrize("hidden_size", (24, 128))
def test_pooled_adaptive_qnet_shapes_params_and_forward(hidden_size):
    observation_shape = (6, 13, 13)
    wrapper = _make_dqn(observation_shape, hidden_size=hidden_size, spatial_avg_pool=True)
    model = wrapper.policy.model
    linear = _first_linear(model)

    assert model.spatial_avg_pool is True
    assert isinstance(model.spatial_pool, nn.AdaptiveAvgPool2d)
    assert tuple(model.spatial_pool.output_size) == (4, 4)
    assert model.flattened_size == _POOLED_FLATTEN
    assert linear.in_features == _POOLED_FLATTEN
    assert linear.out_features == max(8, hidden_size * 4)
    assert _param_count(model) == _POOLED_PARAMS[hidden_size]

    unbatched = torch.zeros(observation_shape, dtype=torch.float32)
    q_values, _ = model(unbatched)
    assert tuple(q_values.shape) == (1, 8)

    batched = torch.zeros((3, *observation_shape), dtype=torch.float32)
    batched_q, _ = model(batched)
    assert tuple(batched_q.shape) == (3, 8)


@pytest.mark.unit
@pytest.mark.parametrize("hidden_size,expected_mb", ((24, 2.6), (128, 11.4)))
def test_pooled_adam_footprint_matches_issue_table(hidden_size, expected_mb):
    wrapper = _make_dqn(hidden_size=hidden_size, spatial_avg_pool=True)
    measured = _adam_footprint_mb(_param_count(wrapper.policy.model))
    assert measured == pytest.approx(expected_mb, abs=0.05)


@pytest.mark.unit
def test_pooled_and_unpooled_checkpoints_are_incompatible():
    unpooled = _make_dqn(spatial_avg_pool=False).policy.model
    pooled = _make_dqn(spatial_avg_pool=True).policy.model
    with pytest.raises(RuntimeError):
        pooled.load_state_dict(unpooled.state_dict())
    with pytest.raises(RuntimeError):
        unpooled.load_state_dict(pooled.state_dict())


@pytest.mark.unit
def test_non_spatial_net_ignores_pooling_flag():
    wrapper = TianshouWrapper(
        num_actions=4,
        algorithm_name="DQN",
        state_dim=8,
        observation_shape=(8,),
        algorithm_config={"dqn_hidden_size": 24, "dqn_spatial_avg_pool": True, "device": "cpu"},
    )
    model = wrapper.policy.model
    assert model.is_spatial is False
    assert model.spatial_avg_pool is False
    q_values, _ = model(torch.zeros(8))
    assert tuple(q_values.shape) == (1, 4)


@pytest.mark.unit
def test_yaml_and_decision_config_thread_pooling_flag():
    default_cfg = SimulationConfig.from_centralized_config(environment="development")
    assert default_cfg.learning.dqn_spatial_avg_pool is False
    projected = AgentComponentConfig.from_simulation_config(default_cfg).decision
    assert projected.dqn_spatial_avg_pool is False

    default_cfg.learning.dqn_spatial_avg_pool = True
    projected_on = AgentComponentConfig.from_simulation_config(default_cfg).decision
    assert projected_on.dqn_spatial_avg_pool is True

    module = DecisionModule(
        agent=_FakeAgent(),
        action_space=gymnasium.spaces.Discrete(8),
        observation_space=gymnasium.spaces.Box(low=-1.0, high=1.0, shape=(6, 13, 13)),
        config=DecisionConfig(algorithm_type="dqn", dqn_spatial_avg_pool=True),
    )
    model = module.algorithm.policy.model
    assert model.spatial_avg_pool is True
    assert _first_linear(model).in_features == _POOLED_FLATTEN
    assert _param_count(model) == _POOLED_PARAMS[24]


@pytest.mark.unit
def test_default_development_run_keeps_unpooled_qnet():
    seen: list[tuple[bool, int, int]] = []

    def on_step_end(env, step):
        del step
        if seen:
            return
        for agent in list(getattr(env, "agent_objects", []) or []):
            module = getattr(getattr(agent, "behavior", None), "decision_module", None)
            if module is None:
                continue
            model = module.algorithm.policy.model
            seen.append((bool(model.spatial_avg_pool), int(model.flattened_size), _param_count(model)))
            break

    config = SimulationConfig.from_centralized_config(environment="development")
    env = run_simulation(
        num_steps=2,
        config=config,
        path=None,
        save_config=False,
        seed=42,
        disable_console_logging=True,
        on_step_end=on_step_end,
    )
    try:
        assert seen == [(False, _DEFAULT_FLATTEN, _DEFAULT_PARAMS[24])]
    finally:
        env.cleanup()
