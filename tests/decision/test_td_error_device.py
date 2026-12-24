"""PER TD-error estimates must run on the same device as the DQN weights."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from farm.core.decision.algorithms.tianshou import DQNWrapper

pytest.importorskip("tianshou")


def _filled_wrapper() -> DQNWrapper:
    wrapper = DQNWrapper(
        num_actions=4,
        state_dim=8,
        observation_shape=(8,),
        algorithm_config={"device": "cpu"},
        replay_strategy="prioritized",
        batch_size=4,
        buffer_size=32,
    )
    rng = np.random.default_rng(11)
    for i in range(8):
        state = rng.standard_normal(8).astype(np.float32)
        next_state = rng.standard_normal(8).astype(np.float32)
        wrapper.store_experience(state, i % 4, float(i + 1), next_state, False)
    return wrapper


def _sample_batch(wrapper: DQNWrapper) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sampled = wrapper.replay_buffer.sample(4)
    return (
        np.asarray(sampled["reward"], dtype=np.float32),
        np.asarray(sampled["done"], dtype=np.float32),
        np.asarray(sampled["state"]),
        np.asarray(sampled["next_state"]),
        np.asarray(sampled["action"]),
    )


def test_cpu_td_errors_are_bellman_residuals_not_reward_fallback():
    wrapper = _filled_wrapper()
    rewards, dones, states, next_states, actions = _sample_batch(wrapper)

    td_errors = wrapper._estimate_td_errors({}, rewards, dones, states, next_states, actions)
    reward_fallback = np.abs(rewards - float(np.mean(rewards))) + 1e-6

    assert td_errors.shape == rewards.shape
    assert not np.allclose(td_errors, reward_fallback)


def test_td_error_inputs_follow_policy_weight_device():
    """A non-CPU policy must receive TD-error batches on that same device.

    The host has no GPU, so the policy is moved to ``meta``. Before the fix,
    ``_estimate_td_errors`` built CPU tensors, the forward pass raised, and
    priorities silently fell back to reward magnitudes.
    """
    wrapper = _filled_wrapper()
    rewards, dones, states, next_states, actions = _sample_batch(wrapper)
    cpu_td_errors = wrapper._estimate_td_errors({}, rewards, dones, states, next_states, actions)

    wrapper.policy.model.to("meta")
    target_model = getattr(wrapper.policy, "model_old", None)
    if target_model is not None:
        target_model.to("meta")

    seen_devices: list[str] = []
    real_forward = wrapper.policy.model.forward

    def tracking_forward(observation, *args, **kwargs):
        seen_devices.append(observation.device.type)
        return real_forward(observation, *args, **kwargs)

    wrapper.policy.model.forward = tracking_forward
    if target_model is not None:
        real_target_forward = target_model.forward

        def tracking_target_forward(observation, *args, **kwargs):
            seen_devices.append(observation.device.type)
            return real_target_forward(observation, *args, **kwargs)

        target_model.forward = tracking_target_forward

    wrapper._estimate_td_errors({}, rewards, dones, states, next_states, actions)

    assert seen_devices, "DQN forward was never called for TD-error estimation"
    assert set(seen_devices) == {"meta"}
    assert cpu_td_errors.shape == rewards.shape
