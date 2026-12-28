"""Issue #1081: the live DQN optimizer uses PyTorch's fused Adam kernel."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from farm.core.decision.algorithms.tianshou import TianshouWrapper

pytestmark = pytest.mark.unit

_OBSERVATION_SHAPE = (6, 13, 13)
_NUM_ACTIONS = 8


def _make_dqn(seed: int = 0) -> TianshouWrapper:
    torch.manual_seed(seed)
    return TianshouWrapper(
        num_actions=_NUM_ACTIONS,
        algorithm_name="DQN",
        state_dim=int(np.prod(_OBSERVATION_SHAPE)),
        observation_shape=_OBSERVATION_SHAPE,
        algorithm_config={"dqn_hidden_size": 24, "device": "cpu"},
    )


def _fill_replay(wrapper: TianshouWrapper, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    states = rng.random((wrapper.batch_size + 9, *_OBSERVATION_SHAPE), dtype=np.float32)
    for index in range(len(states) - 1):
        wrapper.store_experience(
            states[index], index % _NUM_ACTIONS, float(rng.normal()), states[index + 1], index % 7 == 0
        )


def _train(wrapper: TianshouWrapper, updates: int, seed: int = 0) -> None:
    np.random.seed(seed)
    for _ in range(updates):
        metrics = wrapper.train_on_batch({})
        assert "replay_beta" in metrics, "train_on_batch swallowed an error"


def _use_default_adam(wrapper: TianshouWrapper) -> None:
    wrapper.policy.optim = torch.optim.Adam(
        wrapper.policy.model.parameters(), lr=wrapper.policy.optim.param_groups[0]["lr"]
    )


def _snapshot_from_before_1081(wrapper: TianshouWrapper, *, missing: bool) -> dict:
    """Return a full snapshot whose optimizer settings predate fused Adam."""
    snapshot = copy.deepcopy(wrapper.get_model_state(include_optimizer_state=True, include_replay_buffer=True))
    # Checkpoints add this so the target network syncs on the same update after a resume.
    snapshot["target_update_iter"] = wrapper.policy._iter
    for group in snapshot["optimizer_state"]["optim"]["param_groups"]:
        if missing:
            group.pop("fused")
        else:
            group["fused"] = None
    return snapshot


def test_dqn_optimizer_is_fused():
    groups = _make_dqn().policy.optim.param_groups

    assert [group["fused"] for group in groups] == [True]


def test_fused_and_default_adam_agree_within_rounding():
    fused, default = _make_dqn(), _make_dqn()
    _use_default_adam(default)
    start = {key: value.clone() for key, value in fused.policy.model.state_dict().items()}
    for wrapper in (fused, default):
        _fill_replay(wrapper)
        _train(wrapper, updates=3)

    fused_weights = fused.policy.model.state_dict()
    default_weights = default.policy.model.state_dict()
    learning_rate = fused.policy.optim.param_groups[0]["lr"]
    for key, weights in fused_weights.items():
        assert not torch.equal(weights, start[key]), f"{key} did not train"
        # One update moves a weight by about the learning rate, so this allows a
        # hundredth of an update.
        torch.testing.assert_close(weights, default_weights[key], rtol=0.0, atol=learning_rate / 100, msg=key)


@pytest.mark.parametrize("missing", (False, True), ids=("saved-as-none", "not-saved"))
def test_restoring_an_older_snapshot_keeps_the_fused_kernel(missing: bool):
    source = _make_dqn()
    _fill_replay(source)
    _train(source, updates=2)
    snapshot = _snapshot_from_before_1081(source, missing=missing)
    saved_groups = copy.deepcopy(snapshot["optimizer_state"]["optim"]["param_groups"])

    restored = _make_dqn(seed=1)
    restored.load_model_state(snapshot)

    assert restored.policy.optim.param_groups[0]["fused"] is True
    assert snapshot["optimizer_state"]["optim"]["param_groups"] == saved_groups, "the caller's snapshot changed"
    source_state = source.policy.optim.state_dict()["state"]
    restored_state = restored.policy.optim.state_dict()["state"]
    assert set(restored_state) == set(source_state) and source_state
    for index, slots in source_state.items():
        for name, value in slots.items():
            assert torch.equal(restored_state[index][name], value), (index, name)


def test_a_restored_agent_trains_like_the_original():
    source = _make_dqn()
    _fill_replay(source)
    _train(source, updates=2)
    restored = _make_dqn(seed=1)
    restored.load_model_state(_snapshot_from_before_1081(source, missing=False))

    _train(source, updates=2, seed=5)
    _train(restored, updates=2, seed=5)

    restored_weights = restored.policy.state_dict()
    for key, weights in source.policy.state_dict().items():
        assert torch.equal(restored_weights[key], weights), key


def test_restoring_keeps_the_saved_learning_rate():
    source = _make_dqn()
    _fill_replay(source)
    _train(source, updates=1)
    source.policy.optim.param_groups[0]["lr"] = 2.5e-4

    restored = _make_dqn(seed=1)
    restored.load_model_state(_snapshot_from_before_1081(source, missing=False))

    assert restored.policy.optim.param_groups[0]["lr"] == 2.5e-4
