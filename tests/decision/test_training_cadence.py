"""Training cadence: warmup at batch_size, then every train_freq stores (#1235)."""

from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from farm.config import SimulationConfig
from farm.core.agent.core import AgentCore
from farm.core.decision.algorithms.tianshou import DQNWrapper, TianshouWrapper
from farm.core.simulation import _run_deferred_learning_updates, run_simulation

try:
    import torch  # noqa: F401

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import tianshou  # noqa: F401

    TIANSHOU_AVAILABLE = True
except ImportError:
    TIANSHOU_AVAILABLE = False


def _make_wrapper(*, batch_size: int, train_freq: int) -> DQNWrapper:
    return DQNWrapper(
        num_actions=4,
        state_dim=8,
        observation_shape=(8,),
        batch_size=batch_size,
        train_freq=train_freq,
    )


def _store(wrapper: DQNWrapper, value: float = 0.0) -> None:
    state = np.full(wrapper.observation_shape, value, dtype=np.float32)
    wrapper.store_experience(state, 0, 0.0, state, False)


def _fill_and_maybe_train(wrapper: DQNWrapper, stores: int) -> list[int]:
    """Store ``stores`` transitions and train whenever ``should_train`` is true."""
    trained_at: list[int] = []
    for index in range(stores):
        _store(wrapper, float(index))
        if wrapper.should_train():
            wrapper.train(batch=None)
            trained_at.append(wrapper.step_count)
    return trained_at


pytestmark = [
    pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not available"),
    pytest.mark.skipif(not TIANSHOU_AVAILABLE, reason="Tianshou not available"),
]


@pytest.mark.unit
@pytest.mark.ml
def test_should_train_when_batch_size_is_multiple_of_train_freq():
    wrapper = _make_wrapper(batch_size=8, train_freq=4)

    trained_at = _fill_and_maybe_train(wrapper, 16)

    assert trained_at == [8, 12, 16]
    assert wrapper.should_train() is False


@pytest.mark.unit
@pytest.mark.ml
def test_should_train_when_batch_size_is_not_multiple_of_train_freq():
    wrapper = _make_wrapper(batch_size=10, train_freq=4)

    for index in range(9):
        _store(wrapper, float(index))
        assert wrapper.should_train() is False

    trained_at: list[int] = []
    for index in range(9, 18):
        _store(wrapper, float(index))
        if wrapper.should_train():
            wrapper.train(batch=None)
            trained_at.append(wrapper.step_count)

    assert trained_at == [10, 14, 18]


@pytest.mark.unit
@pytest.mark.ml
def test_should_train_every_store_when_train_freq_is_one():
    wrapper = _make_wrapper(batch_size=5, train_freq=1)

    trained_at = _fill_and_maybe_train(wrapper, 8)

    assert trained_at == [5, 6, 7, 8]


@pytest.mark.unit
@pytest.mark.ml
def test_train_on_batch_advances_post_warmup_cadence():
    """Callers that train via train_on_batch after should_train still follow train_freq."""
    wrapper = _make_wrapper(batch_size=10, train_freq=4)
    for index in range(10):
        _store(wrapper, float(index))

    assert wrapper.should_train() is True
    wrapper.train_on_batch({})
    assert wrapper.should_train() is False

    for index in range(10, 13):
        _store(wrapper, float(index))
        assert wrapper.should_train() is False

    _store(wrapper, 13.0)
    assert wrapper.step_count == 14
    assert wrapper.should_train() is True


@pytest.mark.unit
@pytest.mark.ml
def test_should_train_does_not_repeat_without_a_new_store():
    wrapper = _make_wrapper(batch_size=6, train_freq=4)
    for index in range(6):
        _store(wrapper, float(index))

    assert wrapper.should_train() is True
    wrapper.train(batch=None)
    assert wrapper.should_train() is False

    train_calls = {"count": 0}
    original_train = wrapper.train_on_batch

    def counting_train(*args, **kwargs):
        train_calls["count"] += 1
        return original_train(*args, **kwargs)

    wrapper.train_on_batch = counting_train
    wrapper.train(batch=None)
    wrapper.train(batch=None)

    assert train_calls["count"] == 0
    assert wrapper.should_train() is False


@pytest.mark.unit
@pytest.mark.ml
def test_deferred_loop_does_not_train_dead_agents():
    live = SimpleNamespace(
        agent_id="alive",
        alive=True,
        train_learning_if_ready=lambda: True,
        calls=0,
    )
    dead = SimpleNamespace(
        agent_id="dead",
        alive=False,
        train_learning_if_ready=lambda: True,
        calls=0,
    )

    def _count(agent):
        def _train():
            agent.calls += 1
            return True

        return _train

    live.train_learning_if_ready = _count(live)
    dead.train_learning_if_ready = _count(dead)
    environment = SimpleNamespace(alive_agent_objects=[live])

    updates = _run_deferred_learning_updates(environment, max_updates=0, rr_cursor=0)

    assert updates == 1
    assert live.calls == 1
    assert dead.calls == 0


def _algorithm_of(agent):
    behavior = getattr(agent, "behavior", None)
    module = getattr(behavior, "decision_module", None) if behavior is not None else None
    return getattr(module, "algorithm", None) if module is not None else None


@pytest.mark.ml
def test_forty_step_development_run_trains_ready_survivors(tmp_path):
    """#1235: surviving agents whose buffer reached batch_size record learn() calls."""
    config = SimulationConfig.from_centralized_config(environment="development")
    config.database.use_in_memory_db = True
    config.database.persist_db_on_completion = False
    config.seed = 11

    learn_counts: dict[int, int] = defaultdict(int)
    dead_deferred_calls: list[str] = []
    original_train_on_batch = TianshouWrapper.train_on_batch
    original_deferred_train = AgentCore.train_learning_if_ready

    def counting_train_on_batch(self, *args, **kwargs):
        result = original_train_on_batch(self, *args, **kwargs)
        if isinstance(result, dict) and "replay_beta" in result:
            learn_counts[id(self)] += 1
        return result

    def tracking_deferred_train(self):
        if not getattr(self, "alive", True):
            dead_deferred_calls.append(getattr(self, "agent_id", "unknown"))
        return original_deferred_train(self)

    with (
        patch.object(TianshouWrapper, "train_on_batch", counting_train_on_batch),
        patch.object(AgentCore, "train_learning_if_ready", tracking_deferred_train),
    ):
        environment = run_simulation(
            num_steps=40,
            config=config,
            path=str(tmp_path),
            seed=11,
            save_config=False,
            disable_console_logging=True,
        )

    try:
        survivors = list(environment.alive_agent_objects)
        ready_survivors = []
        for agent in survivors:
            algorithm = _algorithm_of(agent)
            if algorithm is None:
                continue
            buffer = getattr(algorithm, "replay_buffer", None)
            if buffer is None:
                continue
            if len(buffer) >= int(algorithm.batch_size):
                ready_survivors.append(agent)
                assert learn_counts[id(algorithm)] > 0, (
                    f"surviving agent {agent.agent_id} reached batch_size "
                    f"({len(buffer)} >= {algorithm.batch_size}) without a learn() call"
                )

        assert ready_survivors, "expected at least one surviving agent to fill a replay batch"
        assert dead_deferred_calls == []
    finally:
        environment.cleanup()
