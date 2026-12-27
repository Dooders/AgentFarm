"""Training cadence: warmup at batch_size, then every train_freq stores (#1235)."""

from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from gymnasium import spaces

from farm.config import SimulationConfig
from farm.config.config import EnvironmentConfig, PopulationConfig
from farm.core.action import get_action_count
from farm.core.agent.core import AgentCore
from farm.core.decision.algorithms.tianshou import DQNWrapper, TianshouWrapper
from farm.core.decision.config import DecisionConfig
from farm.core.decision.decision import DecisionModule
from farm.core.environment import Environment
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
    assert wrapper._last_train_step_count == 16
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


def _counting_train(agent: SimpleNamespace):
    def _train() -> bool:
        agent.calls += 1
        return True

    return _train


@pytest.mark.unit
@pytest.mark.ml
def test_deferred_loop_does_not_train_dead_agents():
    """Dead agents must be reachable in the environment and still skipped."""
    live = SimpleNamespace(agent_id="alive", alive=True, calls=0)
    dead = SimpleNamespace(agent_id="dead", alive=True, calls=0)
    live.train_learning_if_ready = _counting_train(live)
    dead.train_learning_if_ready = _counting_train(dead)

    config = SimulationConfig(
        environment=EnvironmentConfig(width=8, height=8),
        population=PopulationConfig(system_agents=0, independent_agents=0, control_agents=0),
        max_steps=4,
        seed=7,
    )
    environment = Environment(
        width=config.environment.width,
        height=config.environment.height,
        resource_distribution={"amount": 0},
        config=config,
        db_path=":memory:",
    )
    try:
        environment._agent_objects = {live.agent_id: live, dead.agent_id: dead}
        environment._alive_agents = {live.agent_id, dead.agent_id}

        assert {agent.agent_id for agent in environment.alive_agent_objects} == {"alive", "dead"}

        dead.alive = False
        environment._alive_agents.discard(dead.agent_id)

        alive_ids = [agent.agent_id for agent in environment.alive_agent_objects]
        assert alive_ids == ["alive"]
        assert dead.agent_id in environment._agent_objects

        updates = _run_deferred_learning_updates(environment, max_updates=0, rr_cursor=0)

        assert updates == 1
        assert live.calls == 1
        assert dead.calls == 0
    finally:
        environment.cleanup()


@pytest.mark.unit
@pytest.mark.ml
def test_checkpoint_round_trip_preserves_post_warmup_cadence():
    source = _make_wrapper(batch_size=10, train_freq=4)
    assert _fill_and_maybe_train(source, 10) == [10]

    state = source.get_model_state(include_replay_buffer=True)
    assert state["last_train_step_count"] == 10

    restored = _make_wrapper(batch_size=10, train_freq=4)
    restored.load_model_state(state)

    assert restored.step_count == 10
    assert restored._last_train_step_count == 10
    assert restored.should_train() is False

    for index in range(10, 13):
        _store(restored, float(index))
        assert restored.should_train() is False

    _store(restored, 13.0)
    assert restored.step_count == 14
    assert restored.should_train() is True


def _fail_nonterminal_train(wrapper: DQNWrapper) -> None:
    """Force a non-terminal update failure at the current store."""
    original_sample = wrapper.replay_buffer.sample

    def failing_sample(*args, **kwargs):
        raise RuntimeError("forced sample failure")

    wrapper.replay_buffer.sample = failing_sample
    try:
        assert wrapper.train(batch=None) is False
    finally:
        wrapper.replay_buffer.sample = original_sample


@pytest.mark.unit
@pytest.mark.ml
def test_checkpoint_round_trip_preserves_failed_train_backoff():
    source = _make_wrapper(batch_size=10, train_freq=4)
    for index in range(10):
        _store(source, float(index))

    assert source.should_train() is True
    _fail_nonterminal_train(source)
    failed_at = source.step_count
    assert failed_at == 10
    assert source._last_failed_train_step_count == failed_at
    assert source.should_train() is False

    state = source.get_model_state(include_replay_buffer=True)
    assert state["last_failed_train_step_count"] == failed_at

    restored = _make_wrapper(batch_size=10, train_freq=4)
    restored.load_model_state(state)

    assert restored.step_count == failed_at
    assert restored._last_failed_train_step_count == failed_at
    assert restored.should_train() is False

    for index in range(failed_at, failed_at + source.train_freq - 1):
        _store(restored, float(index))
        assert restored.should_train() is False

    _store(restored, float(failed_at + source.train_freq - 1))
    assert restored.step_count == failed_at + source.train_freq
    assert restored.should_train() is True


@pytest.mark.unit
@pytest.mark.ml
def test_legacy_checkpoint_resets_stale_last_failed_train_step_count():
    wrapper = _make_wrapper(batch_size=10, train_freq=4)
    for index in range(10):
        _store(wrapper, float(index))

    _fail_nonterminal_train(wrapper)
    assert wrapper._last_failed_train_step_count == 10
    assert wrapper.should_train() is False

    legacy_state = wrapper.get_model_state(include_replay_buffer=True)
    legacy_state.pop("last_failed_train_step_count")

    wrapper.load_model_state(legacy_state)

    assert wrapper.step_count == 10
    assert wrapper._last_failed_train_step_count is None
    assert len(wrapper.replay_buffer) >= wrapper.batch_size
    assert wrapper.should_train() is True


@pytest.mark.unit
@pytest.mark.ml
def test_weights_only_load_preserves_failed_train_backoff():
    wrapper = _make_wrapper(batch_size=10, train_freq=4)
    for index in range(10):
        _store(wrapper, float(index))

    _fail_nonterminal_train(wrapper)
    recorded = wrapper._last_failed_train_step_count
    policy_state = wrapper.get_model_state()["policy_state_dict"]

    wrapper.load_model_state({"policy_state_dict": policy_state})

    assert wrapper.step_count == 10
    assert wrapper._last_failed_train_step_count == recorded
    assert wrapper.should_train() is False


@pytest.mark.unit
@pytest.mark.ml
def test_legacy_checkpoint_resets_stale_last_train_step_count():
    wrapper = _make_wrapper(batch_size=10, train_freq=4)
    assert _fill_and_maybe_train(wrapper, 10) == [10]
    assert wrapper._last_train_step_count == 10

    legacy_state = wrapper.get_model_state(include_replay_buffer=True)
    legacy_state.pop("last_train_step_count")
    legacy_state["step_count"] = 6

    wrapper.load_model_state(legacy_state)

    assert wrapper.step_count == 6
    assert wrapper._last_train_step_count is None
    assert len(wrapper.replay_buffer) >= wrapper.batch_size
    assert wrapper.should_train() is True


@pytest.mark.unit
@pytest.mark.ml
def test_weights_only_load_preserves_cadence():
    wrapper = _make_wrapper(batch_size=10, train_freq=4)
    assert _fill_and_maybe_train(wrapper, 10) == [10]
    recorded = wrapper._last_train_step_count
    policy_state = wrapper.get_model_state()["policy_state_dict"]

    wrapper.load_model_state({"policy_state_dict": policy_state})

    assert wrapper.step_count == 10
    assert wrapper._last_train_step_count == recorded
    assert wrapper.should_train() is False


@pytest.mark.unit
@pytest.mark.ml
def test_flattened_unit_observation_batch_trains():
    """Flattened (1,) replay rows must stay batched when observation_shape is (1, 1)."""
    wrapper = DQNWrapper(
        num_actions=4,
        state_dim=1,
        observation_shape=(1, 1),
        batch_size=2,
        train_freq=1,
    )
    for index in range(2):
        state = np.array([float(index)], dtype=np.float32)
        wrapper.store_experience(state, 0, 0.0, state, False)

    sampled = wrapper.replay_buffer.sample(2)
    states = torch.tensor(np.asarray(sampled["state"]), dtype=torch.float32)
    q_values, _ = wrapper.policy.model(states)
    metrics = wrapper.train_on_batch({})

    assert tuple(q_values.shape) == (2, 4)
    assert "replay_beta" in metrics
    assert wrapper._last_train_step_count == 2


@pytest.mark.unit
@pytest.mark.ml
def test_bookkeeping_failure_after_learn_still_records_cadence():
    wrapper = _make_wrapper(batch_size=10, train_freq=4)
    for index in range(10):
        _store(wrapper, float(index))

    original_diagnostics = wrapper.replay_buffer.diagnostics

    def failing_diagnostics():
        raise RuntimeError("forced diagnostics failure")

    wrapper.replay_buffer.diagnostics = failing_diagnostics
    try:
        metrics = wrapper.train_on_batch({})
    finally:
        wrapper.replay_buffer.diagnostics = original_diagnostics

    assert metrics == {"loss": 0.0}
    assert wrapper._last_train_step_count == 10
    assert wrapper.should_train() is False


@pytest.mark.unit
@pytest.mark.ml
def test_include_latest_train_on_batch_leaves_cadence_unchanged():
    wrapper = _make_wrapper(batch_size=6, train_freq=4)
    assert _fill_and_maybe_train(wrapper, 6) == [6]
    recorded = wrapper._last_train_step_count
    assert recorded == 6

    _store(wrapper, 6.0)
    metrics = wrapper.train_on_batch({}, include_latest=True)

    assert "replay_beta" in metrics
    assert wrapper.step_count == 7
    assert wrapper._last_train_step_count == recorded


@pytest.mark.unit
@pytest.mark.ml
@pytest.mark.parametrize(
    "failure_mode",
    ["raise", "loss_only", "sample_error"],
)
def test_failed_train_does_not_advance_cadence(failure_mode):
    wrapper = _make_wrapper(batch_size=10, train_freq=4)
    for index in range(10):
        _store(wrapper, float(index))

    assert wrapper.should_train() is True
    original_train_on_batch = wrapper.train_on_batch
    original_sample = wrapper.replay_buffer.sample

    if failure_mode == "raise":

        def failing_train_on_batch(*args, **kwargs):
            raise RuntimeError("forced training failure")

        wrapper.train_on_batch = failing_train_on_batch
    elif failure_mode == "loss_only":

        def failing_train_on_batch(*args, **kwargs):
            return {"loss": 0.0}

        wrapper.train_on_batch = failing_train_on_batch
    else:

        def failing_sample(*args, **kwargs):
            raise RuntimeError("forced sample failure")

        wrapper.replay_buffer.sample = failing_sample

    try:
        trained = wrapper.train(batch=None)
    finally:
        wrapper.train_on_batch = original_train_on_batch
        wrapper.replay_buffer.sample = original_sample

    assert trained is False
    assert wrapper._last_train_step_count is None
    assert wrapper.should_train() is False

    for index in range(10, 13):
        _store(wrapper, float(index))
        assert wrapper.should_train() is False

    _store(wrapper, 13.0)
    assert wrapper.step_count == 14
    assert wrapper.should_train() is True

    assert wrapper.train(batch=None) is True
    assert wrapper._last_train_step_count == 14
    assert wrapper.should_train() is False


@pytest.mark.unit
@pytest.mark.ml
def test_square_1d_batch_trains_with_batched_q_values():
    """A (batch_size, state_dim) batch must stay batched when those sizes match."""
    wrapper = DQNWrapper(
        num_actions=4,
        state_dim=8,
        batch_size=8,
        train_freq=4,
    )
    assert wrapper.observation_shape == (8,)
    for index in range(8):
        _store(wrapper, float(index))

    seen: dict[str, tuple[int, ...]] = {}
    original_learn = wrapper.policy.learn

    def capturing_learn(batch, batch_size, repeat):
        q_values, _ = wrapper.policy.model(batch.obs)
        seen["q_shape"] = tuple(q_values.shape)
        return original_learn(batch, batch_size=batch_size, repeat=repeat)

    wrapper.policy.learn = capturing_learn
    trained = wrapper.train(batch=None)

    assert trained is True
    assert seen["q_shape"] == (8, 4)
    assert wrapper._last_train_step_count == 8


@pytest.mark.unit
@pytest.mark.ml
def test_policy_learn_exception_does_not_report_training_success():
    """``policy.learn`` failures are swallowed by ``train_on_batch`` and must not look trained."""
    wrapper = _make_wrapper(batch_size=10, train_freq=4)
    for index in range(10):
        _store(wrapper, float(index))

    def failing_learn(*args, **kwargs):
        raise RuntimeError("forced policy.learn failure")

    wrapper.policy.learn = failing_learn

    mock_agent = SimpleNamespace(agent_id="learn-fail", environment=None, device="cpu")
    module = DecisionModule(
        mock_agent,
        spaces.Discrete(get_action_count()),
        spaces.Box(low=-1, high=1, shape=(8,), dtype=np.float32),
        DecisionConfig(algorithm_type="dqn", rl_state_dim=8, rl_batch_size=10, rl_train_freq=4),
    )
    module.algorithm = wrapper

    assert wrapper.should_train() is True
    trained_now = module.train_if_ready()

    assert trained_now is False
    assert module._is_trained is False
    assert wrapper._last_train_step_count is None
    assert wrapper.should_train() is False

    metrics = wrapper.train_on_batch({})
    assert metrics == {"loss": 0.0}
    assert wrapper._last_train_step_count is None


@pytest.mark.unit
@pytest.mark.ml
def test_persistent_training_failure_does_not_resample_every_store():
    wrapper = _make_wrapper(batch_size=8, train_freq=4)
    sample_calls = {"count": 0}
    original_sample = wrapper.replay_buffer.sample

    def failing_sample(*args, **kwargs):
        sample_calls["count"] += 1
        raise RuntimeError("persistent sample failure")

    wrapper.replay_buffer.sample = failing_sample
    trained_attempts: list[int] = []
    try:
        for index in range(16):
            _store(wrapper, float(index))
            if wrapper.should_train():
                assert wrapper.train(batch=None) is False
                trained_attempts.append(wrapper.step_count)
    finally:
        wrapper.replay_buffer.sample = original_sample

    assert trained_attempts == [8, 12, 16]
    assert sample_calls["count"] == 3
    assert wrapper._last_train_step_count is None


@pytest.mark.unit
@pytest.mark.ml
def test_non_spatial_2d_observation_shape_trains():
    """2D non-spatial observations are flattened feature maps, not width-only vectors."""
    wrapper = DQNWrapper(
        num_actions=4,
        state_dim=12,
        observation_shape=(4, 3),
        batch_size=4,
        train_freq=1,
    )
    assert wrapper.policy.model.q_layers[0].in_features == 12

    unbatched = torch.zeros(4, 3)
    q_values, _ = wrapper.policy.model(unbatched)
    assert tuple(q_values.shape) == (1, 4)

    batched = torch.zeros(4, 4, 3)
    q_values, _ = wrapper.policy.model(batched)
    assert tuple(q_values.shape) == (4, 4)

    for index in range(4):
        state = np.full((4, 3), float(index), dtype=np.float32)
        wrapper.store_experience(state, 0, 0.0, state, False)

    metrics = wrapper.train_on_batch({})
    assert "replay_beta" in metrics
    assert wrapper._last_train_step_count == 4
    action = wrapper.select_action(np.zeros((4, 3), dtype=np.float32))
    assert 0 <= action < 4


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
