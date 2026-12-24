"""Regression tests for replay copy-on-store and next-state ring dedup (#1167)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from farm.config import SimulationConfig
from farm.core.decision.algorithms.rl_base import PrioritizedReplayBuffer
from farm.core.simulation import run_simulation


def _obs(value: float, shape: tuple[int, ...] = (2, 2)) -> np.ndarray:
    return np.full(shape, value, dtype=np.float32)


def _fill_consecutive(buffer: PrioritizedReplayBuffer, count: int, *, terminal_last: bool = False) -> None:
    for i in range(count):
        done = terminal_last and i == count - 1
        buffer.append(_obs(float(i)), i % 3, float(i), _obs(float(i + 1)), done)


def _data_ptr(array: np.ndarray) -> int:
    return int(array.__array_interface__["data"][0])


class TestReplayCopyOnStore:
    def test_wrapper_normalizes_without_copying_before_replay_owns_observations(self):
        pytest.importorskip("tianshou")
        from farm.core.decision.algorithms.tianshou import DQNWrapper

        wrapper = DQNWrapper(num_actions=4, state_dim=4, observation_shape=(2, 2), buffer_size=8)
        state = _obs(1.0)
        next_state = torch.full((2, 2), 2.0, requires_grad=True)
        assert np.shares_memory(wrapper._replay_observation(state), state)
        assert np.shares_memory(wrapper._replay_observation(next_state), next_state.detach().numpy())
        normalized = wrapper._replay_observation(torch.ones(2, 2, dtype=torch.bfloat16))
        assert normalized.dtype == np.float32

        wrapper.store_experience(state, 0, 1.0, next_state, False)
        state.fill(9.0)
        with torch.no_grad():
            next_state.fill_(8.0)
        stored = wrapper.replay_buffer.buffer[0]
        np.testing.assert_array_equal(stored["state"], _obs(1.0))
        np.testing.assert_array_equal(stored["next_state"], _obs(2.0))

    def test_mutation_after_append_does_not_rewrite_history(self):
        buffer = PrioritizedReplayBuffer(max_size=8)
        state = _obs(1.0)
        next_state = _obs(2.0)
        buffer.append(state, 0, 1.0, next_state, False)

        state[:] = 9.0
        next_state[:] = 8.0

        stored = buffer.buffer[0]
        np.testing.assert_array_equal(stored["state"], _obs(1.0))
        np.testing.assert_array_equal(stored["next_state"], _obs(2.0))
        assert stored["state"] is not state
        assert stored["next_state"] is not next_state

    def test_torch_observation_mutation_after_append_is_isolated(self):
        buffer = PrioritizedReplayBuffer(max_size=4)
        state = torch.ones(2, 2)
        next_state = torch.full((2, 2), 2.0)
        buffer.append(state, 1, 0.5, next_state, False)

        state.fill_(7.0)
        next_state.fill_(6.0)

        stored = buffer.buffer[0]
        np.testing.assert_array_equal(stored["state"], np.ones((2, 2), dtype=np.float32))
        np.testing.assert_array_equal(stored["next_state"], np.full((2, 2), 2.0, dtype=np.float32))

    def test_consecutive_next_state_is_deduplicated(self):
        buffer = PrioritizedReplayBuffer(max_size=8)
        _fill_consecutive(buffer, 4)

        assert buffer._next_aliased[0]
        assert buffer._next_aliased[1]
        assert buffer._next_aliased[2]
        assert not buffer._next_aliased[3]
        assert _data_ptr(buffer.buffer[0]["next_state"]) == _data_ptr(buffer.buffer[1]["state"])
        assert _data_ptr(buffer.buffer[1]["next_state"]) == _data_ptr(buffer.buffer[2]["state"])
        np.testing.assert_array_equal(buffer.buffer[0]["next_state"], buffer.buffer[1]["state"])

    def test_terminal_next_state_keeps_fallback_slot(self):
        buffer = PrioritizedReplayBuffer(max_size=8)
        buffer.append(_obs(0.0), 0, 0.0, _obs(1.0), True)
        buffer.append(_obs(1.0), 0, 0.0, _obs(2.0), False)

        assert not buffer._next_aliased[0]
        np.testing.assert_array_equal(buffer.buffer[0]["next_state"], _obs(1.0))
        assert _data_ptr(buffer.buffer[0]["next_state"]) != _data_ptr(buffer.buffer[1]["state"])

    def test_nonconsecutive_next_state_keeps_fallback_slot(self):
        buffer = PrioritizedReplayBuffer(max_size=8)
        buffer.append(_obs(0.0), 0, 0.0, _obs(9.0), False)
        buffer.append(_obs(1.0), 0, 0.0, _obs(2.0), False)

        assert not buffer._next_aliased[0]
        np.testing.assert_array_equal(buffer.buffer[0]["next_state"], _obs(9.0))
        assert _data_ptr(buffer.buffer[0]["next_state"]) != _data_ptr(buffer.buffer[1]["state"])

    def test_ring_wraparound_preserves_remaining_snapshots(self):
        buffer = PrioritizedReplayBuffer(max_size=4)
        _fill_consecutive(buffer, 7)

        assert len(buffer) == 4
        assert buffer.position == 3
        # After 7 writes into 4 slots, ring slots hold states 4,5,6,3.
        slot_states = [4.0, 5.0, 6.0, 3.0]
        slot_next = [5.0, 6.0, 7.0, 4.0]
        for index, (state_value, next_value) in enumerate(zip(slot_states, slot_next)):
            np.testing.assert_array_equal(buffer.buffer[index]["state"], _obs(state_value))
            np.testing.assert_array_equal(buffer.buffer[index]["next_state"], _obs(next_value))

        slice_data = buffer.get_transfer_slice(max_size=4)
        chronological_states = [exp["state"][0, 0] for exp in slice_data["experiences"]]
        chronological_next = [exp["next_state"][0, 0] for exp in slice_data["experiences"]]
        assert chronological_states == [3.0, 4.0, 5.0, 6.0]
        assert chronological_next == [4.0, 5.0, 6.0, 7.0]

    def test_sample_indices_and_rng_match_on_independent_fills(self):
        def _build(strategy: str) -> PrioritizedReplayBuffer:
            buffer = PrioritizedReplayBuffer(max_size=16, replay_strategy=strategy)
            rng = np.random.RandomState(0)
            for i in range(12):
                state = rng.randn(3).astype(np.float32)
                next_state = rng.randn(3).astype(np.float32)
                buffer.append(state, i % 4, float(i), next_state, i == 11)
            buffer.update_priorities(np.arange(12), np.linspace(0.1, 1.2, 12))
            return buffer

        for strategy in ("uniform", "prioritized"):
            first = _build(strategy)
            second = _build(strategy)
            np.random.seed(123)
            batch_a = first.sample(5)
            state_after_a = np.random.get_state()
            np.random.seed(123)
            batch_b = second.sample(5)
            state_after_b = np.random.get_state()

            np.testing.assert_array_equal(batch_a["indices"], batch_b["indices"])
            np.testing.assert_array_equal(batch_a["state"], batch_b["state"])
            np.testing.assert_array_equal(batch_a["next_state"], batch_b["next_state"])
            np.testing.assert_array_equal(batch_a["is_weights"], batch_b["is_weights"])
            assert state_after_a[0] == state_after_b[0]
            np.testing.assert_array_equal(state_after_a[1], state_after_b[1])

    def test_checkpoint_round_trip_preserves_copied_observations(self):
        pytest.importorskip("tianshou")
        from farm.core.decision.algorithms.tianshou import DQNWrapper

        wrapper = DQNWrapper(num_actions=4, state_dim=4, observation_shape=(2, 2), buffer_size=8)
        for i in range(5):
            wrapper.store_experience(_obs(float(i)), i % 4, float(i), _obs(float(i + 1)), i == 4)

        saved = wrapper.get_model_state(include_replay_buffer=True)
        restored = DQNWrapper(num_actions=4, state_dim=4, observation_shape=(2, 2), buffer_size=8)
        restored.load_model_state(saved)

        assert len(restored.replay_buffer) == 5
        for index in range(5):
            original = wrapper.replay_buffer.buffer[index]
            loaded = restored.replay_buffer.buffer[index]
            np.testing.assert_array_equal(original["state"], loaded["state"])
            np.testing.assert_array_equal(original["next_state"], loaded["next_state"])
            assert original["action"] == loaded["action"]
            assert original["reward"] == loaded["reward"]
            assert original["done"] == loaded["done"]
            loaded["state"][:] = -1.0
            np.testing.assert_array_equal(original["state"], _obs(float(index)))

    def test_sample_returns_owned_observation_batch(self):
        buffer = PrioritizedReplayBuffer(max_size=8, replay_strategy="uniform")
        _fill_consecutive(buffer, 6)
        batch = buffer.sample(4)
        sampled_states = np.array(batch["state"], copy=True)
        sampled_next = np.array(batch["next_state"], copy=True)

        buffer._states[:] = -1.0
        for fallback in buffer._next_fallback:
            if fallback is not None:
                fallback[:] = -2.0

        np.testing.assert_array_equal(batch["state"], sampled_states)
        np.testing.assert_array_equal(batch["next_state"], sampled_next)


def _learning_agents(environment) -> list:
    agents = []
    for agent in environment._agent_objects.values():
        algorithm = getattr(getattr(agent.behavior, "decision_module", None), "algorithm", None)
        buffer = getattr(algorithm, "replay_buffer", None)
        if buffer is not None and hasattr(buffer, "buffer"):
            agents.append(agent)
    return agents


def test_live_replay_keeps_historical_snapshots_after_perceive():
    """Live buffers must own historical copies, including distinct state/next_state rows."""
    config = SimulationConfig.from_centralized_config(environment="development")
    config.database.use_in_memory_db = True
    config.database.persist_db_on_completion = False

    mid_snapshots: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}

    def _capture_mid_history(environment, step):
        if step != 4:
            return
        for agent in _learning_agents(environment):
            buffer = agent.behavior.decision_module.algorithm.replay_buffer
            if len(buffer) < 2:
                continue
            mid_snapshots[agent.agent_id] = [
                (np.array(entry["state"], copy=True), np.array(entry["next_state"], copy=True))
                for entry in buffer.buffer
            ]

    environment = run_simulation(
        num_steps=8,
        config=config,
        path=None,
        save_config=False,
        seed=11,
        disable_console_logging=True,
        on_step_end=_capture_mid_history,
    )
    try:
        agents = _learning_agents(environment)
        assert agents, "expected learning agents with replay buffers"
        assert mid_snapshots, "expected historical replay snapshots after step 4"

        checked = 0
        saw_distinct_history = False
        agents_by_id = {agent.agent_id: agent for agent in agents}
        for agent_id, snapshots in mid_snapshots.items():
            agent = agents_by_id.get(agent_id)
            if agent is None:
                continue
            buffer = agent.behavior.decision_module.algorithm.replay_buffer
            if len(buffer) < len(snapshots):
                continue
            checked += 1
            for entry, (state_snapshot, next_snapshot) in zip(buffer.buffer, snapshots):
                np.testing.assert_array_equal(entry["state"], state_snapshot)
                np.testing.assert_array_equal(entry["next_state"], next_snapshot)

            pointers = set()
            for entry in buffer.buffer:
                pointers.add(_data_ptr(entry["state"]))
                pointers.add(_data_ptr(entry["next_state"]))
            assert len(pointers) > 1

            current_snapshots = [
                (np.array(entry["state"], copy=True), np.array(entry["next_state"], copy=True))
                for entry in buffer.buffer
            ]
            perception = agent.get_component("perception")
            cache = getattr(getattr(perception, "agent_observation", None), "dense_cache", None)
            current = agent._create_observation().detach().cpu().numpy()
            historical_equals_current = all(
                np.array_equal(entry["state"], current) and np.array_equal(entry["next_state"], current)
                for entry in buffer.buffer
            )
            distinct_history = any(
                not np.array_equal(state, next_state) for state, next_state in current_snapshots
            )
            if distinct_history:
                saw_distinct_history = True
            assert not historical_equals_current

            if cache is not None:
                cache_view = cache.detach().cpu().numpy()
                for entry in buffer.buffer:
                    assert not np.shares_memory(entry["state"], cache_view)
                    assert not np.shares_memory(entry["next_state"], cache_view)
                cache.add_(1.0)
                for entry, (state_snapshot, next_snapshot) in zip(buffer.buffer, current_snapshots):
                    np.testing.assert_array_equal(entry["state"], state_snapshot)
                    np.testing.assert_array_equal(entry["next_state"], next_snapshot)
                cache.add_(-1.0)

        assert checked >= 1
        assert saw_distinct_history, "expected at least one historical transition with state != next_state"
    finally:
        environment.cleanup()
