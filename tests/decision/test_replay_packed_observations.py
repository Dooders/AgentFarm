"""Lossless packed replay-observation storage (#1084)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from farm.core.decision.algorithms.observation_pack import (
    pack_observation,
    packed_nbytes,
    stored_observation,
    unpack_observation,
    unpack_observation_batch,
)
from farm.core.decision.algorithms.rl_base import PrioritizedReplayBuffer


def _bits(array: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(array, dtype=np.float32).view(np.uint32)


def _assert_bit_equal(actual: np.ndarray, expected: np.ndarray) -> None:
    np.testing.assert_array_equal(_bits(actual), _bits(expected))
    assert actual.dtype == np.float32
    assert actual.flags["C_CONTIGUOUS"]


def _realistic_six_channel(seed: int = 0) -> np.ndarray:
    rng = np.random.RandomState(seed)
    obs = np.zeros((6, 13, 13), dtype=np.float32)
    yy, xx = np.ogrid[:13, :13]
    visibility = ((yy - 6) ** 2 + (xx - 6) ** 2) <= 36
    obs[4] = visibility.astype(np.float32)
    obs[5][visibility] = 1.0
    obs[5, 2, 3] = np.float32(0.81)
    obs[5, 4, 8] = np.float32(0.6561)
    obs[0, 6, 6] = np.float32(0.73)
    obs[1, 5, 7] = np.float32(0.41)
    obs[2, 8, 4] = np.float32(0.22)
    obs[3, 6, 9] = np.float32(rng.uniform(0.1, 0.9))
    return obs


def _round_trip(observation: np.ndarray) -> np.ndarray:
    packed = pack_observation(observation)
    restored = unpack_observation(packed)
    _assert_bit_equal(restored, np.ascontiguousarray(observation, dtype=np.float32))
    return restored


def _optional_field_value(batch_value: Any, row: int) -> Any:
    value = batch_value[row]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _assert_optional_field_aligned(buffer: PrioritizedReplayBuffer, batch: dict, key: str) -> None:
    assert key in batch
    assert len(batch[key]) == len(batch["action"]) == len(batch["indices"])
    for row, index in enumerate(batch["indices"]):
        entry = buffer.buffer[int(index)]
        expected = entry[key] if key in entry else None
        actual = _optional_field_value(batch[key], row)
        if expected is None:
            assert actual is None
        else:
            assert actual == expected


class TestPackedObservationRoundTrip:
    def test_realistic_six_channel_round_trip_is_bit_exact(self):
        observation = _realistic_six_channel()
        packed = pack_observation(observation)
        assert packed.dense is None
        assert packed_nbytes(packed) < observation.nbytes
        _round_trip(observation)

    @pytest.mark.parametrize(
        "observation",
        [
            np.zeros((6, 13, 13), dtype=np.float32),
            np.ones((6, 13, 13), dtype=np.float32),
            np.array([0.0, -0.0, 1.0, -1.0], dtype=np.float32),
            np.array([np.nextafter(np.float32(0.0), np.float32(1.0))], dtype=np.float32),
            np.array([np.float32(np.nan), np.float32(np.inf), np.float32(-np.inf)], dtype=np.float32),
            np.array([0.5, 0.81, 0.6561], dtype=np.float32),
        ],
    )
    def test_edge_case_round_trip_is_bit_exact(self, observation):
        _round_trip(observation)

    def test_negative_zero_is_not_treated_as_positive_zero(self):
        observation = np.array([-0.0, 0.0], dtype=np.float32)
        packed = pack_observation(observation)
        restored = unpack_observation(packed)
        assert _bits(restored)[0] == np.uint32(0x80000000)
        assert _bits(restored)[1] == np.uint32(0x00000000)

    def test_dense_fallback_stores_raw_float32_when_packing_would_not_shrink(self):
        rng = np.random.RandomState(7)
        observation = rng.randn(6, 13, 13).astype(np.float32)
        snapshot = observation.copy()
        packed = pack_observation(observation)
        assert packed.dense is not None
        assert packed.dense.dtype == np.float32
        assert packed.dense.flags["C_CONTIGUOUS"]
        assert packed_nbytes(packed) == observation.nbytes
        _assert_bit_equal(unpack_observation(packed), snapshot)
        observation[:] = 3.0
        _assert_bit_equal(unpack_observation(packed), snapshot)
        _assert_bit_equal(packed.dense, snapshot)

    def test_non_contiguous_and_non_float32_inputs_round_trip(self):
        base = np.arange(24, dtype=np.float64).reshape(4, 6)
        view = base[:, ::2]
        assert not view.flags["C_CONTIGUOUS"]
        packed = pack_observation(view)
        restored = unpack_observation(packed)
        expected = np.array(view, dtype=np.float32, copy=True, order="C")
        _assert_bit_equal(restored, expected)

        tensor = torch.tensor([[0.0, 1.0], [-0.0, 0.25]], dtype=torch.float64)
        packed_tensor = pack_observation(tensor)
        _assert_bit_equal(unpack_observation(packed_tensor), tensor.numpy().astype(np.float32))

    def test_uint32_indices_when_flat_size_exceeds_uint16(self):
        observation = np.zeros(65_536, dtype=np.float32)
        observation[-1] = np.float32(0.5)
        packed = pack_observation(observation)
        assert packed.dense is None
        assert packed.sparse_indices.dtype == np.uint32
        _round_trip(observation)

    def test_uint16_indices_for_default_observation_size(self):
        observation = _realistic_six_channel()
        packed = pack_observation(observation)
        assert packed.sparse_indices.dtype == np.uint16

    def test_small_vectors_use_dense_fallback_when_object_overhead_dominates(self):
        observation = np.array([0.1, 0.0, 1.0, 0.2, 0.0, 0.3, 0.0, 0.4], dtype=np.float32)
        packed = pack_observation(observation)
        assert packed.dense is not None
        _round_trip(observation)

    def test_scalar_observation_round_trip_and_batch_unpack(self):
        observation = np.array(0.5, dtype=np.float32)
        packed = pack_observation(observation)
        restored = unpack_observation(packed)
        _assert_bit_equal(restored, observation)
        batch = unpack_observation_batch([packed, pack_observation(np.array(0.25, dtype=np.float32))])
        assert batch.shape == (2,)
        _assert_bit_equal(batch[0], observation)
        _assert_bit_equal(batch[1], np.array(0.25, dtype=np.float32))


class TestPackedReplayBuffer:
    def test_push_owns_memory_and_sample_is_bit_exact(self):
        buffer = PrioritizedReplayBuffer(max_size=8, replay_strategy="uniform")
        state = _realistic_six_channel(1)
        next_state = _realistic_six_channel(2)
        state_snapshot = state.copy()
        next_snapshot = next_state.copy()
        buffer.append(state, 1, 0.5, next_state, False)
        state[:] = 9.0
        next_state[:] = 8.0

        stored_state = buffer.buffer[0]["state"]
        stored_next = buffer.buffer[0]["next_state"]
        _assert_bit_equal(stored_state, state_snapshot)
        _assert_bit_equal(stored_next, next_snapshot)
        assert not np.shares_memory(stored_state, state)
        packed = stored_observation(buffer.buffer[0], "state")
        assert packed.dense is None or not np.shares_memory(packed.dense, state)

        buffer.append(_realistic_six_channel(3), 0, 0.1, _realistic_six_channel(4), True)
        batch = buffer.sample(2)
        for row in range(2):
            index = int(batch["indices"][row])
            _assert_bit_equal(batch["state"][row], buffer.buffer[index]["state"])
            _assert_bit_equal(batch["next_state"][row], buffer.buffer[index]["next_state"])

    def test_wrapped_ring_and_shared_next_state_are_bit_exact(self):
        buffer = PrioritizedReplayBuffer(max_size=4)
        observations = [_realistic_six_channel(i) for i in range(8)]
        for i in range(7):
            buffer.append(observations[i], i % 3, float(i), observations[i + 1], False)

        assert len(buffer) == 4
        slot_states = [observations[4], observations[5], observations[6], observations[3]]
        slot_next = [observations[5], observations[6], observations[7], observations[4]]
        for index, (state, next_state) in enumerate(zip(slot_states, slot_next)):
            _assert_bit_equal(buffer.buffer[index]["state"], state)
            _assert_bit_equal(buffer.buffer[index]["next_state"], next_state)

        assert buffer._next_aliased[0]
        assert stored_observation(buffer.buffer[0], "next_state") is stored_observation(buffer.buffer[1], "state")
        _assert_bit_equal(buffer.buffer[0]["next_state"], buffer.buffer[1]["state"])

        slice_data = buffer.get_transfer_slice(max_size=4)
        chronological = [observations[3], observations[4], observations[5], observations[6]]
        chronological_next = [observations[4], observations[5], observations[6], observations[7]]
        for experience, state, next_state in zip(slice_data["experiences"], chronological, chronological_next):
            _assert_bit_equal(experience["state"], state)
            _assert_bit_equal(experience["next_state"], next_state)
            assert isinstance(experience["state"], np.ndarray)
            assert experience["state"].dtype == np.float32

    def test_transfer_slice_and_checkpoint_keep_float32_contract(self):
        pytest.importorskip("tianshou")
        from farm.core.decision.algorithms.tianshou import DQNWrapper

        wrapper = DQNWrapper(num_actions=4, state_dim=4, observation_shape=(6, 13, 13), buffer_size=8)
        observations = [_realistic_six_channel(i) for i in range(6)]
        for i in range(5):
            wrapper.store_experience(observations[i], i % 4, float(i), observations[i + 1], i == 4)

        saved = wrapper.get_model_state(include_replay_buffer=True)
        entries = saved["replay_buffer_state"]["entries"]
        assert entries
        for entry in entries:
            assert isinstance(entry["state"], np.ndarray)
            assert isinstance(entry["next_state"], np.ndarray)
            assert entry["state"].dtype == np.float32
            assert entry["next_state"].dtype == np.float32

        restored = DQNWrapper(num_actions=4, state_dim=4, observation_shape=(6, 13, 13), buffer_size=8)
        restored.load_model_state(saved)
        assert len(restored.replay_buffer) == 5
        for index in range(5):
            original = wrapper.replay_buffer.buffer[index]
            loaded = restored.replay_buffer.buffer[index]
            _assert_bit_equal(original["state"], loaded["state"])
            _assert_bit_equal(original["next_state"], loaded["next_state"])
            loaded_packed = stored_observation(loaded, "state")
            if loaded_packed.dense is not None:
                loaded_packed.dense[:] = -1.0
            else:
                loaded_packed.sparse_values[:] = -1.0
                loaded_packed.ones_mask[:] = 0
            _assert_bit_equal(original["state"], observations[index])

        latest_index = len(wrapper.replay_buffer) - 1
        latest = wrapper.replay_buffer.buffer[latest_index]
        _assert_bit_equal(latest["state"], observations[4])
        _assert_bit_equal(latest["next_state"], observations[5])

    def test_dense_optional_channels_use_raw_fallback_in_buffer(self):
        rng = np.random.RandomState(11)
        state = rng.randn(7, 13, 13).astype(np.float32)
        next_state = rng.randn(7, 13, 13).astype(np.float32)
        buffer = PrioritizedReplayBuffer(max_size=4)
        buffer.append(state, 0, 1.0, next_state, False)
        packed_state = stored_observation(buffer.buffer[0], "state")
        packed_next = stored_observation(buffer.buffer[0], "next_state")
        assert packed_state.dense is not None
        assert packed_next.dense is not None
        _assert_bit_equal(buffer.buffer[0]["state"], state)
        _assert_bit_equal(buffer.buffer[0]["next_state"], next_state)

    def test_dict_conversion_and_splat_unpack_observations(self):
        buffer = PrioritizedReplayBuffer(max_size=4)
        state = _realistic_six_channel(21)
        next_state = _realistic_six_channel(22)
        buffer.append(state, 0, 1.0, next_state, False)
        entry = buffer.buffer[0]

        as_dict = dict(entry)
        splatted = {**entry}
        for snapshot in (as_dict, splatted, entry.copy()):
            assert isinstance(snapshot["state"], np.ndarray)
            assert isinstance(snapshot["next_state"], np.ndarray)
            _assert_bit_equal(snapshot["state"], state)
            _assert_bit_equal(snapshot["next_state"], next_state)

    def test_mutating_unpacked_state_does_not_mutate_stored_transition(self):
        buffer = PrioritizedReplayBuffer(max_size=4)
        state = _realistic_six_channel(41)
        next_state = _realistic_six_channel(42)
        snapshot = state.copy()
        next_snapshot = next_state.copy()
        buffer.append(state, 0, 1.0, next_state, False)

        buffer.buffer[0]["state"][...] = 7.0
        buffer.buffer[0]["next_state"][...] = 8.0

        _assert_bit_equal(buffer.buffer[0]["state"], snapshot)
        _assert_bit_equal(buffer.buffer[0]["next_state"], next_snapshot)

    def test_sample_allows_optional_fields_missing_from_later_entries(self):
        buffer = PrioritizedReplayBuffer(max_size=4, replay_strategy="uniform")
        buffer.append(
            _realistic_six_channel(31),
            0,
            1.0,
            _realistic_six_channel(32),
            False,
            log_prob=-0.5,
        )
        buffer.append(_realistic_six_channel(33), 1, 0.5, _realistic_six_channel(34), True)
        batch = buffer.sample(2)
        _assert_optional_field_aligned(buffer, batch, "log_prob")

    def test_sample_keeps_optional_fields_that_appear_only_in_later_entries(self):
        buffer = PrioritizedReplayBuffer(max_size=4, replay_strategy="uniform")
        buffer.append(_realistic_six_channel(35), 0, 1.0, _realistic_six_channel(36), False)
        buffer.append(
            _realistic_six_channel(37),
            1,
            0.5,
            _realistic_six_channel(38),
            True,
            log_prob=-0.25,
        )
        batch = buffer.sample(2)
        _assert_optional_field_aligned(buffer, batch, "log_prob")
