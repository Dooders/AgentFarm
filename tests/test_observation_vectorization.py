"""Regression tests for fingerprint-preserving observation vectorization.

These checks lock the live perception path and ``Environment.observe`` to the
channel values produced on ``dev`` before observation construction was
vectorized, and they assert the buffer-reuse / single-rebuild invariants.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from farm.config import SimulationConfig
from farm.core.agent import AgentComponentConfig, AgentFactory, AgentServices
from farm.core.channels import (
    DEFAULT_OBSERVATION_CHANNELS,
    Channel,
    WorldLayerHandler,
    registered_channel_names,
)
from farm.core.environment import Environment
from farm.core.observations import AgentObservation, ObservationConfig, SparsePoints, StorageMode

GOLD_PATH = Path(__file__).parent / "fixtures" / "observation_dev_gold.json"
SEED = 1234567890


def _sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _build_gold_world():
    _seed_everything(SEED)
    config = SimulationConfig.from_centralized_config(environment="development")
    config.seed = SEED
    config.database.use_in_memory_db = True
    config.database.persist_db_on_completion = False
    config.performance.max_learning_updates_per_step = -1
    config.combat.defense_healing = 1.0  # Match the pre-vectorization fixture's default.

    env = Environment(
        width=20,
        height=20,
        resource_distribution={"amount": 8},
        config=config,
        db_path=None,
    )
    services = AgentServices(spatial_service=env.spatial_service)
    factory = AgentFactory(services)
    agents = []
    for index, position in enumerate([(5.0, 5.0), (8.5, 7.25), (12.0, 11.0)]):
        agent = factory.create_default_agent(
            f"a{index}",
            position,
            config=AgentComponentConfig.from_simulation_config(config),
            environment=env,
        )
        env.add_agent(agent)
        agents.append(agent)
    return env, agents


def test_fixed_seed_observation_tensors_match_dev_channel_for_channel():
    """Live perception and Environment.observe stay bit-identical to current dev."""
    gold = json.loads(GOLD_PATH.read_text(encoding="utf-8"))
    env, agents = _build_gold_world()
    try:
        for step, expected_step in enumerate(gold["steps"]):
            env.spatial_index.update()
            for agent in agents:
                if not agent.alive:
                    continue
                live = (
                    agent.get_component("perception")
                    .get_observation_tensor()
                    .detach()
                    .cpu()
                    .contiguous()
                    .numpy()
                )
                observed = np.ascontiguousarray(env.observe(agent.agent_id))
                expected = expected_step[agent.agent_id]
                window = 2 * env.observation_config.R + 1
                expected_shape = (len(DEFAULT_OBSERVATION_CHANNELS), window, window)
                assert live.shape == expected_shape
                assert observed.shape == expected_shape
                gold_names = registered_channel_names()
                for compact_index, name in enumerate(env.resolved_observation_channels):
                    gold_index = gold_names.index(name)
                    assert _sha256(live[compact_index]) == expected["live_channels"][gold_index]
                    assert _sha256(observed[compact_index]) == expected["observe_channels"][gold_index]
            for agent in list(env.alive_agent_objects):
                agent.act()
            env.update()
    finally:
        env.cleanup()


def test_dense_cache_is_preallocated_and_reused():
    config = ObservationConfig(R=3, enable_metrics=True)
    observation = AgentObservation(config)
    assert observation.dense_cache is not None
    cache_ptr = observation.dense_cache.data_ptr()

    world_layers = {
        "RESOURCES": torch.zeros(7, 7),
        "OBSTACLES": torch.zeros(7, 7),
        "TERRAIN_COST": torch.zeros(7, 7),
    }
    observation.perceive_world(
        world_layers=world_layers,
        agent_world_pos=(3, 3),
        self_hp01=1.0,
        allies=[],
        enemies=[],
    )
    first = observation.tensor()
    observation.perceive_world(
        world_layers=world_layers,
        agent_world_pos=(3, 3),
        self_hp01=0.5,
        allies=[],
        enemies=[],
    )
    second = observation.tensor()

    assert observation.dense_cache.data_ptr() == cache_ptr
    assert first.data_ptr() == cache_ptr
    assert second.data_ptr() == cache_ptr
    assert second[Channel.SELF_HP, 3, 3] == pytest.approx(0.5)


def test_perceive_world_builds_dense_tensor_once():
    config = ObservationConfig(R=3, enable_metrics=True)
    observation = AgentObservation(config)
    world_layers = {
        "RESOURCES": torch.zeros(7, 7),
        "OBSTACLES": torch.zeros(7, 7),
    }

    rebuilds_before = observation.get_metrics()["dense_rebuilds"]
    observation.perceive_world(
        world_layers=world_layers,
        agent_world_pos=(3, 3),
        self_hp01=1.0,
        allies=[],
        enemies=[],
    )
    rebuilds_after_perceive = observation.get_metrics()["dense_rebuilds"]
    observation.tensor()
    rebuilds_after_first_tensor = observation.get_metrics()["dense_rebuilds"]
    observation.tensor()
    rebuilds_after_second_tensor = observation.get_metrics()["dense_rebuilds"]

    assert rebuilds_after_perceive == rebuilds_before
    assert rebuilds_after_first_tensor == rebuilds_before
    assert rebuilds_after_second_tensor == rebuilds_before


def test_update_known_empty_does_not_rebuild_dense_tensor():
    config = ObservationConfig(R=3, enable_metrics=True)
    observation = AgentObservation(config)
    world_layers = {
        "RESOURCES": torch.zeros(7, 7),
        "OBSTACLES": torch.zeros(7, 7),
    }
    observation.perceive_world(
        world_layers=world_layers,
        agent_world_pos=(3, 3),
        self_hp01=1.0,
        allies=[],
        enemies=[],
    )
    rebuilds_before = observation.get_metrics()["dense_rebuilds"]
    observation.update_known_empty()
    assert observation.get_metrics()["dense_rebuilds"] == rebuilds_before
    assert observation.tensor()[Channel.KNOWN_EMPTY, 3, 3] == pytest.approx(1.0)


def test_sparse_grid_store_during_perceive_updates_live_plane(monkeypatch):
    """Custom handlers that still call ``_store_sparse_grid`` must refresh dense_cache."""
    config = ObservationConfig(R=3, grid_sparsify_enabled=False)
    observation = AgentObservation(config)
    resources = torch.zeros(7, 7)
    resources[3, 3] = 0.75

    def sparse_process(self, observation, channel_idx, config, agent_world_pos, **kwargs):
        world_layers = kwargs.get("world_layers", {})
        if self.layer_key not in world_layers:
            return
        observation._store_sparse_grid(channel_idx, world_layers[self.layer_key])

    monkeypatch.setattr(WorldLayerHandler, "process", sparse_process)
    observation.perceive_world(
        world_layers={
            "RESOURCES": resources,
            "OBSTACLES": torch.zeros(7, 7),
            "TERRAIN_COST": torch.zeros(7, 7),
        },
        agent_world_pos=(3, 3),
        self_hp01=1.0,
        allies=[],
        enemies=[],
    )

    tensor = observation.tensor()
    assert tensor[Channel.RESOURCES, 3, 3] == pytest.approx(0.75)
    assert tensor[Channel.KNOWN_EMPTY, 3, 3] == pytest.approx(0.0)


def test_sparsified_dynamic_grid_keeps_reduction_and_pruning():
    config = ObservationConfig(
        R=2,
        grid_sparsify_enabled=True,
        grid_sparsify_threshold=0.5,
        grid_sparse_reduction="max",
        gamma_dmg=0.85,
    )
    observation = AgentObservation(config)
    damage = torch.zeros(5, 5)
    damage[2, 2] = 0.8
    observation.perceive_world(
        world_layers={
            "RESOURCES": torch.zeros(5, 5),
            "OBSTACLES": torch.zeros(5, 5),
            "DAMAGE_HEAT": damage,
        },
        agent_world_pos=(2, 2),
        self_hp01=1.0,
        allies=[],
        enemies=[],
    )
    observation.perceive_world(
        world_layers={"RESOURCES": torch.zeros(5, 5), "OBSTACLES": torch.zeros(5, 5)},
        agent_world_pos=(2, 2),
        self_hp01=1.0,
        allies=[],
        enemies=[],
        recent_damage_world=[(2, 2, 0.1)],
    )
    assert observation.tensor()[Channel.DAMAGE_HEAT, 2, 2] == pytest.approx(0.68)

    sparse_known = ObservationConfig(R=3, fov_radius=1, gamma_known=0.1)
    known = AgentObservation(sparse_known)
    empty = {"RESOURCES": torch.zeros(7, 7), "OBSTACLES": torch.zeros(7, 7)}
    known.perceive_world(
        world_layers=empty,
        agent_world_pos=(3, 3),
        self_hp01=1.0,
        allies=[],
        enemies=[],
    )
    occupied = {"RESOURCES": torch.ones(7, 7), "OBSTACLES": torch.zeros(7, 7)}
    for _ in range(8):
        known.perceive_world(
            world_layers=occupied,
            agent_world_pos=(3, 3),
            self_hp01=1.0,
            allies=[],
            enemies=[],
        )
    assert torch.count_nonzero(known.tensor()[Channel.KNOWN_EMPTY]) == 0


def test_dense_high_frequency_events_survive_later_decay():
    config = ObservationConfig(
        R=2,
        storage_mode=StorageMode.DENSE,
        high_frequency_channels=["DAMAGE_HEAT"],
        gamma_dmg=0.85,
    )
    observation = AgentObservation(config)
    damage = torch.zeros(5, 5)
    damage[2, 2] = 0.8
    observation.perceive_world(
        world_layers={
            "RESOURCES": torch.zeros(5, 5),
            "OBSTACLES": torch.zeros(5, 5),
            "DAMAGE_HEAT": damage,
        },
        agent_world_pos=(2, 2),
        self_hp01=1.0,
        allies=[],
        enemies=[],
    )
    observation.perceive_world(
        world_layers={"RESOURCES": torch.zeros(5, 5), "OBSTACLES": torch.zeros(5, 5)},
        agent_world_pos=(2, 2),
        self_hp01=1.0,
        allies=[],
        enemies=[],
        recent_damage_world=[(2, 2, 0.1)],
    )
    observation.perceive_world(
        world_layers={"RESOURCES": torch.zeros(5, 5), "OBSTACLES": torch.zeros(5, 5)},
        agent_world_pos=(2, 2),
        self_hp01=1.0,
        allies=[],
        enemies=[],
        recent_damage_world=[],
    )
    assert observation.tensor()[Channel.DAMAGE_HEAT, 2, 2] == pytest.approx(0.085)
    assert Channel.DAMAGE_HEAT not in observation._prebuilt_dense


def test_sparsify_drops_effective_zero_resource_values():
    config = ObservationConfig(R=2, grid_sparsify_enabled=True, grid_sparsify_threshold=0.5)
    observation = AgentObservation(config)
    resources = torch.zeros(5, 5)
    resources[0, 0] = 0.5
    resources[0, 1] = 5e-13
    observation.perceive_world(
        world_layers={"RESOURCES": resources, "OBSTACLES": torch.zeros(5, 5)},
        agent_world_pos=(2, 2),
        self_hp01=1.0,
        allies=[],
        enemies=[],
    )
    tensor = observation.tensor()
    assert tensor[Channel.RESOURCES, 0, 0] == pytest.approx(0.5)
    assert tensor[Channel.RESOURCES, 0, 1] == pytest.approx(0.0)


def test_perceive_world_records_sparse_apply_metrics():
    config = ObservationConfig(R=2, enable_metrics=True)
    observation = AgentObservation(config)
    observation.perceive_world(
        world_layers={"RESOURCES": torch.zeros(5, 5), "OBSTACLES": torch.zeros(5, 5)},
        agent_world_pos=(2, 2),
        self_hp01=1.0,
        allies=[(2, 2, 0.5)],
        enemies=[],
    )
    metrics = observation.get_metrics()
    assert metrics["sparse_apply_calls"] >= 1
    assert metrics["dense_rebuilds"] == 0


def test_hybrid_grid_sparsify_and_sparse_metrics_still_work():
    config = ObservationConfig(
        R=2,
        dtype="float32",
        grid_sparsify_enabled=True,
        grid_sparsify_threshold=0.25,
        enable_metrics=True,
        storage_mode=StorageMode.HYBRID,
    )
    observation = AgentObservation(config)
    size = 2 * config.R + 1
    grid = torch.zeros(size, size, dtype=config.torch_dtype)
    grid[0, 0] = 1.0
    grid[size - 1, size // 2] = 0.5

    observation._store_sparse_grid(Channel.RESOURCES, grid)
    assert isinstance(observation.sparse_channels[Channel.RESOURCES], SparsePoints)
    dense = observation.tensor()
    assert torch.equal(dense[Channel.RESOURCES], grid)
    metrics = observation.get_metrics()
    assert metrics["sparse_logical_bytes"] < metrics["dense_bytes"]
    assert metrics["dense_rebuilds"] >= 1


def test_world_layer_handler_copies_local_window_into_plane():
    config = ObservationConfig(R=3)
    observation = AgentObservation(config)
    handler = WorldLayerHandler("RESOURCES", "RESOURCES")
    window = torch.arange(49, dtype=torch.float32).reshape(7, 7)

    handler.process(
        observation,
        Channel.RESOURCES,
        config,
        (10, 10),
        world_layers={"RESOURCES": window},
        world_shape=(40, 40),
        agent_orientation=0.0,
    )

    assert torch.equal(observation.dense_cache[Channel.RESOURCES], window)
    window.fill_(0.0)
    assert observation.dense_cache[Channel.RESOURCES, 0, 1] == pytest.approx(1.0)


def test_perception_reuses_local_layer_buffers():
    env, agents = _build_gold_world()
    try:
        perception = agents[0].get_component("perception")
        first = perception._create_world_layers()
        resource_ptr = first["RESOURCES"].data_ptr()
        resource_np_id = id(perception._resource_np)

        second = perception._create_world_layers()
        assert second["RESOURCES"].data_ptr() == resource_ptr
        assert id(perception._resource_np) == resource_np_id
        assert "OBSTACLES" not in second
        assert "TERRAIN_COST" not in second
    finally:
        env.cleanup()


def test_environment_reuses_zero_window_for_untouched_layers():
    env, agents = _build_gold_world()
    try:
        agent = agents[0]
        first = env._make_environmental_layer_tensor("OBSTACLES", 5, 5, env.observation_config.R)
        second = env._make_environmental_layer_tensor("TERRAIN_COST", 8, 7, env.observation_config.R)
        assert first.data_ptr() == second.data_ptr()
        assert torch.count_nonzero(first) == 0
        observed = env.observe(agent.agent_id)
        window = 2 * env.observation_config.R + 1
        assert observed.shape == (len(DEFAULT_OBSERVATION_CHANNELS), window, window)
        assert "OBSTACLES" not in env.resolved_observation_channels
        assert "TERRAIN_COST" not in env.resolved_observation_channels
    finally:
        env.cleanup()
