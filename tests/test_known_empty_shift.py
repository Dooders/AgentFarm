"""Egocentric KNOWN_EMPTY shifting when an agent moves (issue #1302)."""

from __future__ import annotations

import math
from unittest.mock import patch

import pytest
import torch

from farm.config import SimulationConfig
from farm.config.config import EnvironmentConfig, PopulationConfig, ResourceConfig
from farm.core.agent import AgentComponentConfig, AgentFactory, AgentServices
from farm.core.channels import Channel, build_channel_registry
from farm.core.environment import Environment
from farm.core.observations import (
    AgentObservation,
    ObservationConfig,
    StorageMode,
    _build_reproject_maps,
    _scatter_amax,
    make_disk_mask,
    reproject_egocentric_plane,
    rotate_egocentric_plane,
    shift_egocentric_plane,
    world_cell_to_local_index,
)

STORAGE_MODES = [StorageMode.HYBRID, StorageMode.DENSE]


def _empty_world(size: int = 20) -> dict[str, torch.Tensor]:
    zeros = torch.zeros(size, size)
    return {"RESOURCES": zeros.clone(), "OBSTACLES": zeros.clone()}


def _observe(
    observation: AgentObservation,
    world_layers: dict[str, torch.Tensor],
    pos: tuple[int, int],
    orientation: float = 0.0,
) -> torch.Tensor:
    observation.perceive_world(
        world_layers=world_layers,
        agent_world_pos=pos,
        self_hp01=1.0,
        allies=[],
        enemies=[],
        agent_orientation=orientation,
    )
    return observation.tensor()


def _known_empty_index(observation: AgentObservation) -> int:
    return observation.registry.get_index("KNOWN_EMPTY")


def _visibility_index(observation: AgentObservation) -> int:
    return observation.registry.get_index("VISIBILITY")


@pytest.mark.unit
def test_shift_egocentric_plane_moves_content_opposite_agent_step():
    plane = torch.zeros(5, 5)
    plane[2, 3] = 1.0
    shifted = shift_egocentric_plane(plane, dy=0, dx=1)
    assert shifted[2, 2] == pytest.approx(1.0)
    assert shifted[2, 3] == pytest.approx(0.0)
    assert shifted[2, 4] == pytest.approx(0.0)


@pytest.mark.unit
def test_shift_egocentric_plane_clears_when_move_exceeds_window():
    plane = torch.ones(5, 5)
    assert torch.count_nonzero(shift_egocentric_plane(plane, dy=5, dx=0)) == 0
    assert torch.count_nonzero(shift_egocentric_plane(plane, dy=0, dx=-5)) == 0


def _patterned_plane(size: int = 13) -> torch.Tensor:
    plane = torch.arange(size * size, dtype=torch.float32).reshape(size, size)
    plane[0, 1] = 0.25
    plane[size // 2, size // 2] = 1.0
    return plane


@pytest.mark.unit
@pytest.mark.parametrize(
    "delta",
    [(0, 1), (1, 0), (1, 1), (-1, 2), (3, -2), (0, 4), (-5, -3)],
)
@pytest.mark.parametrize("size", [7, 13])
def test_orientation_zero_reproject_matches_shift(delta, size):
    dy, dx = delta
    plane = _patterned_plane(size)
    previous = (20, 20)
    current = (previous[0] + dy, previous[1] + dx)
    reprojected = reproject_egocentric_plane(plane, previous, 0.0, current, 0.0)
    shifted = shift_egocentric_plane(plane, dy, dx)
    torch.testing.assert_close(reprojected, shifted, atol=0.0, rtol=0.0)


@pytest.mark.unit
def test_orientation_zero_reproject_matches_shift_for_truncated_float_coords():
    plane = _patterned_plane(7)
    reprojected = reproject_egocentric_plane(plane, (10.9, 10.2), 0.0, (11.8, 12.7), 0.0)
    shifted = shift_egocentric_plane(plane, dy=int(11.8) - int(10.9), dx=int(12.7) - int(10.2))
    torch.testing.assert_close(reprojected, shifted, atol=0.0, rtol=0.0)


def _scalar_world_cell_reproject(
    plane: torch.Tensor,
    previous_world_pos: tuple[int, int],
    previous_orientation: float,
    current_world_pos: tuple[int, int],
    current_orientation: float,
) -> torch.Tensor:
    """Reproject with the pre-#1309 scalar world-cell maps and scatter path."""
    size = int(plane.shape[-1])
    src_index, dst_index, carry_src, carry_dst = _build_reproject_maps(
        size,
        previous_world_pos,
        previous_orientation,
        current_world_pos,
        current_orientation,
        device=plane.device,
    )
    aligned = torch.zeros(plane.numel(), dtype=plane.dtype, device=plane.device)
    flat_plane = plane.reshape(-1)
    _scatter_amax(aligned, dst_index, flat_plane[src_index])
    if carry_src.numel() > 0:
        carry_values = flat_plane[carry_src]
        nonzero = carry_values != 0
        _scatter_amax(aligned, carry_dst[nonzero], carry_values[nonzero])
    return aligned.view_as(plane)


@pytest.mark.unit
@pytest.mark.parametrize("previous_orientation, current_orientation", [(0.0, 90.0), (90.0, 180.0), (270.0, 0.0)])
def test_cardinal_right_angle_pure_turn_matches_rotate(previous_orientation, current_orientation):
    plane = _patterned_plane(13)
    reprojected = reproject_egocentric_plane(
        plane,
        (20, 20),
        previous_orientation,
        (20, 20),
        current_orientation,
    )
    delta = (current_orientation - previous_orientation) % 360.0
    rotated = rotate_egocentric_plane(plane, delta)
    torch.testing.assert_close(reprojected, rotated, atol=0.0, rtol=0.0)


@pytest.mark.unit
@pytest.mark.parametrize("previous_orientation, current_orientation", [(0.0, 90.0), (90.0, 180.0), (270.0, 0.0)])
def test_cardinal_right_angle_pure_turn_matches_scalar_world_cell_maps(
    previous_orientation, current_orientation
):
    plane = _patterned_plane(13)
    reprojected = reproject_egocentric_plane(
        plane,
        (20, 20),
        previous_orientation,
        (20, 20),
        current_orientation,
    )
    scalar = _scalar_world_cell_reproject(
        plane,
        (20, 20),
        previous_orientation,
        (20, 20),
        current_orientation,
    )
    torch.testing.assert_close(reprojected, scalar, atol=0.0, rtol=0.0)


@pytest.mark.unit
def test_non_cardinal_right_angle_turn_keeps_split_known_empty_cells():
    plane = torch.zeros(13, 13)
    plane[10, 0] = 1.0
    aligned = reproject_egocentric_plane(plane, (20, 20), 30.0, (20, 20), 120.0)
    rotated = rotate_egocentric_plane(plane, 90.0)
    assert aligned[12, 9] == pytest.approx(1.0)
    assert aligned[12, 10] == pytest.approx(1.0)
    assert rotated[12, 9] == pytest.approx(0.0)
    assert rotated[12, 10] == pytest.approx(1.0)


@pytest.mark.unit
def test_teleport_beyond_window_and_reach_returns_zero_plane_cheaply():
    radius = 6
    size = 2 * radius + 1
    reach = int(math.ceil(radius * math.sqrt(2.0))) + 1
    jump = size + reach + 1
    plane = torch.ones(size, size)

    with patch("farm.core.observations._build_reproject_maps") as build_maps:
        aligned = reproject_egocentric_plane(plane, (0, 0), 0.0, (jump, 0), 0.0)
        huge = reproject_egocentric_plane(plane, (0, 0), 45.0, (0, 5000), 45.0)
        build_maps.assert_not_called()
    assert torch.count_nonzero(aligned) == 0
    assert torch.count_nonzero(huge) == 0


@pytest.mark.unit
@pytest.mark.parametrize("storage_mode", STORAGE_MODES)
@pytest.mark.parametrize("delta", [(0, 1), (1, 0), (1, 1), (-1, 2)])
def test_move_shifts_known_empty_and_decays(storage_mode, delta):
    dy, dx = delta
    config = ObservationConfig(R=3, fov_radius=3, storage_mode=storage_mode, gamma_known=0.98)
    observation = AgentObservation(config)
    world = _empty_world()
    start = (10, 10)
    first = _observe(observation, world, start).clone()
    known_idx = _known_empty_index(observation)
    marked = first[known_idx] > 0.5
    assert bool(marked.any())

    moved = (start[0] + dy, start[1] + dx)
    second = _observe(observation, world, moved).clone()
    expected = shift_egocentric_plane(first[known_idx], dy, dx) * config.gamma_known
    currently_visible_empty = second[_visibility_index(observation)] > 0.5
    expected[currently_visible_empty] = 1.0
    torch.testing.assert_close(second[known_idx], expected)


@pytest.mark.unit
@pytest.mark.parametrize("storage_mode", STORAGE_MODES)
def test_memory_outside_visibility_disk_survives_in_window_corners(storage_mode):
    config = ObservationConfig(R=3, fov_radius=3, storage_mode=storage_mode, gamma_known=0.98)
    observation = AgentObservation(config)
    world = _empty_world()
    first = _observe(observation, world, (10, 10)).clone()
    known_idx = _known_empty_index(observation)
    vis_idx = _visibility_index(observation)

    # Offset (2, 2) is inside the radius-3 disk. After a (-1, -1) move it sits
    # at local offset (3, 3), which is outside the disk but still inside the window.
    assert first[vis_idx, 5, 5] == pytest.approx(1.0)
    assert first[known_idx, 5, 5] == pytest.approx(1.0)

    second = _observe(observation, world, (9, 9)).clone()
    assert second[vis_idx, 6, 6] == pytest.approx(0.0)
    assert second[known_idx, 6, 6] == pytest.approx(config.gamma_known)
    # Newly exposed opposite corner is outside the previous window and outside
    # the visibility disk, so it stays zero-filled.
    assert second[vis_idx, 0, 0] == pytest.approx(0.0)
    assert second[known_idx, 0, 0] == pytest.approx(0.0)


@pytest.mark.unit
@pytest.mark.parametrize("storage_mode", STORAGE_MODES)
def test_newly_exposed_border_is_zero_filled_when_not_visible(storage_mode):
    config = ObservationConfig(R=3, fov_radius=2, storage_mode=storage_mode, gamma_known=0.98)
    observation = AgentObservation(config)
    world = _empty_world()
    _observe(observation, world, (10, 10))
    second = _observe(observation, world, (10, 11)).clone()
    known = second[_known_empty_index(observation)]
    visible = second[_visibility_index(observation)]
    # Agent moved +x, so the right border is newly exposed. With fov_radius=2 the
    # right edge of the 7x7 window is outside the visibility disk.
    assert visible[3, 6] == pytest.approx(0.0)
    assert known[3, 6] == pytest.approx(0.0)


@pytest.mark.unit
@pytest.mark.parametrize("storage_mode", STORAGE_MODES)
@pytest.mark.parametrize("delta", [(7, 0), (0, 7), (8, -9)])
def test_large_move_clears_prior_known_empty(storage_mode, delta):
    dy, dx = delta
    config = ObservationConfig(R=3, fov_radius=3, storage_mode=storage_mode, gamma_known=0.98)
    observation = AgentObservation(config)
    world = _empty_world(size=40)
    _observe(observation, world, (20, 20))
    second = _observe(observation, world, (20 + dy, 20 + dx))
    known = second[_known_empty_index(observation)]
    visible = second[_visibility_index(observation)]
    memory_outside_view = (known > 0) & (visible <= 0.5)
    assert torch.count_nonzero(memory_outside_view) == 0
    assert known[3, 3] == pytest.approx(1.0)


@pytest.mark.unit
@pytest.mark.parametrize("storage_mode", STORAGE_MODES)
def test_stationary_agent_keeps_existing_decay(storage_mode):
    config = ObservationConfig(R=3, fov_radius=3, storage_mode=storage_mode, gamma_known=0.98)
    observation = AgentObservation(config)
    empty = _empty_world()
    _observe(observation, empty, (10, 10))
    occupied = _empty_world()
    occupied["RESOURCES"][10, 10] = 1.0
    second = _observe(observation, occupied, (10, 10))
    assert second[_known_empty_index(observation), 3, 3] == pytest.approx(config.gamma_known)


@pytest.mark.unit
def test_hybrid_sparse_known_empty_shifts_like_dense():
    sparse_config = ObservationConfig(
        R=3,
        fov_radius=1,
        storage_mode=StorageMode.HYBRID,
        gamma_known=0.98,
        grid_sparsify_enabled=True,
        grid_sparsify_threshold=0.5,
    )
    dense_config = ObservationConfig(
        R=3,
        fov_radius=1,
        storage_mode=StorageMode.DENSE,
        gamma_known=0.98,
    )
    world = _empty_world()
    sparse_obs = AgentObservation(sparse_config)
    dense_obs = AgentObservation(dense_config)
    _observe(sparse_obs, world, (10, 10))
    _observe(dense_obs, world, (10, 10))
    known_idx = _known_empty_index(sparse_obs)
    assert known_idx in sparse_obs.sparse_channels

    sparse_second = _observe(sparse_obs, world, (10, 11))
    dense_second = _observe(dense_obs, world, (10, 11))
    torch.testing.assert_close(
        sparse_second[known_idx],
        dense_second[_known_empty_index(dense_obs)],
    )


@pytest.mark.unit
def test_disabled_known_empty_is_a_noop():
    registry = build_channel_registry(["SELF_HP", "RESOURCES", "VISIBILITY"])
    observation = AgentObservation(ObservationConfig(R=3, fov_radius=3), registry)
    world = _empty_world()
    _observe(observation, world, (10, 10))
    tensor = _observe(observation, world, (10, 11))
    assert tensor.shape[0] == 3
    with pytest.raises(KeyError):
        observation.registry.get_index("KNOWN_EMPTY")


@pytest.mark.unit
def test_reset_clears_known_empty_pose_and_memory():
    observation = AgentObservation(ObservationConfig(R=3, fov_radius=3))
    world = _empty_world()
    _observe(observation, world, (10, 10))
    observation.reset()
    assert observation._previous_world_pos is None
    assert torch.count_nonzero(observation.tensor()[Channel.KNOWN_EMPTY]) == 0

    # After reset the next tick is treated as the first observation, so a move
    # from a stale pose cannot shift leftover memory.
    second = _observe(observation, world, (10, 12))
    known = second[Channel.KNOWN_EMPTY]
    visible = second[Channel.VISIBILITY]
    memory_outside_view = (known > 0) & (visible <= 0.5)
    assert torch.count_nonzero(memory_outside_view) == 0


@pytest.mark.unit
def test_in_place_turn_does_not_corrupt_known_empty_memory():
    config = ObservationConfig(R=3, fov_radius=3, gamma_known=0.98)
    observation = AgentObservation(config)
    world = _empty_world()
    first = _observe(observation, world, (10, 10), orientation=0.0).clone()
    turned = _observe(observation, world, (10, 10), orientation=90.0).clone()
    expected = reproject_egocentric_plane(
        first[Channel.KNOWN_EMPTY],
        (10, 10),
        0.0,
        (10, 10),
        90.0,
    ) * config.gamma_known
    currently_visible_empty = turned[Channel.VISIBILITY] > 0.5
    expected[currently_visible_empty] = 1.0
    torch.testing.assert_close(turned[Channel.KNOWN_EMPTY], expected)
    # Remembered cells must survive the turn instead of being overwritten by a
    # shared rot90 view.
    assert first[Channel.KNOWN_EMPTY, 3, 3] == pytest.approx(1.0)
    assert turned[Channel.KNOWN_EMPTY].max() == pytest.approx(1.0)


@pytest.mark.unit
def test_diagonal_orientation_keeps_known_empty_aligned_with_world_cells():
    config = ObservationConfig(R=3, fov_radius=3, gamma_known=0.98)
    observation = AgentObservation(config)
    world = _empty_world()
    first = _observe(observation, world, (10, 10), orientation=45.0).clone()
    assert world_cell_to_local_index(10, 12, (10, 10), 45.0, 3) == (2, 4)
    assert world_cell_to_local_index(10, 12, (10, 11), 45.0, 3) == (2, 4)

    second = _observe(observation, world, (10, 11), orientation=45.0).clone()
    expected = reproject_egocentric_plane(
        first[Channel.KNOWN_EMPTY],
        (10, 10),
        45.0,
        (10, 11),
        45.0,
    ) * config.gamma_known
    currently_visible_empty = second[Channel.VISIBILITY] > 0.5
    expected[currently_visible_empty] = 1.0
    torch.testing.assert_close(second[Channel.KNOWN_EMPTY], expected)
    # The world cell stays at local (2, 4) after the +x step, so decayed memory
    # remains there unless the cell is visible again.
    if second[Channel.VISIBILITY, 2, 4] <= 0.5:
        assert second[Channel.KNOWN_EMPTY, 2, 4] == pytest.approx(
            first[Channel.KNOWN_EMPTY, 2, 4] * config.gamma_known
        )


@pytest.mark.unit
def test_diagonal_reprojection_keeps_unmapped_local_memory():
    plane = torch.zeros(7, 7)
    plane[0, 1] = 1.0
    aligned = reproject_egocentric_plane(plane, (10, 10), 45.0, (10, 11), 45.0)
    assert float(aligned.max()) == pytest.approx(1.0)
    assert int(torch.count_nonzero(aligned)) == 1


@pytest.mark.unit
def test_reprojection_matches_python_handler_rounding_at_thirty_degrees():
    radius = 6
    plane = torch.zeros(13, 13)
    previous = world_cell_to_local_index(13, 20, (20, 20), 30.0, radius)
    current = world_cell_to_local_index(13, 20, (20, 21), 30.0, radius)
    assert previous is not None
    plane[previous] = 1.0
    aligned = reproject_egocentric_plane(plane, (20, 20), 30.0, (20, 21), 30.0)
    if current is None:
        assert float(aligned.max()) == pytest.approx(0.0)
    else:
        assert aligned[current] == pytest.approx(1.0)


@pytest.mark.unit
def test_failed_perceive_records_pose_before_retry_shift():
    config = ObservationConfig(R=3, fov_radius=3, gamma_known=0.98)
    observation = AgentObservation(config)
    world = _empty_world()
    first = _observe(observation, world, (10, 10)).clone()

    def _boom():
        raise RuntimeError("perception failed after alignment")

    observation.decay_dynamics = _boom
    with pytest.raises(RuntimeError, match="perception failed after alignment"):
        _observe(observation, world, (10, 11))
    assert observation._previous_world_pos == (10, 11)

    del observation.decay_dynamics
    second = _observe(observation, world, (10, 11)).clone()
    expected = shift_egocentric_plane(first[Channel.KNOWN_EMPTY], dy=0, dx=1) * config.gamma_known
    currently_visible_empty = second[Channel.VISIBILITY] > 0.5
    expected[currently_visible_empty] = 1.0
    torch.testing.assert_close(second[Channel.KNOWN_EMPTY], expected)


@pytest.mark.unit
def test_orientation_rotates_shift_into_local_frame():
    config = ObservationConfig(R=3, fov_radius=3, gamma_known=0.98)
    observation = AgentObservation(config)
    world = _empty_world()
    first = _observe(observation, world, (10, 10), orientation=90.0).clone()
    # Facing east: world +x is local "up" (negative y).
    second = _observe(observation, world, (10, 11), orientation=90.0).clone()
    expected = shift_egocentric_plane(first[Channel.KNOWN_EMPTY], dy=-1, dx=0) * config.gamma_known
    currently_visible_empty = second[Channel.VISIBILITY] > 0.5
    expected[currently_visible_empty] = 1.0
    torch.testing.assert_close(second[Channel.KNOWN_EMPTY], expected)


@pytest.mark.unit
def test_storage_modes_agree_after_move():
    world = _empty_world()
    hybrid = AgentObservation(ObservationConfig(R=3, fov_radius=3, storage_mode=StorageMode.HYBRID))
    dense = AgentObservation(ObservationConfig(R=3, fov_radius=3, storage_mode=StorageMode.DENSE))
    _observe(hybrid, world, (8, 8))
    _observe(dense, world, (8, 8))
    hybrid_tensor = _observe(hybrid, world, (9, 10))
    dense_tensor = _observe(dense, world, (9, 10))
    torch.testing.assert_close(
        hybrid_tensor[Channel.KNOWN_EMPTY],
        dense_tensor[Channel.KNOWN_EMPTY],
    )


def _learning_env(*, db_path: str | None = ":memory:") -> tuple[Environment, object]:
    config = SimulationConfig(
        environment=EnvironmentConfig(width=16, height=16),
        population=PopulationConfig(system_agents=0, independent_agents=0, control_agents=0),
        resources=ResourceConfig(initial_resources=0, max_resource_amount=10),
        max_steps=4,
        seed=11,
    )
    config.observation = ObservationConfig(R=3, fov_radius=3)
    env = Environment(
        width=16,
        height=16,
        resource_distribution={"amount": 0},
        config=config,
        db_path=db_path,
        seed=11,
    )
    services = AgentServices(
        spatial_service=env.spatial_service,
        time_service=getattr(env, "time_service", None),
        metrics_service=getattr(env, "metrics_service", None),
        logging_service=getattr(env, "logging_service", None),
        validation_service=getattr(env, "validation_service", None),
        lifecycle_service=getattr(env, "lifecycle_service", None),
    )
    agent = AgentFactory(services).create_learning_agent(
        "mover",
        (8.0, 8.0),
        initial_resources=8.0,
        config=AgentComponentConfig.from_simulation_config(env.config),
        environment=env,
    )
    env.add_agent(agent)
    env.spatial_index.set_references(list(env._agent_objects.values()), env.resources)
    env.spatial_index.update()
    return env, agent


@pytest.mark.unit
def test_live_agent_move_leaves_decayed_known_empty_outside_visibility():
    env, agent = _learning_env()
    try:
        perception = agent.get_component("perception")
        first = perception.get_observation_tensor()
        registry = env.channel_registry
        known_idx = registry.get_index("KNOWN_EMPTY")
        vis_idx = registry.get_index("VISIBILITY")
        assert first[known_idx, 3, 3] == pytest.approx(1.0)

        agent.position = (9.0, 9.0)
        env.spatial_index.update()
        second = perception.get_observation_tensor()
        visible = second[vis_idx] > 0.5
        known = second[known_idx]
        outside = (~visible) & (known > 0)
        assert bool(outside.any())
        decayed = known[outside]
        assert torch.all(decayed < 1.0)
        assert torch.all(decayed > 0.0)
        # A corner of the square window is outside the Euclidean disk.
        disk = make_disk_mask(7, 3)
        assert disk[0, 0] == pytest.approx(0.0)
    finally:
        env.cleanup()


@pytest.mark.unit
def test_environment_reset_clears_perception_known_empty_pose():
    env, agent = _learning_env()
    try:
        perception = agent.get_component("perception")
        perception.get_observation_tensor()
        agent.position = (9.0, 8.0)
        perception.get_observation_tensor()
        assert perception.agent_observation._previous_world_pos is not None
        agent._create_observation()
        assert agent._obs_cache_valid
        env.reset()
        assert perception.agent_observation._previous_world_pos is None
        assert torch.count_nonzero(
            perception.agent_observation.tensor()[env.channel_registry.get_index("KNOWN_EMPTY")]
        ) == 0
        assert agent._obs_cache_valid is False
        assert perception._spatial_cache["resources"] is None
        assert perception._spatial_cache["agents"] is None
    finally:
        env.cleanup()


@pytest.mark.unit
def test_environment_reset_with_replaced_agents_clears_perception_pose():
    env, agent = _learning_env(db_path=None)
    try:
        perception = agent.get_component("perception")
        perception.get_observation_tensor()
        agent.position = (9.0, 8.0)
        perception.get_observation_tensor()
        assert perception.agent_observation._previous_world_pos is not None
        env.reset(options={"agents": [agent]})
        assert perception.agent_observation._previous_world_pos is None
        assert torch.count_nonzero(
            perception.agent_observation.tensor()[env.channel_registry.get_index("KNOWN_EMPTY")]
        ) == 0
    finally:
        env.cleanup()
