"""End-to-end resume equivalence for intrinsic-evolution checkpoints."""

from __future__ import annotations

import json
import random
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from farm.config import SimulationConfig
from farm.core.decision.algorithms.rl_base import PrioritizedReplayBuffer
from farm.core.decision.decision import TIANSHOU_AVAILABLE
from farm.runners.gene_trajectory_logger import GeneTrajectoryLogger
from farm.runners.intrinsic_evolution_checkpoint import (
    build_checkpoint_payload,
    load_checkpoint_payload,
    restore_environment_from_checkpoint,
)
from farm.runners import intrinsic_evolution_experiment as experiment_module
from farm.runners.intrinsic_evolution_experiment import (
    InitialConditionsConfig,
    IntrinsicEvolutionExperiment,
    IntrinsicEvolutionExperimentConfig,
    IntrinsicEvolutionPolicy,
)

N_STEPS = 64
CHECKPOINT_STEP = 32
SEED = 42

requires_tianshou = pytest.mark.skipif(not TIANSHOU_AVAILABLE, reason="Tianshou required for live DQN modules")


def _testing_config() -> SimulationConfig:
    config = SimulationConfig.from_centralized_config(environment="testing")
    config.debug = False
    config.verbose_logging = False
    config.max_steps = max(int(getattr(config, "max_steps", 0) or 0), N_STEPS + 5)
    return config


def _experiment_config(
    output_dir: str,
    *,
    num_steps: int,
    resume: bool = False,
    checkpoint_interval: int = CHECKPOINT_STEP,
    control_arm: str | None = None,
) -> IntrinsicEvolutionExperimentConfig:
    return IntrinsicEvolutionExperimentConfig(
        num_steps=num_steps,
        snapshot_interval=num_steps,
        checkpoint_interval=checkpoint_interval,
        seed=SEED,
        output_dir=output_dir,
        resume=resume,
        initial_conditions=InitialConditionsConfig(profile="legacy"),
        control_arm=control_arm,
    )


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _agent_audit_snapshot(agent) -> dict:
    algorithm = agent.behavior.decision_module.algorithm
    observation = agent.get_component("perception").agent_observation
    known_idx = observation.registry.get_index("KNOWN_EMPTY")
    observation._sync_channel_plane(known_idx)
    buffer = algorithm.replay_buffer
    policy = algorithm.policy
    optimizer_nonempty = False
    for optimizer in algorithm._get_policy_optimizers().values():
        if optimizer.state_dict().get("state"):
            optimizer_nonempty = True
            break
    target = None
    if hasattr(policy, "model_old"):
        target = {key: value.detach().cpu().clone() for key, value in policy.model_old.state_dict().items()}
    weights = {key: value.detach().cpu().clone() for key, value in policy.state_dict().items()}
    packed_states = []
    for index in range(len(buffer)):
        packed_states.append(np.array(buffer.buffer[index]["state"], copy=True))
    return {
        "position": tuple(agent.position),
        "resources": float(agent.resource_level),
        "health": float(agent.current_health),
        "generation": int(agent.generation),
        "genome_id": agent.genome_id,
        "parent_ids": list(getattr(agent, "parent_ids", []) or []),
        "age": int(agent.state.age),
        "birth_time": int(agent.birth_time),
        "total_reward": float(agent.total_reward),
        "orientation": float(agent.state.orientation),
        "is_defending": bool(agent.is_defending),
        "defense_timer": int(agent.defense_timer),
        "last_action_name": agent.last_action_name,
        "epsilon": float(algorithm.epsilon),
        "step_count": int(algorithm.step_count),
        "last_train_step_count": algorithm._last_train_step_count,
        "last_failed_train_step_count": algorithm._last_failed_train_step_count,
        "buffer_len": len(buffer),
        "buffer_pos": int(buffer.position),
        "beta": float(buffer.beta),
        "beta_step_count": int(buffer._beta_step_count),
        "priorities": buffer.priorities[: len(buffer)].copy(),
        "target_iter": int(getattr(policy, "_iter", 0)),
        "optimizer_nonempty": optimizer_nonempty,
        "known_empty": observation.dense_cache[known_idx].detach().cpu().numpy().copy(),
        "obs_pose": observation._previous_world_pos,
        "obs_orientation": float(observation._previous_orientation or 0.0),
        "weights": weights,
        "target": target,
        "replay_states": packed_states,
        "last_observation": None
        if agent._last_observation is None
        else agent._last_observation.detach().cpu().numpy().copy(),
    }


def _assert_agent_snapshots_equal(live: dict, restored: dict) -> None:
    scalar_keys = [
        "position",
        "resources",
        "health",
        "generation",
        "genome_id",
        "parent_ids",
        "age",
        "birth_time",
        "total_reward",
        "orientation",
        "is_defending",
        "defense_timer",
        "last_action_name",
        "epsilon",
        "step_count",
        "last_train_step_count",
        "last_failed_train_step_count",
        "buffer_len",
        "buffer_pos",
        "beta",
        "beta_step_count",
        "target_iter",
        "optimizer_nonempty",
        "obs_pose",
        "obs_orientation",
    ]
    for key in scalar_keys:
        assert live[key] == restored[key], f"{key}: live={live[key]!r} restored={restored[key]!r}"
    np.testing.assert_array_equal(live["priorities"], restored["priorities"])
    np.testing.assert_array_equal(live["known_empty"], restored["known_empty"])
    if live["last_observation"] is None:
        assert restored["last_observation"] is None
    else:
        np.testing.assert_array_equal(live["last_observation"], restored["last_observation"])
    for key, tensor in live["weights"].items():
        assert torch.equal(tensor, restored["weights"][key])
    if live["target"] is not None:
        for key, tensor in live["target"].items():
            assert torch.equal(tensor, restored["target"][key])
    assert len(live["replay_states"]) == len(restored["replay_states"])
    for left, right in zip(live["replay_states"], restored["replay_states"]):
        np.testing.assert_array_equal(left, right)


def test_prioritized_wrapped_ring_round_trip_samples_same_indices_and_weights():
    buffer = PrioritizedReplayBuffer(max_size=4, replay_strategy="prioritized")
    observations = [np.full((2, 3, 3), float(i), dtype=np.float32) for i in range(6)]
    for index in range(5):
        buffer.append(observations[index], index % 3, float(index), observations[index + 1], False)
    assert len(buffer) == buffer.max_size
    assert buffer.position != 0
    buffer.update_priorities(np.arange(4), np.array([0.2, 1.5, 0.7, 2.0], dtype=np.float64))

    restored = PrioritizedReplayBuffer(max_size=4, replay_strategy="prioritized")
    restored.load_ring_state(buffer.export_ring_state())
    assert len(restored) == len(buffer)
    assert restored.position == buffer.position

    np.random.seed(123)
    original_batch = buffer.sample(3)
    np.random.seed(123)
    restored_batch = restored.sample(3)
    np.testing.assert_array_equal(original_batch["indices"], restored_batch["indices"])
    np.testing.assert_array_equal(original_batch["is_weights"], restored_batch["is_weights"])


def test_packed_ring_round_trip_preserves_cursor_and_aliases():
    buffer = PrioritizedReplayBuffer(max_size=4, replay_strategy="uniform")
    observations = [np.full((2, 3, 3), float(i), dtype=np.float32) for i in range(6)]
    for index in range(5):
        buffer.append(observations[index], index % 3, float(index), observations[index + 1], False)
    exported = buffer.export_ring_state()
    restored = PrioritizedReplayBuffer(max_size=4, replay_strategy="uniform")
    restored.load_ring_state(exported)
    assert len(restored) == len(buffer)
    assert restored.position == buffer.position
    np.testing.assert_array_equal(restored.priorities[: len(buffer)], buffer.priorities[: len(buffer)])
    for index in range(len(buffer)):
        np.testing.assert_array_equal(restored.buffer[index]["state"], buffer.buffer[index]["state"])
        np.testing.assert_array_equal(restored.buffer[index]["next_state"], buffer.buffer[index]["next_state"])
        assert bool(restored._next_aliased[index]) == bool(buffer._next_aliased[index])


@requires_tianshou
@pytest.mark.ml
def test_resume_restore_matches_live_checkpoint_state(tmp_path):
    live_holder: dict = {}

    def capturing_build(**kwargs):
        payload = build_checkpoint_payload(**kwargs)
        environment = kwargs["environment"]
        live_holder["agents"] = {
            agent.agent_id: _agent_audit_snapshot(agent) for agent in environment.alive_agent_objects
        }
        live_holder["time"] = int(environment.time)
        live_holder["identity"] = (
            environment.identity._agent_counter,
            environment.identity._resource_counter,
            dict(environment.identity._genome_id_registry),
        )
        live_holder["metrics"] = environment.metrics_tracker.get_cumulative_metrics()
        live_holder["resource_manager"] = (
            environment.resource_manager.next_resource_id,
            environment.resource_manager.regeneration_step,
            environment.resource_manager.total_resources_consumed,
            environment.resource_manager.total_resources_regenerated,
        )
        live_holder["trained"] = any(
            snapshot["last_train_step_count"] is not None for snapshot in live_holder["agents"].values()
        )
        return payload

    config = _testing_config()
    with patch(
        "farm.runners.intrinsic_evolution_experiment.build_checkpoint_payload",
        capturing_build,
    ), patch("farm.runners.intrinsic_evolution_experiment.clear_checkpoint", lambda *_: None):
        IntrinsicEvolutionExperiment(
            config,
            _experiment_config(str(tmp_path), num_steps=CHECKPOINT_STEP),
        ).run()

    assert live_holder["trained"], "checkpoint step must be late enough for DQN training updates"
    payload = load_checkpoint_payload(str(tmp_path))
    assert payload is not None
    restored = restore_environment_from_checkpoint(
        payload,
        config=config,
        path=str(tmp_path),
        policy=IntrinsicEvolutionPolicy(),
        policy_rng=random.Random(0),
    )
    assert int(restored.time) == live_holder["time"]
    assert (
        restored.identity._agent_counter,
        restored.identity._resource_counter,
        dict(restored.identity._genome_id_registry),
    ) == live_holder["identity"]
    assert restored.metrics_tracker.get_cumulative_metrics() == live_holder["metrics"]
    assert (
        restored.resource_manager.next_resource_id,
        restored.resource_manager.regeneration_step,
        restored.resource_manager.total_resources_consumed,
        restored.resource_manager.total_resources_regenerated,
    ) == live_holder["resource_manager"]
    restored_agents = {agent.agent_id: _agent_audit_snapshot(agent) for agent in restored.alive_agent_objects}
    assert set(restored_agents) == set(live_holder["agents"])
    for agent_id, live in live_holder["agents"].items():
        _assert_agent_snapshots_equal(live, restored_agents[agent_id])
    model_state = payload["agents"][0]["model_state"]
    assert "optimizer_state" in model_state
    assert model_state["replay_buffer_state"]["format"] == "packed_ring_v1"
    packed_entry = model_state["replay_buffer_state"]["entries"][0]
    assert not isinstance(packed_entry["state"], np.ndarray)


@requires_tianshou
@pytest.mark.ml
def test_uninterrupted_and_resumed_runs_match(tmp_path):
    config = _testing_config()
    uninterrupted_dir = tmp_path / "uninterrupted"
    resumed_dir = tmp_path / "resumed"
    uninterrupted_dir.mkdir()
    resumed_dir.mkdir()

    uninterrupted = IntrinsicEvolutionExperiment(
        config,
        _experiment_config(str(uninterrupted_dir), num_steps=N_STEPS),
    ).run()

    from farm.runners import intrinsic_evolution_experiment as experiment_module

    real_run_simulation = experiment_module.run_simulation

    def stop_after_checkpoint(*args, **kwargs):
        original_on_step_end = kwargs.get("on_step_end")

        def _on_step_end(environment, step):
            if original_on_step_end is not None:
                original_on_step_end(environment, step)
            if step + 1 >= CHECKPOINT_STEP:
                raise KeyboardInterrupt("checkpoint-and-stop for resume equivalence")

        kwargs["on_step_end"] = _on_step_end
        return real_run_simulation(*args, **kwargs)

    with patch.object(experiment_module, "run_simulation", stop_after_checkpoint):
        with pytest.raises(KeyboardInterrupt):
            IntrinsicEvolutionExperiment(
                config,
                _experiment_config(str(resumed_dir), num_steps=N_STEPS),
            ).run()
    resumed = IntrinsicEvolutionExperiment(
        config,
        _experiment_config(str(resumed_dir), num_steps=N_STEPS, resume=True),
    ).run()

    assert uninterrupted.final_population == resumed.final_population
    assert uninterrupted.num_steps_completed == resumed.num_steps_completed
    assert uninterrupted.final_gene_statistics == resumed.final_gene_statistics

    uninterrupted_rows = _read_jsonl(uninterrupted_dir / GeneTrajectoryLogger.TRAJECTORY_FILENAME)
    resumed_rows = _read_jsonl(resumed_dir / GeneTrajectoryLogger.TRAJECTORY_FILENAME)
    assert uninterrupted_rows == resumed_rows
    assert any(
        row.get("step", 0) >= CHECKPOINT_STEP for row in uninterrupted_rows
    ), "trajectory must include post-checkpoint steps"


@requires_tianshou
@pytest.mark.ml
def test_uninterrupted_and_resumed_random_control_arm_runs_match(tmp_path):
    config = _testing_config()
    uninterrupted_dir = tmp_path / "uninterrupted"
    resumed_dir = tmp_path / "resumed"
    uninterrupted_dir.mkdir()
    resumed_dir.mkdir()

    uninterrupted = IntrinsicEvolutionExperiment(
        config,
        _experiment_config(str(uninterrupted_dir), num_steps=N_STEPS, control_arm="random"),
    ).run()

    real_run_simulation = experiment_module.run_simulation

    def stop_after_checkpoint(*args, **kwargs):
        original_on_step_end = kwargs.get("on_step_end")

        def _on_step_end(environment, step):
            if original_on_step_end is not None:
                original_on_step_end(environment, step)
            if step + 1 >= CHECKPOINT_STEP:
                raise KeyboardInterrupt("checkpoint-and-stop for resume equivalence")

        kwargs["on_step_end"] = _on_step_end
        return real_run_simulation(*args, **kwargs)

    with patch.object(experiment_module, "run_simulation", stop_after_checkpoint):
        with pytest.raises(KeyboardInterrupt):
            IntrinsicEvolutionExperiment(
                config,
                _experiment_config(str(resumed_dir), num_steps=N_STEPS, control_arm="random"),
            ).run()

    interrupted_payload = load_checkpoint_payload(str(resumed_dir))
    assert interrupted_payload is not None
    assert interrupted_payload["agents"]
    assert all(agent.get("control_arm_rng_state") is not None for agent in interrupted_payload["agents"])

    resumed = IntrinsicEvolutionExperiment(
        config,
        _experiment_config(str(resumed_dir), num_steps=N_STEPS, resume=True, control_arm="random"),
    ).run()

    assert uninterrupted.final_population == resumed.final_population
    assert uninterrupted.num_steps_completed == resumed.num_steps_completed
    assert uninterrupted.final_gene_statistics == resumed.final_gene_statistics

    uninterrupted_rows = _read_jsonl(uninterrupted_dir / GeneTrajectoryLogger.TRAJECTORY_FILENAME)
    resumed_rows = _read_jsonl(resumed_dir / GeneTrajectoryLogger.TRAJECTORY_FILENAME)
    assert uninterrupted_rows == resumed_rows
    assert any(
        row.get("step", 0) >= CHECKPOINT_STEP for row in uninterrupted_rows
    ), "trajectory must include post-checkpoint steps"


@requires_tianshou
@pytest.mark.ml
def test_legacy_checkpoint_without_new_keys_still_restores(tmp_path):
    config = _testing_config()
    with patch("farm.runners.intrinsic_evolution_experiment.clear_checkpoint", lambda *_: None):
        IntrinsicEvolutionExperiment(
            config,
            _experiment_config(str(tmp_path), num_steps=8, checkpoint_interval=8),
        ).run()
    payload = load_checkpoint_payload(str(tmp_path))
    assert payload is not None
    for key in (
        "identity_state",
        "metrics_state",
        "resource_manager_state",
        "temporal_grids",
        "learning_rr_cursor",
    ):
        payload.pop(key, None)
    for agent in payload["agents"]:
        for key in (
            "age",
            "birth_time",
            "total_reward",
            "orientation",
            "is_defending",
            "defense_timer",
            "step_number",
            "last_action_name",
            "last_observation",
            "observation_memory",
            "action_weights",
            "starvation_counter",
        ):
            agent.pop(key, None)
        model_state = agent.get("model_state") or {}
        model_state.pop("optimizer_state", None)
        model_state.pop("replay_buffer_state", None)
        model_state.pop("target_update_iter", None)
        agent["model_state"] = model_state

    restored = restore_environment_from_checkpoint(
        payload,
        config=config,
        path=str(tmp_path),
        policy=IntrinsicEvolutionPolicy(),
        policy_rng=random.Random(0),
    )
    assert len(restored.alive_agent_objects) == len(payload["agents"])
    algorithm = restored.alive_agent_objects[0].behavior.decision_module.algorithm
    assert len(algorithm.replay_buffer) == 0
    assert algorithm.epsilon == pytest.approx(
        payload["agents"][0]["model_state"]["plasticity_state"]["epsilon"]
    )


@requires_tianshou
@pytest.mark.ml
def test_restore_logs_warning_for_wrong_temporal_grid_shape(tmp_path):
    config = _testing_config()
    with patch("farm.runners.intrinsic_evolution_experiment.clear_checkpoint", lambda *_: None):
        IntrinsicEvolutionExperiment(
            config,
            _experiment_config(str(tmp_path), num_steps=8, checkpoint_interval=8),
        ).run()
    payload = load_checkpoint_payload(str(tmp_path))
    assert payload is not None
    grids = payload.get("temporal_grids")
    assert isinstance(grids, dict) and grids
    channel = next(iter(grids))
    grids[channel] = np.zeros((2, 3), dtype=np.float32)

    with patch("farm.runners.intrinsic_evolution_checkpoint.logger") as mock_logger:
        restore_environment_from_checkpoint(
            payload,
            config=config,
            path=str(tmp_path),
            policy=IntrinsicEvolutionPolicy(),
            policy_rng=random.Random(0),
        )

    mock_logger.warning.assert_called()
    assert any(
        call.args and call.args[0] == "checkpoint_restore_temporal_grid_skipped"
        for call in mock_logger.warning.call_args_list
    )
