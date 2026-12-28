"""Mid-run checkpoints for intrinsic-evolution Spot / preemptible runs.

Persists a reconstructible snapshot of evolutionary state so an interrupted
run can continue from the last durable step instead of restarting from
scratch.  Full ``Environment`` pickles are avoided (weakrefs); instead we
store chromosomes, agent vitals, policy weights, optimizer and packed replay
state, observation memory, resources, and RNG bookkeeping.
"""

from __future__ import annotations

import copy
import json
import os
import pickle
import random
import tempfile
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch

from farm.core.channels import (
    BUILTIN_CHANNEL_NAMES,
    ChannelBehavior,
    observation_channel_world_source_usable,
    resolve_observation_channels,
)
from farm.core.hyperparameter_chromosome import HyperparameterChromosome
from farm.core.observations import AgentObservation, ObservationConfig, resolve_observation_config
from farm.core.policy_inheritance import _supports_extended_state
from farm.utils.logging import get_logger

logger = get_logger(__name__)

CHECKPOINT_VERSION = 1
CHECKPOINT_PAYLOAD_FILENAME = "intrinsic_evolution_checkpoint.pkl"
CHECKPOINT_META_FILENAME = "intrinsic_evolution_checkpoint.json"


@dataclass(frozen=True)
class CheckpointMeta:
    """Lightweight marker written beside the pickle payload."""

    version: int
    logical_step: int
    num_steps_configured: int
    total_sim_steps: int
    effective_warmup: int
    status: str = "partial"
    payload_file: str = CHECKPOINT_PAYLOAD_FILENAME

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "logical_step": self.logical_step,
            "num_steps_configured": self.num_steps_configured,
            "total_sim_steps": self.total_sim_steps,
            "effective_warmup": self.effective_warmup,
            "status": self.status,
            "payload_file": self.payload_file,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CheckpointMeta":
        return cls(
            version=int(data.get("version", CHECKPOINT_VERSION)),
            logical_step=int(data["logical_step"]),
            num_steps_configured=int(data["num_steps_configured"]),
            total_sim_steps=int(data["total_sim_steps"]),
            effective_warmup=int(data.get("effective_warmup", 0)),
            status=str(data.get("status", "partial")),
            payload_file=str(data.get("payload_file", CHECKPOINT_PAYLOAD_FILENAME)),
        )


def checkpoint_meta_path(output_dir: str) -> str:
    return os.path.join(output_dir, CHECKPOINT_META_FILENAME)


def checkpoint_payload_path(output_dir: str, meta: Optional[CheckpointMeta] = None) -> str:
    name = meta.payload_file if meta is not None else CHECKPOINT_PAYLOAD_FILENAME
    return os.path.join(output_dir, name)


def read_checkpoint_meta(output_dir: str) -> Optional[CheckpointMeta]:
    path = checkpoint_meta_path(output_dir)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            return CheckpointMeta.from_dict(json.load(handle))
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None


def has_resumable_checkpoint(output_dir: str, num_steps: int) -> bool:
    """True when a partial checkpoint exists with progress below ``num_steps``.

    ``num_steps`` is the post-warmup configured horizon (CLI ``--num-steps``).
    Checkpoint ``logical_step`` counts from simulation start (includes warmup).
    """
    meta = read_checkpoint_meta(output_dir)
    if meta is None or meta.status != "partial":
        return False
    if meta.version != CHECKPOINT_VERSION:
        return False
    if not os.path.isfile(checkpoint_payload_path(output_dir, meta)):
        return False
    post_warmup = max(0, meta.logical_step - meta.effective_warmup)
    return post_warmup < int(num_steps)


def _atomic_write_bytes(path: str, data: bytes) -> None:
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".ckpt_", dir=directory)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _atomic_write_json(path: str, payload: Dict[str, Any]) -> None:
    raw = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    _atomic_write_bytes(path, raw)


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _serialize_resource(resource: Any) -> Dict[str, Any]:
    return {
        "resource_id": getattr(resource, "resource_id", None),
        "position": tuple(resource.position),
        "amount": float(resource.amount),
        "max_amount": float(getattr(resource, "max_amount", resource.amount)),
        "regeneration_rate": float(getattr(resource, "regeneration_rate", 0.1)),
    }


def _export_model_state(algorithm: Any) -> Optional[Dict[str, Any]]:
    getter = getattr(algorithm, "get_model_state", None) if algorithm is not None else None
    if not callable(getter):
        return None
    try:
        # Epsilon decays with experience and P2 children learn at a damped
        # rate, so neither can be rebuilt from the chromosome on resume.
        # Optimizer state is requested when the algorithm supports it; replay
        # is attached separately in packed ring form so checkpoints stay compact.
        if _supports_extended_state(getter):
            model_state = getter(include_plasticity_state=True, include_optimizer_state=True)
        else:
            model_state = getter()
    except Exception as exc:
        logger.warning(
            "checkpoint_model_state_export_failed",
            error=str(exc),
        )
        return None
    if not isinstance(model_state, dict):
        return None
    policy = getattr(algorithm, "policy", None)
    if policy is not None and hasattr(policy, "_iter"):
        model_state["target_update_iter"] = int(policy._iter)
    replay_buffer = getattr(algorithm, "replay_buffer", None)
    exporter = getattr(replay_buffer, "export_ring_state", None)
    if callable(exporter):
        try:
            model_state["replay_buffer_state"] = exporter()
        except Exception as exc:
            logger.warning(
                "checkpoint_replay_export_failed",
                error=str(exc),
            )
    return model_state


def _serialize_observation_memory(agent: Any) -> Optional[Dict[str, Any]]:
    getter = getattr(agent, "get_component", None)
    if not callable(getter):
        return None
    perception = getter("perception")
    observation = getattr(perception, "agent_observation", None) if perception is not None else None
    if not isinstance(observation, AgentObservation):
        return None
    observation._ensure_dense_cache()
    planes: Dict[str, Any] = {}
    enabled = set(getattr(observation.config, "channels", None) or [])
    for name, handler in observation.registry.get_all_handlers().items():
        if handler.behavior != ChannelBehavior.DYNAMIC:
            continue
        if enabled and name not in enabled:
            continue
        try:
            channel_idx = observation.registry.get_index(name)
        except KeyError:
            continue
        observation._sync_channel_plane(channel_idx)
        plane = observation.dense_cache[channel_idx].detach().cpu().numpy().copy()
        planes[name] = plane
    previous_pos = observation._previous_world_pos
    return {
        "planes": planes,
        "previous_world_pos": tuple(previous_pos) if previous_pos is not None else None,
        "previous_orientation": float(observation._previous_orientation or 0.0),
    }


def _serialize_last_observation(agent: Any) -> Optional[Any]:
    last_observation = getattr(agent, "_last_observation", None)
    if last_observation is None:
        return None
    if hasattr(last_observation, "detach"):
        return last_observation.detach().cpu().numpy().copy()
    return last_observation


def _serialize_action_weights(agent: Any) -> Optional[Dict[str, float]]:
    getter = getattr(agent, "get_action_weights", None)
    if not callable(getter):
        return None
    try:
        weights = getter()
    except Exception as exc:
        logger.warning(
            "checkpoint_action_weights_export_failed",
            agent_id=getattr(agent, "agent_id", None),
            error=str(exc),
        )
        return None
    if not isinstance(weights, dict):
        logger.warning(
            "checkpoint_action_weights_export_invalid",
            agent_id=getattr(agent, "agent_id", None),
            value_type=type(weights).__name__,
        )
        return None
    serialized: Dict[str, float] = {}
    for name, value in weights.items():
        try:
            serialized[str(name)] = float(value)
        except (TypeError, ValueError) as exc:
            logger.warning(
                "checkpoint_action_weights_export_failed",
                agent_id=getattr(agent, "agent_id", None),
                action=str(name),
                error=str(exc),
            )
            return None
    return serialized


def _serialize_starvation_counter(agent: Any) -> Optional[int]:
    getter = getattr(agent, "get_component", None)
    if not callable(getter):
        return None
    resource = getter("resource")
    if resource is None or not hasattr(resource, "starvation_counter"):
        return None
    return _as_int(getattr(resource, "starvation_counter", 0))


def _serialize_agent(agent: Any) -> Dict[str, Any]:
    chromosome = getattr(agent, "hyperparameter_chromosome", None)
    chromosome_payload = chromosome.to_dict() if chromosome is not None else None

    model_state = None
    decision_module = getattr(getattr(agent, "behavior", None), "decision_module", None)
    if decision_module is not None:
        algorithm = getattr(decision_module, "algorithm", None)
        model_state = _export_model_state(algorithm)

    resource_comp = getattr(agent, "resource_component", None) or getattr(agent, "resource", None)
    # Prefer public resource level accessors used across AgentCore.
    resources_value = getattr(agent, "resource_level", None)
    if resources_value is None and resource_comp is not None:
        resources_value = getattr(resource_comp, "resource_level", None)
    if resources_value is None:
        resources_value = getattr(agent, "resources", 0.0)

    health_value = getattr(agent, "current_health", None)
    if health_value is None:
        health_value = getattr(agent, "health", None)

    state = getattr(agent, "state", None)
    inner = getattr(state, "_state", None) if state is not None else None
    age_value = getattr(inner, "age", None) if inner is not None else getattr(state, "age", 0)
    orientation_value = (
        getattr(inner, "orientation", None) if inner is not None else getattr(state, "orientation", 0.0)
    )
    step_number_value = (
        getattr(inner, "step_number", None) if inner is not None else getattr(state, "step_number", 0)
    )
    last_action = getattr(agent, "last_action_name", None)
    if not isinstance(last_action, str):
        last_action = None
    return {
        "agent_id": str(agent.agent_id),
        "agent_type": str(getattr(agent, "agent_type", "AgentCore")),
        "position": tuple(agent.position),
        "resources": float(resources_value or 0.0),
        "health": float(health_value) if health_value is not None else None,
        "generation": int(getattr(agent, "generation", 0) or 0),
        "decisions_made": int(getattr(agent, "_decisions_made", 0) or 0),
        "genome_id": getattr(agent, "genome_id", None),
        "parent_ids": list(getattr(agent, "parent_ids", []) or []),
        "alive": bool(getattr(agent, "alive", True)),
        "chromosome": chromosome_payload,
        "model_state": model_state,
        "decision_is_trained": bool(getattr(decision_module, "_is_trained", False))
        if decision_module is not None
        else False,
        "age": _as_int(age_value),
        "birth_time": _as_int(getattr(agent, "birth_time", 0)),
        "total_reward": _as_float(getattr(agent, "total_reward", 0.0)),
        "orientation": _as_float(orientation_value),
        "is_defending": bool(getattr(agent, "is_defending", False))
        if isinstance(getattr(agent, "is_defending", False), bool)
        else False,
        "defense_timer": _as_int(getattr(agent, "defense_timer", 0)),
        "step_number": _as_int(step_number_value),
        "last_action_name": last_action,
        "last_observation": _serialize_last_observation(agent),
        "observation_memory": _serialize_observation_memory(agent),
        "action_weights": _serialize_action_weights(agent),
        "starvation_counter": _serialize_starvation_counter(agent),
        "food_gathered": _as_float(getattr(agent, "food_gathered", 0.0)),
        # ``None`` unless the run's policy tracks birth networks.
        "birth_policy_state": getattr(agent, "birth_policy_state", None),
        # ``None`` unless this agent is on ``control_arm="random"``.
        "control_arm_rng_state": _serialize_control_arm_rng_state(agent),
    }


def _serialize_control_arm_rng_state(agent: Any) -> Optional[Any]:
    """Return the random-arm RNG state, or ``None`` when the agent has none."""
    behavior = getattr(agent, "behavior", None)
    rng = getattr(behavior, "_control_arm_rng", None) if behavior is not None else None
    getter = getattr(rng, "getstate", None)
    if not callable(getter):
        return None
    return getter()


def _capture_rng_states(policy_rng: Optional[random.Random]) -> Dict[str, Any]:
    states: Dict[str, Any] = {
        "python": random.getstate(),
        "policy_rng": policy_rng.getstate() if policy_rng is not None else None,
    }
    try:
        import numpy as np

        states["numpy"] = np.random.get_state()
    except Exception:
        states["numpy"] = None
    try:
        import torch

        states["torch"] = torch.get_rng_state()
        if torch.cuda.is_available():
            states["torch_cuda"] = torch.cuda.get_rng_state_all()
    except Exception:
        states["torch"] = None
        states["torch_cuda"] = None
    return states


def _restore_rng_states(states: Dict[str, Any], policy_rng: Optional[random.Random]) -> None:
    py_state = states.get("python")
    if py_state is not None:
        random.setstate(py_state)
    if policy_rng is not None and states.get("policy_rng") is not None:
        policy_rng.setstate(states["policy_rng"])
    try:
        import numpy as np

        if states.get("numpy") is not None:
            np.random.set_state(states["numpy"])
    except Exception:
        pass
    try:
        import torch

        if states.get("torch") is not None:
            torch.set_rng_state(states["torch"])
        if states.get("torch_cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(states["torch_cuda"])
    except Exception:
        pass


def _serialize_identity(environment: Any) -> Dict[str, Any]:
    identity = getattr(environment, "identity", None)
    if identity is None:
        return {}
    registry = getattr(identity, "_genome_id_registry", {}) or {}
    return {
        "agent_counter": int(getattr(identity, "_agent_counter", 0) or 0),
        "resource_counter": int(getattr(identity, "_resource_counter", 0) or 0),
        "genome_id_registry": {str(key): int(value) for key, value in dict(registry).items()},
    }


def _serialize_metrics(environment: Any) -> Optional[Dict[str, Any]]:
    tracker = getattr(environment, "metrics_tracker", None)
    getter = getattr(tracker, "get_cumulative_metrics", None)
    if not callable(getter):
        return None
    payload = dict(getter())
    payload["previous_total_resources"] = getattr(tracker, "previous_total_resources", 0)
    payload["lineage_diversity"] = float(getattr(tracker, "lineage_diversity", 0.0) or 0.0)
    return payload


def _serialize_resource_manager(environment: Any) -> Optional[Dict[str, Any]]:
    manager = getattr(environment, "resource_manager", None)
    if manager is None:
        return None
    return {
        "next_resource_id": int(getattr(manager, "next_resource_id", 0) or 0),
        "regeneration_step": int(getattr(manager, "regeneration_step", 0) or 0),
        "total_resources_consumed": float(getattr(manager, "total_resources_consumed", 0.0) or 0.0),
        "total_resources_regenerated": float(getattr(manager, "total_resources_regenerated", 0.0) or 0.0),
    }


def _serialize_temporal_grids(environment: Any) -> Optional[Dict[str, Any]]:
    grids = getattr(environment, "temporal_grids", None)
    names = getattr(grids, "channel_names", None)
    getter = getattr(grids, "get", None)
    if not callable(names) or not callable(getter):
        return None
    payload: Dict[str, Any] = {}
    for name in names():
        try:
            payload[str(name)] = getter(name).copy()
        except Exception as exc:
            logger.warning(
                "checkpoint_temporal_grid_export_failed",
                channel=str(name),
                error=str(exc),
            )
            continue
    return payload


def build_checkpoint_payload(
    *,
    environment: Any,
    logical_step: int,
    num_steps_configured: int,
    total_sim_steps: int,
    effective_warmup: int,
    simulation_id: str,
    policy_rng: Optional[random.Random],
    gene_logger_state: Optional[Dict[str, Any]] = None,
    transient_state: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble an in-memory checkpoint dict from the live environment."""
    alive_agents = [a for a in environment.alive_agent_objects if getattr(a, "alive", True)]
    return {
        "version": CHECKPOINT_VERSION,
        "logical_step": int(logical_step),
        "num_steps_configured": int(num_steps_configured),
        "total_sim_steps": int(total_sim_steps),
        "effective_warmup": int(effective_warmup),
        "simulation_id": simulation_id,
        "environment_time": int(getattr(environment, "time", logical_step)),
        "agents": [_serialize_agent(agent) for agent in alive_agents],
        "resources": [_serialize_resource(resource) for resource in list(environment.resources)],
        "rng": _capture_rng_states(policy_rng),
        "gene_logger_state": gene_logger_state or {},
        "transient_state": transient_state or {},
        "inheritance_telemetry": (
            environment.inheritance_telemetry.to_dict()
            if getattr(environment, "inheritance_telemetry", None) is not None
            and hasattr(environment.inheritance_telemetry, "to_dict")
            else None
        ),
        "observation_channels": list(getattr(environment, "resolved_observation_channels", []) or []),
        "identity_state": _serialize_identity(environment),
        "metrics_state": _serialize_metrics(environment),
        "resource_manager_state": _serialize_resource_manager(environment),
        "temporal_grids": _serialize_temporal_grids(environment),
        "learning_rr_cursor": int(getattr(environment, "_learning_rr_cursor", 0) or 0),
    }


def save_checkpoint(output_dir: str, payload: Dict[str, Any]) -> CheckpointMeta:
    """Atomically write checkpoint payload + JSON meta marker."""
    meta = CheckpointMeta(
        version=int(payload.get("version", CHECKPOINT_VERSION)),
        logical_step=int(payload["logical_step"]),
        num_steps_configured=int(payload["num_steps_configured"]),
        total_sim_steps=int(payload["total_sim_steps"]),
        effective_warmup=int(payload.get("effective_warmup", 0)),
    )
    os.makedirs(output_dir, exist_ok=True)
    payload_path = checkpoint_payload_path(output_dir, meta)
    _atomic_write_bytes(payload_path, pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
    _atomic_write_json(checkpoint_meta_path(output_dir), meta.to_dict())
    logger.info(
        "intrinsic_evolution_checkpoint_saved",
        output_dir=output_dir,
        logical_step=meta.logical_step,
        agents=len(payload.get("agents") or []),
    )
    return meta


def load_checkpoint_payload(output_dir: str) -> Optional[Dict[str, Any]]:
    meta = read_checkpoint_meta(output_dir)
    if meta is None:
        return None
    path = checkpoint_payload_path(output_dir, meta)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "rb") as handle:
            payload = pickle.load(handle)
        if int(payload.get("version", -1)) != CHECKPOINT_VERSION:
            return None
        return payload
    except (OSError, pickle.PickleError, TypeError, ValueError, KeyError):
        return None


def clear_checkpoint(output_dir: str) -> None:
    """Remove checkpoint artifacts after a successful full run."""
    meta = read_checkpoint_meta(output_dir)
    paths = [checkpoint_meta_path(output_dir)]
    if meta is not None:
        paths.append(checkpoint_payload_path(output_dir, meta))
    else:
        paths.append(checkpoint_payload_path(output_dir))
    for path in paths:
        try:
            if os.path.isfile(path):
                os.unlink(path)
        except OSError:
            pass


def _restore_agent_bookkeeping(agent: Any, raw_agent: Dict[str, Any]) -> None:
    state = getattr(agent, "state", None)
    inner = getattr(state, "_state", None)
    updates: Dict[str, Any] = {}
    if "birth_time" in raw_agent:
        updates["birth_time"] = int(raw_agent.get("birth_time") or 0)
    if "age" in raw_agent:
        updates["age"] = int(raw_agent.get("age") or 0)
    if "total_reward" in raw_agent:
        updates["total_reward"] = float(raw_agent.get("total_reward") or 0.0)
    if "orientation" in raw_agent:
        updates["orientation"] = float(raw_agent.get("orientation") or 0.0)
    if "step_number" in raw_agent:
        updates["step_number"] = int(raw_agent.get("step_number") or 0)
    if "is_defending" in raw_agent:
        updates["is_defending"] = bool(raw_agent.get("is_defending"))
    if "defense_timer" in raw_agent:
        updates["defense_timer"] = int(raw_agent.get("defense_timer") or 0)
    if updates and inner is not None and hasattr(inner, "model_copy"):
        state._state = inner.model_copy(update=updates)
    if "total_reward" in raw_agent and hasattr(agent, "total_reward"):
        try:
            agent.total_reward = float(raw_agent.get("total_reward") or 0.0)
        except Exception as exc:
            logger.debug(
                "checkpoint_restore_total_reward_skipped",
                agent_id=getattr(agent, "agent_id", None),
                error=str(exc),
                exc_info=True,
            )
    if "is_defending" in raw_agent:
        try:
            agent.is_defending = bool(raw_agent.get("is_defending"))
        except Exception as exc:
            logger.debug(
                "checkpoint_restore_is_defending_skipped",
                agent_id=getattr(agent, "agent_id", None),
                error=str(exc),
                exc_info=True,
            )
    if "defense_timer" in raw_agent:
        try:
            agent.defense_timer = int(raw_agent.get("defense_timer") or 0)
        except Exception as exc:
            logger.debug(
                "checkpoint_restore_defense_timer_skipped",
                agent_id=getattr(agent, "agent_id", None),
                error=str(exc),
                exc_info=True,
            )
    if "last_action_name" in raw_agent:
        agent.last_action_name = raw_agent.get("last_action_name")
    last_observation = raw_agent.get("last_observation")
    if last_observation is not None:
        try:
            tensor = last_observation
            if not torch.is_tensor(tensor):
                tensor = torch.as_tensor(last_observation)
            device = getattr(agent, "device", None)
            if device is not None:
                tensor = tensor.to(device=device)
            agent._last_observation = tensor.clone()
        except Exception:
            agent._last_observation = last_observation


def _restore_action_weights(agent: Any, weights: Optional[Dict[str, Any]]) -> None:
    if not isinstance(weights, dict) or not weights:
        return
    actions = getattr(agent, "actions", None)
    if not actions:
        return
    for action in actions:
        if action.name in weights:
            try:
                action.weight = float(weights[action.name])
            except (TypeError, ValueError) as exc:
                logger.warning(
                    "checkpoint_restore_action_weight_skipped",
                    agent_id=getattr(agent, "agent_id", None),
                    action=action.name,
                    error=str(exc),
                )
                continue


def _restore_starvation_counter(agent: Any, counter: Optional[Any]) -> None:
    if counter is None:
        return
    getter = getattr(agent, "get_component", None)
    if not callable(getter):
        return
    resource = getter("resource")
    if resource is None or not hasattr(resource, "starvation_counter"):
        return
    resource.starvation_counter = _as_int(counter)


def _restore_observation_memory(agent: Any, memory: Optional[Dict[str, Any]]) -> None:
    if not isinstance(memory, dict):
        return
    getter = getattr(agent, "get_component", None)
    if not callable(getter):
        return
    perception = getter("perception")
    observation = getattr(perception, "agent_observation", None) if perception is not None else None
    if not isinstance(observation, AgentObservation):
        return

    observation._ensure_dense_cache()
    planes = memory.get("planes") or {}
    if isinstance(planes, dict):
        for name, plane in planes.items():
            try:
                channel_idx = observation.registry.get_index(str(name))
            except KeyError:
                continue
            tensor = plane if torch.is_tensor(plane) else torch.as_tensor(plane)
            observation._store_dense_plane(channel_idx, tensor)
    previous_pos = memory.get("previous_world_pos")
    observation._previous_world_pos = tuple(previous_pos) if previous_pos is not None else None
    observation._previous_orientation = float(memory.get("previous_orientation") or 0.0)


def _restore_identity(environment: Any, identity_state: Optional[Dict[str, Any]]) -> None:
    if not isinstance(identity_state, dict) or not identity_state:
        return
    identity = getattr(environment, "identity", None)
    if identity is None:
        return
    if identity_state.get("agent_counter") is not None:
        identity._agent_counter = int(identity_state["agent_counter"])
    if identity_state.get("resource_counter") is not None:
        identity._resource_counter = int(identity_state["resource_counter"])
    registry = identity_state.get("genome_id_registry")
    if isinstance(registry, dict) and hasattr(identity, "_genome_id_registry"):
        identity._genome_id_registry = {str(key): int(value) for key, value in registry.items()}


def _restore_metrics(environment: Any, metrics_state: Optional[Dict[str, Any]]) -> None:
    if not isinstance(metrics_state, dict):
        return
    tracker = getattr(environment, "metrics_tracker", None)
    cumulative = getattr(tracker, "cumulative_metrics", None)
    if cumulative is None:
        return
    for field_name in (
        "total_births",
        "total_deaths",
        "total_combat_encounters",
        "total_successful_attacks",
        "total_reproduction_attempts",
        "total_reproduction_successes",
    ):
        if field_name in metrics_state:
            setattr(cumulative, field_name, int(metrics_state[field_name] or 0))
    for field_name in ("total_resources_shared", "total_resource_consumption"):
        if field_name in metrics_state:
            setattr(cumulative, field_name, float(metrics_state[field_name] or 0.0))
    if "previous_total_resources" in metrics_state:
        tracker.previous_total_resources = metrics_state["previous_total_resources"]
    if "lineage_diversity" in metrics_state:
        tracker.lineage_diversity = float(metrics_state["lineage_diversity"] or 0.0)


def _restore_resource_manager(environment: Any, manager_state: Optional[Dict[str, Any]]) -> None:
    if not isinstance(manager_state, dict):
        return
    manager = getattr(environment, "resource_manager", None)
    if manager is None:
        return
    if manager_state.get("next_resource_id") is not None:
        manager.next_resource_id = int(manager_state["next_resource_id"])
    if manager_state.get("regeneration_step") is not None:
        manager.regeneration_step = int(manager_state["regeneration_step"])
    if manager_state.get("total_resources_consumed") is not None:
        manager.total_resources_consumed = float(manager_state["total_resources_consumed"])
    if manager_state.get("total_resources_regenerated") is not None:
        manager.total_resources_regenerated = float(manager_state["total_resources_regenerated"])


def _restore_temporal_grids(environment: Any, grids_state: Optional[Dict[str, Any]]) -> None:
    if not isinstance(grids_state, dict):
        return
    grids = getattr(environment, "temporal_grids", None)
    getter = getattr(grids, "get", None)
    if not callable(getter):
        return
    for name, values in grids_state.items():
        try:
            target = getter(name)
            target[...] = values
        except Exception as exc:
            logger.warning(
                "checkpoint_restore_temporal_grid_skipped",
                channel=str(name),
                error=str(exc),
            )
            continue


def build_agent_from_record(
    raw_agent: Dict[str, Any],
    *,
    factory: Any,
    agent_config: Any,
    environment: Any,
) -> Any:
    """Rebuild one checkpointed agent, with its networks, genes and vitals.

    The agent is not added to ``environment``. :func:`restore_environment_from_checkpoint`
    adds each one; other callers can use the result as a stand-in for an agent
    from another run, for example as the parent of a newborn.
    """
    from farm.core.inheritance_telemetry import EARLY_LIFE_HORIZONS
    from farm.core.initial_diversity import _apply_chromosome_to_agent

    agent = factory.create_learning_agent(
        agent_id=str(raw_agent["agent_id"]),
        position=tuple(raw_agent["position"]),
        initial_resources=float(raw_agent.get("resources", 0.0)),
        config=copy.deepcopy(agent_config),
        environment=environment,
        agent_type=str(raw_agent.get("agent_type", "AgentCore")),
    )
    agent.generation = int(raw_agent.get("generation", 0) or 0)
    # Checkpoints without a saved count cannot say how old an agent was, so
    # treat it as past early life instead of counting it as a newborn again.
    agent._decisions_made = int(raw_agent.get("decisions_made", EARLY_LIFE_HORIZONS[-1]))
    # Restore genome_id / parent_ids before add_agent so the lineage
    # recorded by Environment.add_agent connects to the preemption point.
    genome_id_raw = raw_agent.get("genome_id")
    parent_ids_raw = list(raw_agent.get("parent_ids") or [])
    if genome_id_raw:
        agent.state._state = agent.state._state.model_copy(
            update={"genome_id": str(genome_id_raw), "parent_ids": parent_ids_raw}
        )
    agent.resource_level = float(raw_agent.get("resources", 0.0))
    if raw_agent.get("health") is not None:
        combat_comp = agent.get_component("combat")
        if combat_comp is not None and hasattr(combat_comp, "health"):
            combat_comp.health = float(raw_agent["health"])
    _restore_agent_bookkeeping(agent, raw_agent)
    _restore_starvation_counter(agent, raw_agent.get("starvation_counter"))

    chromosome_data = raw_agent.get("chromosome")
    if chromosome_data is not None:
        chromosome = HyperparameterChromosome.from_dict(chromosome_data)
        # Apply the chromosome to the live decision module (updates config,
        # reinitializes the algorithm, and refreshes action weights) before
        # loading saved model state so the architecture matches.
        _apply_chromosome_to_agent(agent, chromosome)
        # Applying a chromosome rebuilds genes from rounded config fields
        # (batch_size, target_update_freq, ...). Keep the exact saved values
        # so resumed gene statistics match the uninterrupted run.
        agent.hyperparameter_chromosome = chromosome
    _restore_action_weights(agent, raw_agent.get("action_weights"))

    decision_module = getattr(getattr(agent, "behavior", None), "decision_module", None)
    model_state = raw_agent.get("model_state")
    if decision_module is not None and model_state is not None:
        algorithm = getattr(decision_module, "algorithm", None)
        loader = getattr(algorithm, "load_model_state", None) if algorithm is not None else None
        if callable(loader):
            try:
                loader(model_state)
                decision_module._is_trained = bool(raw_agent.get("decision_is_trained", True))
            except Exception as exc:
                logger.warning(
                    "checkpoint_model_state_load_failed",
                    agent_id=agent.agent_id,
                    error=str(exc),
                )

    agent.food_gathered = _as_float(raw_agent.get("food_gathered", 0.0))
    birth_policy_state = raw_agent.get("birth_policy_state")
    agent.birth_policy_state = birth_policy_state if isinstance(birth_policy_state, dict) else None
    # Older checkpoints omit this key. Resume then reseeds from the agent ID.
    control_arm_rng_state = raw_agent.get("control_arm_rng_state")
    if control_arm_rng_state is not None:
        agent._control_arm_rng_state = control_arm_rng_state
    return agent


def restore_environment_from_checkpoint(
    payload: Dict[str, Any],
    *,
    config: Any,
    path: Optional[str],
    policy: Any,
    policy_rng: random.Random,
) -> Any:
    """Rebuild a runnable ``Environment`` from a checkpoint payload.

    Creates a fresh environment (new DB handle), restores resources and agents
    with saved chromosomes, policy / optimizer / packed replay state, and
    observation memory, then rebinds spatial indexes.  Older checkpoints that
    omit the newer keys still restore with the previous lean behavior.
    """
    from farm.core.agent.config.component_configs import AgentComponentConfig
    from farm.core.agent.factory import AgentFactory
    from farm.core.environment import Environment
    from farm.core.resources import Resource
    from farm.core.simulation import create_services_from_environment
    from farm.core.inheritance_telemetry import InheritanceTelemetry
    from farm.database.database import InMemorySimulationDatabase

    # Copy first so applying the checkpoint's channel list cannot rewrite a
    # SimulationConfig the caller still holds for a later fresh run.
    copy_config = getattr(config, "copy", None)
    if callable(copy_config):
        config = copy_config()

    simulation_id = str(payload.get("simulation_id") or "intrinsic-resume")
    checkpoint_channels = payload.get("observation_channels")
    if checkpoint_channels:
        restored_channels = resolve_observation_channels(list(checkpoint_channels))
        caller_channels = getattr(resolve_observation_config(config), "channels", None)
        if caller_channels is not None:
            current_channels = resolve_observation_channels(caller_channels)
            if current_channels != restored_channels:
                raise ValueError(
                    "Checkpoint observation channels "
                    f"{restored_channels} do not match restore config channels {current_channels}"
                )
        if getattr(config, "observation", None) is None:
            config.observation = ObservationConfig(channels=list(restored_channels))
        else:
            config.observation.channels = list(restored_channels)
        observation_config = resolve_observation_config(config)
        missing_world_sources = [
            name
            for name in restored_channels
            if name in ("GOAL", "LANDMARKS")
            and not observation_channel_world_source_usable(name, observation_config, config)
        ]
        if missing_world_sources and restored_channels == list(BUILTIN_CHANNEL_NAMES):
            # Pre-#1300 default runs stored all 13 built-in registry names. Those
            # checkpoints never had a GOAL/LANDMARKS producer, so restore the
            # same zero planes instead of failing the new world-source check.
            # Extra custom channels registered in this process must not disable
            # that legacy restore path. Modern custom layouts still require
            # their configured world sources.
            config.observation.allow_missing_world_sources = True
    use_memory = bool(getattr(getattr(config, "database", None), "use_in_memory_db", False))
    db_path = ""
    if path is not None and not use_memory:
        os.makedirs(path, exist_ok=True)
        db_path = os.path.join(path, f"simulation_{simulation_id}_resume.db")
        if os.path.exists(db_path):
            try:
                os.remove(db_path)
            except OSError:
                pass

    environment = Environment(
        width=config.environment.width,
        height=config.environment.height,
        resource_distribution={"type": "random", "amount": 0},
        db_path=db_path if db_path else "simulation_resume.db",
        config=config,
        simulation_id=simulation_id,
        seed=config.seed,
    )
    # The bypass is only needed while this restored environment is created.
    # Clear it so a later save or reused config cannot skip GOAL/LANDMARKS validation.
    for observation in (
        getattr(config, "observation", None),
        getattr(environment, "observation_config", None),
        getattr(getattr(environment, "config", None), "observation", None),
    ):
        if observation is not None and getattr(observation, "allow_missing_world_sources", False):
            observation.allow_missing_world_sources = False

    if use_memory:
        if environment.db is not None:
            try:
                environment.db.close()
            except Exception:
                pass
        environment.db = InMemorySimulationDatabase(
            memory_limit_mb=getattr(config.database, "in_memory_db_memory_limit_mb", None),
            simulation_id=simulation_id,
        )
        try:
            environment.db.add_simulation_record(
                simulation_id=simulation_id,
                start_time=__import__("datetime").datetime.now(
                    __import__("datetime").timezone.utc
                ),
                status="running",
                parameters=config.to_dict(),
            )
            environment.db.logger.flush_all_buffers()
        except Exception:
            pass

    # Replace default resources with checkpointed nodes.
    restored_resources: List[Resource] = []
    for index, raw in enumerate(payload.get("resources") or []):
        restored_resources.append(
            Resource(
                resource_id=raw.get("resource_id", index),
                position=tuple(raw["position"]),
                amount=float(raw["amount"]),
                max_amount=float(raw.get("max_amount", raw["amount"])),
                regeneration_rate=float(raw.get("regeneration_rate", 0.1)),
            )
        )
    environment.resources = restored_resources
    if getattr(environment, "resource_manager", None) is not None:
        environment.resource_manager.resources = restored_resources
    environment.cached_total_resources = sum(r.amount for r in restored_resources)

    environment.intrinsic_evolution_policy = policy
    environment.intrinsic_evolution_rng = policy_rng
    telemetry = InheritanceTelemetry()
    telemetry_raw = payload.get("inheritance_telemetry") or {}
    if isinstance(telemetry_raw, dict):
        telemetry.warmstart_applied = int(telemetry_raw.get("warmstart_applied", 0) or 0)
        telemetry.warmstart_skipped = int(telemetry_raw.get("warmstart_skipped", 0) or 0)
        skipped_reasons = telemetry_raw.get("warmstart_skipped_reasons") or {}
        if isinstance(skipped_reasons, dict):
            telemetry.warmstart_skipped_reasons.update(
                {str(k): int(v) for k, v in skipped_reasons.items()}
            )
        if telemetry_raw.get("blend_alpha") is not None:
            telemetry.blend_alpha = float(telemetry_raw["blend_alpha"])
        telemetry.decide_action_failures = int(
            telemetry_raw.get("decide_action_failures", 0) or 0
        )
        failure_reasons = telemetry_raw.get("decide_action_failure_reasons") or {}
        if isinstance(failure_reasons, dict):
            telemetry.decide_action_failure_reasons.update(
                {str(k): int(v) for k, v in failure_reasons.items()}
            )
        for name in ("newborn_decisions", "newborn_greedy_decisions"):
            counts = telemetry_raw.get(name) or {}
            if isinstance(counts, dict):
                getattr(telemetry, name).update({int(k): int(v) for k, v in counts.items()})
    environment.inheritance_telemetry = telemetry

    services = create_services_from_environment(environment)
    factory = AgentFactory(services)
    agent_config = AgentComponentConfig.from_simulation_config(config)

    for raw_agent in payload.get("agents") or []:
        if not raw_agent.get("alive", True):
            continue
        agent = build_agent_from_record(
            raw_agent, factory=factory, agent_config=agent_config, environment=environment
        )
        environment.add_agent(agent, flush_immediately=False, defer_spatial_update=True)
        _restore_observation_memory(agent, raw_agent.get("observation_memory"))

    # Rebuild spatial indexes / alive sets after bulk add.
    if getattr(environment, "spatial_index", None) is not None:
        environment.spatial_index.set_references(
            list(environment._agent_objects.values()),
            environment.resources,
        )
        environment.spatial_index.update()
    environment._alive_agents = {
        a.agent_id for a in environment._agent_objects.values() if getattr(a, "alive", True)
    }
    environment.agents = [
        a.agent_id for a in environment._agent_objects.values() if a.agent_id in environment._alive_agents
    ]

    # Advance the identity counter so the next birth does not re-generate an
    # already-used agent ID.  Restored agents were added by explicit ID without
    # going through Identity.agent_id(), so the counter stays at zero.
    n_restored = len(environment._agent_objects)
    if getattr(environment, "identity", None) is not None:
        identity = environment.identity
        if getattr(identity, "_agent_counter", 0) < n_restored:
            identity._agent_counter = n_restored
    _restore_identity(environment, payload.get("identity_state"))
    _restore_metrics(environment, payload.get("metrics_state"))
    _restore_resource_manager(environment, payload.get("resource_manager_state"))
    _restore_temporal_grids(environment, payload.get("temporal_grids"))

    environment.time = int(payload.get("environment_time", payload.get("logical_step", 0)))
    environment._learning_rr_cursor = int(payload.get("learning_rr_cursor", 0) or 0)
    _restore_rng_states(payload.get("rng") or {}, policy_rng)

    # Detach DB after restore. Checkpoint fidelity is chromosomes / vitals /
    # policy weights + gene JSONL; a fresh incomplete SQLite schema on resume
    # is more trouble than it's worth for Spot preemption recovery.
    if environment.db is not None:
        try:
            environment.db.close()
        except Exception:
            pass
        environment.db = None

    logger.info(
        "intrinsic_evolution_checkpoint_restored",
        simulation_id=simulation_id,
        logical_step=payload.get("logical_step"),
        agents=len(environment.alive_agent_objects),
        resources=len(environment.resources),
    )
    return environment
