"""Helpers for policy-state inheritance across generations.

This module provides infrastructure for transferring learned policy state from
parent agents to their offspring. The primary entry point is
:func:`apply_lamarckian_policy_warmstart`, which copies policy weights into a
child agent.

For richer inheritance payloads (P3 variant from docs/design/inherited_payload_design.md),
the replay buffer transfer API is available in
:class:`farm.core.decision.algorithms.rl_base.PrioritizedReplayBuffer`:

* :meth:`get_transfer_slice(max_size)` extracts a bounded, deterministic
  slice of the parent's replay buffer.
* :meth:`load_transfer_slice(slice_data)` loads the slice into the child's buffer.

These methods are automatically used by
:class:`farm.core.decision.algorithms.tianshou.TianshouWrapper` when
``get_model_state(include_replay_buffer=True, replay_buffer_limit=N)`` is called,
and are integrated with the existing ``load_model_state`` machinery.

P2–P4 variant hooks are also provided here (see the variant ladder in
``docs/design/inherited_payload_design.md``):

* :func:`apply_p2_policy_warmstart` — weights + plasticity damping.
* :func:`apply_p3_policy_warmstart` — weights + optimizer state + bounded replay slice.
* :func:`apply_p4_policy_warmstart` — gated/blended transfer.

:func:`apply_dosed_policy_warmstart` replaces that ladder with one dial (#1330).
An agent's *birth network* is the network it started life with, and the
difference from its current network is what it has learned. A child gets the
birth network plus a dose of the learning. :func:`capture_birth_policy` keeps
the birth network; it only runs when the run's policy asks for it.
:func:`draws_cold_birth` lets a run start some of its births cold, by a coin flip
that never touches the simulation's random state.

Of P1–P4, only P2 changes the child's exploration rate. The others leave it at
the child's own ``epsilon_start`` gene, so arms that copy the same weights can
still differ in how often a newborn uses them.
:func:`apply_newborn_epsilon` sets one starting value for every mode.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import zlib
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

from farm.utils.logging import get_logger

try:  # torch is an optional dependency at import time; the P4 blend degrades
    # gracefully (copies parent weights) when it is unavailable.
    import torch
except ImportError:  # pragma: no cover - exercised only in torch-less envs
    torch = None  # type: ignore[assignment]

logger = get_logger(__name__)


# Skip-reason constants emitted by warm-start helpers.
# Keeping them as module-level strings (instead of an Enum) lets downstream
# JSON metadata round-trip them without a custom encoder; the comparator
# script and tests rely on the literal values.
WARMSTART_REASON_NO_DECISION_MODULE = "no_decision_module"
WARMSTART_REASON_NO_ALGORITHM = "no_algorithm"
WARMSTART_REASON_NO_WARMSTART_API = "no_warmstart_api"
WARMSTART_REASON_PARENT_STATE_FAILED = "parent_state_failed"
WARMSTART_REASON_NO_POLICY_STATE = "no_policy_state"
WARMSTART_REASON_INCOMPATIBLE_STATE = "incompatible_state"
WARMSTART_REASON_LOAD_FAILED = "load_failed"

# P4-specific: parent did not clear the fitness gate.
WARMSTART_REASON_GATE_NOT_CLEARED = "gate_not_cleared"

# P2/P3: the parent algorithm cannot supply the richer module state these
# variants require (its ``get_model_state`` does not accept the extended
# kwargs). Surfaced as a distinct skip so a misconfigured arm shows up as
# all-skipped instead of silently masquerading as a successful transfer.
WARMSTART_REASON_EXTENDED_STATE_UNSUPPORTED = "extended_state_unsupported"

# Dose mode: the parent has no saved birth network, so "what it learned" is
# undefined. Happens when birth-network tracking was off when it was born.
WARMSTART_REASON_NO_BIRTH_POLICY = "no_birth_policy"

# Tianshou's DQN policy holds two copies of the Q-network under these prefixes.
_ONLINE_NET_PREFIX = "model."
_TARGET_NET_PREFIX = "model_old."

# Default plasticity damping factor applied by the P2 variant.
# The child's inherited LR and ε are scaled by this factor so the
# copied weights are not immediately overwritten by noisy early updates.
P2_PLASTICITY_DAMPING = 0.5

# Replay-buffer slice size cap used by the P3 variant.
# Kept at 64 (down from the original 256) to bound per-offspring serialization
# overhead at population-cap churn rates.  At max_population=32 with active
# reproduction, each birth triggers a synchronous replay-slice serialize +
# deserialize; 256 transitions proved ~3× slower than P2 in the learning-
# positive pilot (#962).  64 preserves enough recent experience to seed the
# child's replay buffer while capping the transfer cost to roughly the same
# wall-clock band as P2.  Override via IntrinsicEvolutionPolicy
# (warmstart_replay_buffer_limit) or the --warmstart-replay-buffer-limit CLI
# flag when a larger slice is justified by the experiment's horizon.
P3_REPLAY_BUFFER_LIMIT = 64

# Blend coefficient used by the P4 variant:
#   θ_child = P4_BLEND_ALPHA * θ_parent + (1 - P4_BLEND_ALPHA) * θ_init
P4_BLEND_ALPHA = 0.5

# P4 gate: minimum resource level (as a fraction of initial resources, or
# absolute level depending on the environment) the parent must hold to pass
# the fitness gate. Uses resource_level attribute when available.
P4_FITNESS_GATE_MIN_RESOURCES = 1.0


def _policy_state_is_compatible(
    parent_policy_state: Dict[str, Any], child_policy: Any
) -> bool:
    """Return whether parent policy weights can be loaded into the child policy."""
    if child_policy is None or not hasattr(child_policy, "state_dict"):
        return False

    try:
        child_state = child_policy.state_dict()
    except Exception:
        return False

    parent_keys = set(parent_policy_state.keys())
    child_keys = set(child_state.keys())
    if parent_keys != child_keys:
        return False

    for key, parent_value in parent_policy_state.items():
        child_value = child_state[key]
        parent_shape = getattr(parent_value, "shape", None)
        child_shape = getattr(child_value, "shape", None)
        if parent_shape is not None and child_shape is not None and parent_shape != child_shape:
            return False
    return True


def apply_lamarckian_policy_warmstart(parent: Any, offspring: Any) -> Optional[str]:
    """Warm-start ``offspring`` policy weights from ``parent``.

    Returns ``None`` when a compatible policy payload was applied; otherwise
    returns a stable reason string drawn from ``WARMSTART_REASON_*`` so callers
    can attribute skips. The child continues with a cold start in any
    skip case.

    The parent's ``policy.state_dict()`` is passed through directly because
    ``load_state_dict`` performs its own copy into the child's parameters.
    Avoiding a defensive deepcopy keeps the per-reproduction overhead small
    enough to run on long simulations without a noticeable wall-clock
    penalty.
    """
    _, child_algorithm, parent_state, skip_reason = _get_parent_algorithm_state(
        parent, offspring
    )
    if skip_reason is not None:
        return skip_reason

    policy_state = parent_state["policy_state_dict"]
    load_model_state = getattr(child_algorithm, "load_model_state", None)
    try:
        load_model_state({"policy_state_dict": policy_state})
    except Exception:
        logger.exception(
            "lamarckian_warmstart_load_failed",
            parent_id=getattr(parent, "agent_id", None),
            offspring_id=getattr(offspring, "agent_id", None),
        )
        return WARMSTART_REASON_LOAD_FAILED
    return None


_EXTENDED_STATE_PARAMS = (
    "include_optimizer_state",
    "include_replay_buffer",
    "replay_buffer_limit",
    "include_plasticity_state",
)


def _supports_extended_state(get_model_state: Callable) -> bool:
    """Return whether ``get_model_state`` accepts the extended-payload kwargs.

    We inspect the signature explicitly instead of catching ``TypeError`` from
    the call: a ``TypeError`` raised *inside* a conforming implementation must
    not be silently misread as "this algorithm doesn't support extended state",
    which would downgrade a P2/P3 arm to a weights-only transfer without any
    observable signal.
    """
    try:
        signature = inspect.signature(get_model_state)
    except (TypeError, ValueError):
        # Builtins / C-callables without an introspectable signature: assume the
        # documented API surface is present rather than guessing.
        return True
    params = signature.parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return True
    return all(name in params for name in _EXTENDED_STATE_PARAMS)


def _get_parent_algorithm_state(
    parent: Any,
    offspring: Any,
    *,
    include_optimizer_state: bool = False,
    include_replay_buffer: bool = False,
    replay_buffer_limit: Optional[int] = None,
    include_plasticity_state: bool = False,
) -> Tuple[Any, Any, Optional[Dict[str, Any]], Optional[str]]:
    """Extract the parent's algorithm objects and model state.

    Returns a 4-tuple ``(parent_algorithm, child_algorithm, parent_state, skip_reason)``.
    If ``skip_reason`` is not ``None`` the caller should propagate it immediately;
    the other three elements will be ``None``.

    When a caller requests extended payloads (optimizer/replay/plasticity) but
    the parent algorithm's ``get_model_state`` cannot supply them, the skip
    reason is :data:`WARMSTART_REASON_EXTENDED_STATE_UNSUPPORTED` so the outcome
    is recorded rather than silently degrading to a weights-only transfer.
    """
    parent_behavior = getattr(parent, "behavior", None)
    child_behavior = getattr(offspring, "behavior", None)
    parent_module = getattr(parent_behavior, "decision_module", None)
    child_module = getattr(child_behavior, "decision_module", None)
    if parent_module is None or child_module is None:
        return None, None, None, WARMSTART_REASON_NO_DECISION_MODULE

    parent_algorithm = getattr(parent_module, "algorithm", None)
    child_algorithm = getattr(child_module, "algorithm", None)
    if parent_algorithm is None or child_algorithm is None:
        return None, None, None, WARMSTART_REASON_NO_ALGORITHM

    get_model_state = getattr(parent_algorithm, "get_model_state", None)
    load_model_state = getattr(child_algorithm, "load_model_state", None)
    if not callable(get_model_state) or not callable(load_model_state):
        return None, None, None, WARMSTART_REASON_NO_WARMSTART_API

    wants_extended = (
        include_optimizer_state
        or include_replay_buffer
        or include_plasticity_state
        or replay_buffer_limit is not None
    )
    if wants_extended and not _supports_extended_state(get_model_state):
        logger.warning(
            "warmstart_extended_state_unsupported",
            parent_id=getattr(parent, "agent_id", None),
            offspring_id=getattr(offspring, "agent_id", None),
        )
        return None, None, None, WARMSTART_REASON_EXTENDED_STATE_UNSUPPORTED

    try:
        if wants_extended:
            parent_state = get_model_state(
                include_optimizer_state=include_optimizer_state,
                include_replay_buffer=include_replay_buffer,
                replay_buffer_limit=replay_buffer_limit,
                include_plasticity_state=include_plasticity_state,
            )
        else:
            parent_state = get_model_state()
    except Exception:
        logger.exception(
            "warmstart_parent_state_failed",
            parent_id=getattr(parent, "agent_id", None),
            offspring_id=getattr(offspring, "agent_id", None),
        )
        return None, None, None, WARMSTART_REASON_PARENT_STATE_FAILED

    if not isinstance(parent_state, dict):
        return None, None, None, WARMSTART_REASON_NO_POLICY_STATE

    policy_state = parent_state.get("policy_state_dict")
    if not isinstance(policy_state, dict) or not policy_state:
        return None, None, None, WARMSTART_REASON_NO_POLICY_STATE

    child_policy = getattr(child_algorithm, "policy", None)
    if not _policy_state_is_compatible(policy_state, child_policy):
        return None, None, None, WARMSTART_REASON_INCOMPATIBLE_STATE

    return parent_algorithm, child_algorithm, parent_state, None


def apply_p2_policy_warmstart(
    parent: Any,
    offspring: Any,
    *,
    plasticity_damping: float = P2_PLASTICITY_DAMPING,
) -> Optional[str]:
    """P2: Warm-start offspring with parent weights plus plasticity damping.

    Copies the parent policy weights (same as Lamarckian / P1), and
    additionally reduces the child's initial learning rate and exploration
    rate (ε) by ``plasticity_damping`` so the inherited weights are not
    immediately overwritten by noisy early updates.  The parent's
    ``step_count`` is also carried over so the child's exploration schedule
    continues from the parent's position rather than resetting to zero.

    Returns ``None`` on success; returns a ``WARMSTART_REASON_*`` string on
    any skip so callers can attribute the outcome through telemetry.
    """
    _, child_algorithm, parent_state, skip_reason = (
        _get_parent_algorithm_state(parent, offspring, include_plasticity_state=True)
    )
    if skip_reason is not None:
        return skip_reason

    # Payload construction and load are both treated as non-fatal: any failure
    # returns a skip reason so reproduction continues with a cold-start child,
    # matching the Lamarckian (P1) contract that warm-start never aborts a
    # birth event.
    load_model_state = getattr(child_algorithm, "load_model_state", None)
    try:
        policy_state = parent_state["policy_state_dict"]
        plasticity_state = parent_state.get("plasticity_state", {})
        step_count = parent_state.get("step_count")

        child_payload: Dict[str, Any] = {"policy_state_dict": policy_state}

        if step_count is not None:
            child_payload["step_count"] = step_count

        if plasticity_state:
            damped: Dict[str, Any] = {}
            if "learning_rate" in plasticity_state:
                damped["learning_rate"] = float(plasticity_state["learning_rate"]) * plasticity_damping
            if "learning_rates" in plasticity_state:
                damped["learning_rates"] = {
                    k: float(v) * plasticity_damping
                    for k, v in plasticity_state["learning_rates"].items()
                }
            if "epsilon" in plasticity_state:
                damped["epsilon"] = float(plasticity_state["epsilon"]) * plasticity_damping
            if "eps_test" in plasticity_state:
                damped["eps_test"] = float(plasticity_state["eps_test"]) * plasticity_damping
            if "train_mode" in plasticity_state:
                damped["train_mode"] = plasticity_state["train_mode"]
            if damped:
                child_payload["plasticity_state"] = damped

        load_model_state(child_payload)
    except Exception:
        logger.exception(
            "p2_warmstart_load_failed",
            parent_id=getattr(parent, "agent_id", None),
            offspring_id=getattr(offspring, "agent_id", None),
        )
        return WARMSTART_REASON_LOAD_FAILED

    logger.debug(
        "p2_warmstart_applied",
        parent_id=getattr(parent, "agent_id", None),
        offspring_id=getattr(offspring, "agent_id", None),
        plasticity_damping=plasticity_damping,
    )
    return None


def apply_p3_policy_warmstart(
    parent: Any,
    offspring: Any,
    *,
    replay_buffer_limit: int = P3_REPLAY_BUFFER_LIMIT,
) -> Optional[str]:
    """P3: Warm-start offspring with weights + optimizer state + replay slice.

    Copies the parent's policy weights, optimizer state (Adam moments), and
    a bounded slice of the parent's replay buffer so the offspring continues
    the parent's learning trajectory instead of restarting from scratch.

    ``replay_buffer_limit`` caps the number of transitions serialized and
    transferred per offspring. Keep it small (default :data:`P3_REPLAY_BUFFER_LIMIT`)
    for long-horizon sweeps or high-reproduction-churn regimes; larger values
    increase wall-clock time proportionally because the transfer is synchronous per
    birth event.

    Returns ``None`` on success; returns a ``WARMSTART_REASON_*`` string on
    any skip.
    """
    _, child_algorithm, parent_state, skip_reason = (
        _get_parent_algorithm_state(
            parent,
            offspring,
            include_optimizer_state=True,
            include_replay_buffer=True,
            replay_buffer_limit=replay_buffer_limit,
            include_plasticity_state=False,
        )
    )
    if skip_reason is not None:
        return skip_reason

    # Payload construction and load are non-fatal (see P2): failures return a
    # skip reason rather than raising into the reproduction transaction.
    load_model_state = getattr(child_algorithm, "load_model_state", None)
    try:
        policy_state = parent_state["policy_state_dict"]

        child_payload: Dict[str, Any] = {"policy_state_dict": policy_state}

        step_count = parent_state.get("step_count")
        if step_count is not None:
            child_payload["step_count"] = step_count

        optimizer_state = parent_state.get("optimizer_state")
        if isinstance(optimizer_state, dict) and optimizer_state:
            # Optimizer.load_state_dict can keep the tensors it is given, and
            # Adam updates them in place. Without a copy, parent and child would
            # go on sharing one set of moments after the birth.
            child_payload["optimizer_state"] = copy.deepcopy(optimizer_state)

        replay_buffer_state = parent_state.get("replay_buffer_state")
        if isinstance(replay_buffer_state, dict) and replay_buffer_state:
            child_payload["replay_buffer_state"] = replay_buffer_state

        load_model_state(child_payload)
    except Exception:
        logger.exception(
            "p3_warmstart_load_failed",
            parent_id=getattr(parent, "agent_id", None),
            offspring_id=getattr(offspring, "agent_id", None),
        )
        return WARMSTART_REASON_LOAD_FAILED

    logger.debug(
        "p3_warmstart_applied",
        parent_id=getattr(parent, "agent_id", None),
        offspring_id=getattr(offspring, "agent_id", None),
        replay_buffer_limit=replay_buffer_limit,
        has_optimizer_state=bool(optimizer_state),
        has_replay_buffer=bool(replay_buffer_state),
    )
    return None


def apply_p4_policy_warmstart(
    parent: Any,
    offspring: Any,
    *,
    blend_alpha: float = P4_BLEND_ALPHA,
    fitness_gate_min_resources: float = P4_FITNESS_GATE_MIN_RESOURCES,
) -> Optional[str]:
    """P4: Gated and blended policy transfer.

    Applies transfer only when the parent clears a resource-based fitness gate.
    When the gate is cleared, weights are blended as::

        θ_child = blend_alpha * θ_parent + (1 - blend_alpha) * θ_init

    where ``θ_init`` is the offspring's current (freshly initialised) weights.
    This soft warm-start bounds local-niche lock-in by not fully committing to
    the parent's learned representation.

    Scope note: the current implementation blends *policy weights only* (the
    P1-level payload). The design ladder allows P4 to layer the gate/blend over
    P2/P3 payloads as well; that is intentionally left as a follow-up so the
    gate and blend can be evaluated in isolation first.

    Returns ``None`` on success; returns a ``WARMSTART_REASON_*`` string on any
    skip, including ``WARMSTART_REASON_GATE_NOT_CLEARED`` when the parent does
    not meet the fitness threshold.
    """
    # Fitness gate: check parent resource level. Agents without a
    # ``resource_level`` attribute skip the gate (it cannot be evaluated).
    parent_resource_level = getattr(parent, "resource_level", None)
    if parent_resource_level is not None:
        if float(parent_resource_level) < fitness_gate_min_resources:
            logger.debug(
                "p4_warmstart_gate_not_cleared",
                parent_id=getattr(parent, "agent_id", None),
                resource_level=parent_resource_level,
                threshold=fitness_gate_min_resources,
            )
            return WARMSTART_REASON_GATE_NOT_CLEARED

    _, child_algorithm, parent_state, skip_reason = (
        _get_parent_algorithm_state(parent, offspring)
    )
    if skip_reason is not None:
        return skip_reason

    # Blend + load are non-fatal (see P2): tensor dtype/device mismatches or a
    # failed load return a skip reason instead of aborting reproduction.
    load_model_state = getattr(child_algorithm, "load_model_state", None)
    try:
        parent_policy_state = parent_state["policy_state_dict"]

        # Capture the child's current (init) weights before blending.
        child_policy = getattr(child_algorithm, "policy", None)
        try:
            child_init_state = child_policy.state_dict() if child_policy is not None else {}
        except Exception:
            child_init_state = {}

        # Blend: θ_child = α*θ_parent + (1-α)*θ_init. Only float tensors are
        # blended; non-tensor entries and integer buffers (e.g. BatchNorm
        # ``num_batches_tracked``) are copied from the parent verbatim.
        blended_state: Dict[str, Any] = {}
        for key, parent_value in parent_policy_state.items():
            child_value = child_init_state.get(key)
            if child_value is None:
                blended_state[key] = parent_value
                continue
            if (
                torch is not None
                and isinstance(parent_value, torch.Tensor)
                and isinstance(child_value, torch.Tensor)
                and parent_value.is_floating_point()
                and child_value.is_floating_point()
            ):
                blended_state[key] = (
                    blend_alpha * parent_value + (1.0 - blend_alpha) * child_value
                ).detach()
            else:
                blended_state[key] = parent_value

        step_count = parent_state.get("step_count")
        child_payload: Dict[str, Any] = {"policy_state_dict": blended_state}
        if step_count is not None:
            child_payload["step_count"] = step_count

        load_model_state(child_payload)
    except Exception:
        logger.exception(
            "p4_warmstart_load_failed",
            parent_id=getattr(parent, "agent_id", None),
            offspring_id=getattr(offspring, "agent_id", None),
        )
        return WARMSTART_REASON_LOAD_FAILED

    logger.debug(
        "p4_warmstart_applied",
        parent_id=getattr(parent, "agent_id", None),
        offspring_id=getattr(offspring, "agent_id", None),
        blend_alpha=blend_alpha,
    )
    return None


def _live_policy(agent: Any) -> Any:
    """Return the agent's live network policy, or ``None`` when it has none."""
    decision_module = getattr(getattr(agent, "behavior", None), "decision_module", None)
    return getattr(getattr(decision_module, "algorithm", None), "policy", None)


def _is_float_tensor(value: Any) -> bool:
    return torch is not None and isinstance(value, torch.Tensor) and value.is_floating_point()


def training_updates(agent: Any) -> Optional[int]:
    """Return how many gradient updates the agent's own network has had."""
    updates = getattr(_live_policy(agent), "_iter", None)
    if isinstance(updates, bool) or not isinstance(updates, int):
        return None
    return updates


def capture_birth_policy(agent: Any) -> bool:
    """Save a private copy of the network ``agent`` starts life with.

    Call it once, after any warm start and before the first update. Only the
    online network is kept: at birth the target network is a lagged copy of it,
    and one copy per agent (about 4.4 MB at the default size) is enough to define
    what was learned later. Returns whether a copy was saved.
    """
    state_dict = getattr(_live_policy(agent), "state_dict", None)
    if not callable(state_dict):
        return False
    agent.birth_policy_state = {
        key: value.detach().cpu().clone() if hasattr(value, "detach") else copy.deepcopy(value)
        for key, value in state_dict().items()
        if not key.startswith(_TARGET_NET_PREFIX)
    }
    return True


def _shuffle_within_tensor(change: Any, seed: int, name: str) -> Any:
    """Shuffle one tensor's values, keeping its shape and its overall size.

    The order depends only on ``seed`` and ``name``, so it never touches the
    simulation's random state and is the same for the online and target copies.
    """
    order = np.random.default_rng([seed, zlib.crc32(name.encode("utf-8"))]).permutation(change.numel())
    return change.reshape(-1)[torch.from_numpy(order).to(change.device)].reshape(change.shape)


def dosed_policy_state(
    birth_state: Dict[str, Any],
    current_state: Dict[str, Any],
    dose: float,
    *,
    scramble_seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Return ``birth + dose * (current - birth)`` for every weight tensor.

    ``dose=0`` returns the birth network and ``dose=1`` the current one, both bit
    for bit. ``birth_state`` holds the online network only; the target network is
    measured from the same birth weights.

    With ``scramble_seed`` the learned change is shuffled within each tensor
    first. The result moves as far from the birth network as the real change, but
    in a direction that carries none of what was learned.
    """
    if not 0.0 <= dose <= 1.0:
        raise ValueError(f"dose must be between 0 and 1, got {dose!r}")

    dosed: Dict[str, Any] = {}
    for key, current in current_state.items():
        if not _is_float_tensor(current):
            dosed[key] = current
            continue
        name = _ONLINE_NET_PREFIX + key[len(_TARGET_NET_PREFIX):] if key.startswith(_TARGET_NET_PREFIX) else key
        birth = birth_state[name].to(device=current.device, dtype=current.dtype)
        if dose == 0.0:
            dosed[key] = birth.clone()
        elif dose == 1.0 and scramble_seed is None:
            dosed[key] = current.detach().clone()
        else:
            learned = current.detach() - birth
            if scramble_seed is not None:
                learned = _shuffle_within_tensor(learned, scramble_seed, name)
            dosed[key] = birth + dose * learned
    return dosed


def apply_dosed_policy_warmstart(
    parent: Any,
    offspring: Any,
    *,
    dose: float = 1.0,
    scramble: bool = False,
) -> Optional[str]:
    """Start ``offspring`` from its parent's birth network plus a dose of learning.

    ``scramble`` is a control: the learned change keeps its size but is shuffled
    within each tensor (see :func:`dosed_policy_state`), using the child's ID as
    the seed so a rerun gives the same child.

    Returns ``None`` on success, or a ``WARMSTART_REASON_*`` string on any skip.
    """
    _, child_algorithm, parent_state, skip_reason = _get_parent_algorithm_state(parent, offspring)
    if skip_reason is not None:
        return skip_reason
    birth_state = getattr(parent, "birth_policy_state", None)
    if not isinstance(birth_state, dict) or not birth_state:
        return WARMSTART_REASON_NO_BIRTH_POLICY

    try:
        scramble_seed = zlib.crc32(str(offspring.agent_id).encode("utf-8")) if scramble else None
        child_algorithm.load_model_state(
            {
                "policy_state_dict": dosed_policy_state(
                    birth_state, parent_state["policy_state_dict"], dose, scramble_seed=scramble_seed
                )
            }
        )
    except Exception:
        logger.exception(
            "dosed_warmstart_load_failed",
            parent_id=getattr(parent, "agent_id", None),
            offspring_id=getattr(offspring, "agent_id", None),
            dose=dose,
        )
        return WARMSTART_REASON_LOAD_FAILED
    return None


def draws_cold_birth(share: float, seed: Optional[int], child_id: Any) -> bool:
    """Flip one birth's coin: whether the child starts cold instead of inheriting.

    ``share`` is the chance of a cold start. The draw depends only on the run's
    seed and the child's ID, so a rerun makes the same draws and the simulation's
    own random numbers are never used up.
    """
    digest = hashlib.sha256(f"{seed}:{child_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:6], "big") / 2**48 < share


def apply_newborn_epsilon(offspring: Any, epsilon: float) -> bool:
    """Start ``offspring`` at ``epsilon``, whatever its genes or warm start set.

    Returns whether the value was applied. An algorithm without an exploration
    schedule is left alone and logged, because a run that asked for matched
    exploration would otherwise be mismatched without any sign of it.
    """
    decision_module = getattr(getattr(offspring, "behavior", None), "decision_module", None)
    set_epsilon = getattr(getattr(decision_module, "algorithm", None), "set_epsilon", None)
    if not callable(set_epsilon):
        logger.warning(
            "newborn_epsilon_unsupported",
            offspring_id=getattr(offspring, "agent_id", None),
            epsilon=epsilon,
        )
        return False
    set_epsilon(epsilon)
    return True
