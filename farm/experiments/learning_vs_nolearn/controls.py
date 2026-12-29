"""Install learning, no-learning, or random control on a live environment."""

from __future__ import annotations

import random
from types import MethodType
from typing import Any

from farm.runners.cohort_runner import control_arm_rng_seed


def apply_arm(environment: Any, arm: str, seed: int) -> None:
    """Apply one study arm to every living agent.

    ``learning`` leaves the default DQN path untouched.
    ``no_learning`` disables training updates and leaves action choice alone.
    ``random`` replaces action choice with a seeded uniform draw and disables training.
    """
    if arm == "learning":
        return
    if arm not in {"no_learning", "random"}:
        raise ValueError(f"unknown arm: {arm}")
    for agent in list(environment.alive_agent_objects):
        behavior = getattr(agent, "behavior", None)
        if behavior is None:
            continue
        if arm == "random" and getattr(behavior, "_control_arm", None) != "random":
            rng = _rng_for_agent(agent, seed)

            def _random_action(_behavior, core, _state, enabled_actions=None, _rng=rng):
                available = enabled_actions or core.actions
                return _rng.choice(available)

            behavior.decide_action = MethodType(_random_action, behavior)
            behavior._control_arm = "random"
            behavior._control_arm_rng = rng
        _disable_learning(agent)


def training_snapshot(environment: Any) -> dict[str, int]:
    """Count living agents whose DQN training flag is on or off."""
    enabled = 0
    disabled = 0
    missing = 0
    for agent in list(environment.alive_agent_objects):
        behavior = getattr(agent, "behavior", None)
        decision_module = getattr(behavior, "decision_module", None)
        algorithm = getattr(decision_module, "algorithm", None)
        if algorithm is None or not hasattr(algorithm, "training_enabled"):
            missing += 1
            continue
        if algorithm.training_enabled:
            enabled += 1
        else:
            disabled += 1
    return {
        "training_enabled": enabled,
        "training_disabled": disabled,
        "training_flag_missing": missing,
        "alive": enabled + disabled + missing,
    }


def _rng_for_agent(agent: Any, seed: int) -> random.Random:
    rng = random.Random(control_arm_rng_seed(seed, getattr(agent, "agent_id", "")))
    saved_state = getattr(agent, "_control_arm_rng_state", None)
    if saved_state is not None:
        rng.setstate(saved_state)
        delattr(agent, "_control_arm_rng_state")
    return rng


def _disable_learning(agent: Any) -> None:
    behavior = getattr(agent, "behavior", None)
    decision_module = getattr(behavior, "decision_module", None)
    if decision_module is None or getattr(decision_module, "_control_learning_disabled", False):
        return
    decision_module.train_if_ready = lambda: False
    algorithm = getattr(decision_module, "algorithm", None)
    if algorithm is not None:
        algorithm.training_enabled = False
    decision_module._control_learning_disabled = True
