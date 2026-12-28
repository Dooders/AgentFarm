"""M5-F learning evaluation harness: four arms, probe metrics, JSON + table.

Arms: learning, weights_only (chromosome prior, Q ignored), no_learning
(zero gradient steps), random (uniform over the valid mask). Patches apply
only during a harness run. Probes are frozen early observations scored at
early/late checkpoints. #1239 seeds: 42, 7, 13, 21, 99. Primary endpoint:
mean step reward; secondary: alive count.

Issue #1327 adds an optional ``learning_pooled`` arm that trains the same
DQN with 4x4 spatial average pooling enabled.

Issue #1345 asks why learning loses to weights_only. Rewards are split by greedy
and exploratory decisions and, for every arm, by decisions and off-turn deaths.
Deaths are counted by cause and successful gathers next to gather choices,
learning is paired against every control. The ``learning`` arm uses the default
settings. ``learning_uniform`` is the default from before #1345: greedy on Q
alone, with uniform exploration. The optional ``learning_prior`` arm adds the
chromosome prior to its greedy score.
``--include-explore`` adds ``learning_explore``, which draws exploration from the
action weights instead of uniformly, and ``learning_both``, which also uses the
prior. It also adds both with training off, to separate what the network learned
from what the weights supply.
``--extra-channels`` adds a ``learning_channels`` arm that observes the named
channels on top of the default set.

    PYTHONHASHSEED=0 python -m scripts.evaluate_dqn_learning --seeds 42,7 --steps 40
    PYTHONHASHSEED=0 python -m scripts.evaluate_dqn_learning --include-pooled --steps 500
    PYTHONHASHSEED=0 python -m scripts.evaluate_dqn_learning --arms learning,no_learning,learning_uniform --steps 500
    PYTHONHASHSEED=0 python -m scripts.evaluate_dqn_learning --include-prior --steps 500
    PYTHONHASHSEED=0 python -m scripts.evaluate_dqn_learning --include-explore --steps 500
    PYTHONHASHSEED=0 python -m scripts.evaluate_dqn_learning --extra-channels DAMAGE_HEAT,TRAILS --steps 500
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import sys
import tempfile
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from farm.config import SimulationConfig
from farm.core.action import registry_action_names
from farm.core.agent.core import AgentCore
from farm.core.channels import resolve_observation_channels
from farm.core.decision.algorithms.tianshou import TianshouWrapper
from farm.core.decision.decision import DecisionModule
from farm.core.observations import resolve_observation_config
from farm.core.simulation import run_simulation
from farm.stats import bootstrap_ci, paired_ttest

ARMS: tuple[str, ...] = ("learning", "weights_only", "no_learning", "random")
POOLED_ARM = "learning_pooled"
PRIOR_ARM = "learning_prior"
# Fixed before any #1345 run. At 1 the greedy action is argmax(softmax(Q) * weight),
# the product the live policy sampled from before #1261.
PRIOR_ARM_STRENGTH = 1.0
CHANNELS_ARM = "learning_channels"
EXPLORE_ARM = "learning_explore"
BOTH_ARM = "learning_both"
UNIFORM_ARM = "learning_uniform"
# Action-selection settings that define an arm. Each names both settings, so an
# arm means the same thing whatever the defaults are. ``learning`` uses the
# defaults, and ``learning_uniform`` is what the defaults were before #1345.
DECISION_ARMS: dict[str, dict[str, Any]] = {
    UNIFORM_ARM: {"prior_strength": 0.0, "explore_by_action_weight": False},
    PRIOR_ARM: {"prior_strength": PRIOR_ARM_STRENGTH, "explore_by_action_weight": False},
    EXPLORE_ARM: {"prior_strength": 0.0, "explore_by_action_weight": True},
    BOTH_ARM: {"prior_strength": PRIOR_ARM_STRENGTH, "explore_by_action_weight": True},
}
# learning_both with a weaker prior. At strength 1 the gaps between log action
# weights can exceed the gaps between Q-values, so the weights decide.
WEAK_PRIOR_STRENGTHS: tuple[float, ...] = (0.1, 0.25)
WEAK_PRIOR_ARMS: dict[str, float] = {f"{BOTH_ARM}_{strength:g}": strength for strength in WEAK_PRIOR_STRENGTHS}
DECISION_ARMS.update(
    {arm: {"prior_strength": strength, "explore_by_action_weight": True} for arm, strength in WEAK_PRIOR_ARMS.items()}
)
# The same settings with training off. Without these, a gain from the action
# weights themselves would look like a gain from learning.
UNTRAINED_TWINS: dict[str, str] = {
    arm: f"no_{arm}" for arm in (UNIFORM_ARM, EXPLORE_ARM, BOTH_ARM, *WEAK_PRIOR_ARMS)
}
DECISION_ARMS.update({twin: DECISION_ARMS[arm] for arm, twin in UNTRAINED_TWINS.items()})
NO_TRAINING_ARMS = frozenset({"no_learning", *UNTRAINED_TWINS.values()})
KNOWN_ARMS: tuple[str, ...] = ARMS + (POOLED_ARM, CHANNELS_ARM, *DECISION_ARMS)
DEATH_CAUSES: tuple[str, ...] = ("starvation", "combat", "other")
CONTROL_ARMS: tuple[str, ...] = ("weights_only", "no_learning", "random")
PREREGISTERED_SEEDS: tuple[int, ...] = (42, 7, 13, 21, 99)
EXTRA_SEEDS: tuple[int, ...] = (101, 103, 107, 109, 113)
SCHEMA_VERSION = 1
LAST_WINDOW_STEPS = 100
SUMMARY_KEYS = (
    "greedy_agreement",
    "softmax_entropy",
    "probe_greedy_defend_share_early",
    "probe_greedy_defend_share_late",
    "replay_stores",
    "learn_steps",
    "trained_agent_fraction",
    "alive_count",
    "mean_step_reward",
    "mean_step_reward_last_100",
    "peak_rss_mb",
    "step_time_ms",
    "ms_per_agent_step",
    "move_count",
    "gather_count",
    "move_rate",
    "gather_rate",
    "mean_alive_resources",
    "mean_decision_reward",
    "off_turn_deaths",
    "reward_from_decisions",
    "reward_from_off_turn_deaths",
    "deaths_starvation",
    "deaths_combat",
    "deaths_other",
    "agents_ever_alive",
    "greedy_decision_rate",
    "mean_reward_greedy",
    "mean_reward_exploratory",
    "greedy_decision_rate_last_100",
    "mean_reward_greedy_last_100",
    "mean_reward_exploratory_last_100",
    "gather_success_rate",
    "food_gathered",
)


def shannon_entropy(probs: np.ndarray) -> float:
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    p = p[p > 0]
    if p.size == 0:
        return 0.0
    p = p / p.sum()
    return float(-(p * np.log(p)).sum())


def masked_argmax(values: np.ndarray, mask: np.ndarray | None = None) -> int:
    scores = np.asarray(values, dtype=np.float64).reshape(-1).copy()
    if mask is not None:
        scores[~np.asarray(mask, dtype=bool)] = -np.inf
    if not np.isfinite(scores).any():
        valid = np.flatnonzero(mask) if mask is not None else np.arange(scores.size)
        return int(valid[0]) if valid.size else 0
    return int(np.argmax(scores))


def normalize_masked(weights: np.ndarray, mask: np.ndarray) -> np.ndarray:
    dist = np.asarray(weights, dtype=np.float64).reshape(-1) * mask.astype(np.float64)
    total = float(dist.sum())
    if total > 0.0 and np.isfinite(total):
        return dist / total
    out = np.zeros_like(dist)
    valid = int(mask.sum())
    out[mask] = (1.0 / valid) if valid else 0.0
    if valid == 0:
        out[:] = 1.0 / max(1, dist.size)
    return out


def action_share(indices: Sequence[int], n_actions: int, names: Sequence[str]) -> dict[str, float]:
    counts = np.bincount(np.asarray(list(indices), dtype=np.int64), minlength=n_actions)
    total = float(counts.sum())
    if total <= 0:
        return {name: 0.0 for name in names[:n_actions]}
    return {names[i]: float(counts[i] / total) for i in range(min(n_actions, len(names)))}


def current_rss_mb() -> float:
    """Return current resident set size in MiB."""
    try:
        return float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0)
    except (psutil.Error, OSError):
        # Fall back to /proc when psutil cannot read the current process.
        pass
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        # /proc is unavailable on macOS and Windows; callers treat 0 as missing.
        pass
    return 0.0


def _q_values(module: DecisionModule, state: Any) -> np.ndarray:
    state_np = module._normalize_state_for_algorithm(state)
    getter = getattr(module.algorithm, "_policy_q_values", None)
    if callable(getter):
        return np.asarray(getter(state_np), dtype=np.float64).reshape(-1)
    return np.log(np.clip(module._policy_probs(state_np), 1e-12, 1.0))


def _full_action_index(returned: int, enabled_actions: list[int] | None) -> int:
    return int(enabled_actions[int(returned)]) if enabled_actions else int(returned)


def death_cause(agent: Any) -> str:
    """Name what is killing ``agent``: health at zero, or the starvation limit reached."""
    combat = agent.get_component("combat")
    if combat is not None and combat.health <= 0:
        return "combat"
    resource = agent.get_component("resource")
    if resource is not None and resource.starvation_counter >= resource.config.starvation_threshold:
        return "starvation"
    return "other"


@dataclass
class ArmRecorder:
    arm: str
    max_probes: int = 32
    agreements: list[int] = field(default_factory=list)
    entropies: list[float] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    reward_steps: list[int] = field(default_factory=list)
    # One entry per reward. ``reward_from_decision`` is False for an off-turn
    # death. ``reward_greedy`` is True greedy, False exploratory, None when the
    # arm does not choose by epsilon-greedy or no decision led to the reward.
    reward_from_decision: list[bool] = field(default_factory=list)
    reward_greedy: list[bool | None] = field(default_factory=list)
    pending_greedy: dict[str, bool | None] = field(default_factory=dict)
    deaths: dict[str, int] = field(default_factory=lambda: dict.fromkeys(DEATH_CAUSES, 0))
    gathers_executed: int = 0
    gather_successes: int = 0
    food_gathered: float = 0.0
    executed_actions: list[int] = field(default_factory=list)
    probes: list[np.ndarray] = field(default_factory=list)
    stores: int = 0
    learn_steps: int = 0
    trained_agents: set = field(default_factory=set)
    seen_agents: set = field(default_factory=set)
    n_actions: int = 8
    current_step: int = 1
    capture_until: int = 0
    probe_early: dict[str, Any] = field(default_factory=dict)
    probe_late: dict[str, Any] = field(default_factory=dict)
    peak_rss_mb: float = 0.0

    def sample_rss(self) -> None:
        self.peak_rss_mb = max(self.peak_rss_mb, current_rss_mb())

    def record_decision(
        self, module: DecisionModule, state: Any, enabled: list[int] | None, executed_full: int
    ) -> None:
        self.n_actions = int(module.num_actions)
        self.seen_agents.add(str(module.agent_id))
        self.pending_greedy[str(module.agent_id)] = self._decision_was_greedy(module)
        self.executed_actions.append(int(executed_full))
        q_values = _q_values(module, state)
        greedy = masked_argmax(q_values, module._create_action_mask(enabled))
        self.agreements.append(int(greedy == int(executed_full)))
        state_np = module._normalize_state_for_algorithm(state)
        self.entropies.append(shannon_entropy(module._policy_probs(state_np)))
        if self.current_step <= self.capture_until and len(self.probes) < self.max_probes:
            self.probes.append(np.asarray(state_np, dtype=np.float32).copy())

    def _decision_was_greedy(self, module: DecisionModule) -> bool | None:
        if self.arm in ("weights_only", "random"):
            return None
        flag = getattr(module.algorithm, "last_action_was_greedy", None)
        return flag if isinstance(flag, bool) else None

    def record_reward(self, reward: float, agent_id: Any) -> None:
        self.rewards.append(reward)
        self.reward_steps.append(int(self.current_step))
        # Each decision is credited once. ``record_death`` clears a flag left by
        # a decision whose store failed, so an off-turn death never inherits it.
        self.reward_from_decision.append(str(agent_id) in self.pending_greedy)
        self.reward_greedy.append(self.pending_greedy.pop(str(agent_id), None))

    def record_death(self, agent: Any) -> None:
        """Count a death by cause. Call before the agent stores its terminal reward."""
        off_turn = agent._pending_transition is None and not agent._action_in_flight
        if off_turn:
            self.pending_greedy.pop(str(agent.agent_id), None)
        self.deaths[death_cause(agent)] += 1

    def record_gather(self, action_result: Any) -> None:
        result = action_result if isinstance(action_result, dict) else {}
        details = result.get("details")
        amount = details.get("amount_gathered") if isinstance(details, dict) else None
        self.gathers_executed += 1
        self.gather_successes += int(bool(result.get("success")))
        self.food_gathered += float(amount) if isinstance(amount, (int, float)) else 0.0

    def score_probes(self, env: Any) -> dict[str, Any]:
        names = registry_action_names()
        chosen: list[int] = []
        if self.probes:
            for agent in list(getattr(env, "alive_agent_objects", []) or []):
                module = getattr(getattr(agent, "behavior", None), "decision_module", None)
                if module is None:
                    continue
                chosen.extend(masked_argmax(_q_values(module, probe)) for probe in self.probes)
        if not chosen:
            return {"n_evals": 0, "defend_share": None, "action_distribution": {}}
        dist = action_share(chosen, self.n_actions, names)
        return {"n_evals": len(chosen), "defend_share": float(dist.get("defend", 0.0)), "action_distribution": dist}


_ORIG_DECIDE = DecisionModule.decide_action
_ORIG_TRAIN = DecisionModule.train_if_ready
_ORIG_INIT = DecisionModule.__init__
_ORIG_STORE = TianshouWrapper.store_experience
_ORIG_TRAIN_BATCH = TianshouWrapper.train_on_batch
_ORIG_FOOD = AgentCore._record_food_gathered
_ORIG_TERMINATE = AgentCore.terminate
_RECORDER: ArmRecorder | None = None


def sample_control_action(
    module: DecisionModule,
    enabled_actions: list[int] | None,
    action_weights: np.ndarray | None,
    arm: str,
) -> int:
    mask = module._create_action_mask(enabled_actions)
    if arm == "random":
        dist = normalize_masked(np.ones(module.num_actions, dtype=np.float64), mask)
    else:
        weights = (
            np.asarray(action_weights, dtype=np.float64)
            if action_weights is not None and len(action_weights) == module.num_actions
            else np.ones(module.num_actions, dtype=np.float64)
        )
        dist = normalize_masked(weights, mask)
    module._advance_epsilon_if_available()
    chosen = int(np.random.choice(module.num_actions, p=dist))
    return module._map_to_enabled_index(chosen, enabled_actions)


def _patched_decide(self, state, enabled_actions=None, action_weights=None) -> int:
    recorder = _RECORDER
    arm = recorder.arm if recorder is not None else "learning"
    if arm in ("weights_only", "random"):
        returned = sample_control_action(self, enabled_actions, action_weights, arm)
    else:
        returned = _ORIG_DECIDE(self, state, enabled_actions, action_weights)
    if recorder is not None:
        recorder.record_decision(self, state, enabled_actions, _full_action_index(returned, enabled_actions))
    return returned


def _patched_train_if_ready(self) -> bool:
    if _RECORDER is not None and _RECORDER.arm in NO_TRAINING_ARMS:
        return False
    return _ORIG_TRAIN(self)


def _patched_store(self, state, action, reward, next_state, done, **kwargs):
    if _RECORDER is not None:
        _RECORDER.stores += 1
        try:
            value = float(reward)
        except (TypeError, ValueError):
            value = 0.0
        _RECORDER.record_reward(value, getattr(self, "_eval_agent_id", None))
    return _ORIG_STORE(self, state, action, reward, next_state, done, **kwargs)


def _patched_train_on_batch(self, batch, **kwargs):
    if _RECORDER is not None and _RECORDER.arm in NO_TRAINING_ARMS:
        return {"loss": 0.0}
    result = _ORIG_TRAIN_BATCH(self, batch, **kwargs)
    # Successful updates attach replay diagnostics; no-ops/failures return {"loss": 0.0}.
    if _RECORDER is not None and isinstance(result, dict) and "replay_beta" in result:
        _RECORDER.learn_steps += 1
        agent_id = getattr(self, "_eval_agent_id", None)
        if agent_id:
            _RECORDER.trained_agents.add(str(agent_id))
    return result


def _patched_dm_init(self, agent, action_space, observation_space, *args, **kwargs):
    _ORIG_INIT(self, agent, action_space, observation_space, *args, **kwargs)
    if self.algorithm is not None:
        self.algorithm._eval_agent_id = self.agent_id  # type: ignore[attr-defined]
    if _RECORDER is not None and _RECORDER.arm in DECISION_ARMS:
        # Copy first: agents can share one config object, and it outlives the arm.
        self.config = self.config.model_copy(update=DECISION_ARMS[_RECORDER.arm])


def _patched_record_food(self, action_result) -> None:
    if _RECORDER is not None:
        _RECORDER.record_gather(action_result)
    _ORIG_FOOD(self, action_result)


def _patched_terminate(self) -> None:
    if _RECORDER is not None and self.alive:
        _RECORDER.record_death(self)
    _ORIG_TERMINATE(self)


@contextmanager
def installed_arm(arm: str, recorder: ArmRecorder) -> Iterator[ArmRecorder]:
    global _RECORDER
    if arm not in KNOWN_ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {KNOWN_ARMS}")
    previous = _RECORDER
    # Put back what was installed on entry, not the module's ``_ORIG_*`` names:
    # tests replace those, and the replacement would stay on the class for good.
    replaced = [
        (owner, name, getattr(owner, name))
        for owner, name in (
            (DecisionModule, "decide_action"),
            (DecisionModule, "train_if_ready"),
            (DecisionModule, "__init__"),
            (TianshouWrapper, "store_experience"),
            (TianshouWrapper, "train_on_batch"),
            (AgentCore, "_record_food_gathered"),
            (AgentCore, "terminate"),
        )
    ]
    _RECORDER = recorder
    DecisionModule.decide_action = _patched_decide  # type: ignore[assignment]
    DecisionModule.train_if_ready = _patched_train_if_ready  # type: ignore[assignment]
    DecisionModule.__init__ = _patched_dm_init  # type: ignore[assignment]
    TianshouWrapper.store_experience = _patched_store  # type: ignore[assignment]
    TianshouWrapper.train_on_batch = _patched_train_on_batch  # type: ignore[assignment]
    AgentCore._record_food_gathered = _patched_record_food  # type: ignore[assignment]
    AgentCore.terminate = _patched_terminate  # type: ignore[assignment]
    try:
        yield recorder
    finally:
        for owner, name, original in replaced:
            setattr(owner, name, original)
        _RECORDER = previous


def _mean(values: Sequence[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def split_reward_by_choice(
    rewards: Sequence[float], greedy_flags: Sequence[bool | None], suffix: str = ""
) -> dict[str, float | None]:
    """Mean reward after greedy and after exploratory decisions; ``None`` when there were none."""
    greedy = [reward for reward, flag in zip(rewards, greedy_flags) if flag is True]
    exploratory = [reward for reward, flag in zip(rewards, greedy_flags) if flag is False]
    chosen = len(greedy) + len(exploratory)
    return {
        f"greedy_decision_rate{suffix}": len(greedy) / chosen if chosen else None,
        f"mean_reward_greedy{suffix}": _mean(greedy) if greedy else None,
        f"mean_reward_exploratory{suffix}": _mean(exploratory) if exploratory else None,
    }


def split_reward_by_source(rewards: Sequence[float], from_decision: Sequence[bool]) -> dict[str, float | int | None]:
    """Split ``mean_step_reward`` into what decisions and off-turn deaths each add.

    ``reward_from_decisions + reward_from_off_turn_deaths`` equals the mean over
    all rewards. ``mean_decision_reward`` averages over decisions only.
    """
    decided = [reward for reward, flag in zip(rewards, from_decision) if flag]
    died = [reward for reward, flag in zip(rewards, from_decision) if not flag]
    total = len(decided) + len(died)
    return {
        "mean_decision_reward": _mean(decided) if decided else None,
        "off_turn_deaths": len(died),
        "reward_from_decisions": float(sum(decided) / total) if total else None,
        "reward_from_off_turn_deaths": float(sum(died) / total) if total else None,
    }


def _action_counts(indices: Sequence[int], names: Sequence[str]) -> dict[str, int]:
    counts = {name: 0 for name in names}
    for index in indices:
        if 0 <= int(index) < len(names):
            counts[names[int(index)]] += 1
    return counts


def collect_run_metrics(
    env: Any,
    recorder: ArmRecorder,
    steps: int,
    *,
    wall_seconds: float = 0.0,
) -> dict[str, Any]:
    agents = list(getattr(env, "agent_objects", []) or [])
    alive = list(getattr(env, "alive_agent_objects", []) or [])
    seen = recorder.seen_agents or {str(getattr(a, "agent_id", "")) for a in agents}
    late = recorder.probe_late or recorder.score_probes(env)
    early = recorder.probe_early
    n_actions = recorder.n_actions
    names = registry_action_names()
    action_counts = _action_counts(recorder.executed_actions, names)
    n_decisions = len(recorder.executed_actions) or len(recorder.agreements)
    completed_steps = max(recorder.reward_steps) if recorder.reward_steps else 0
    env_time = getattr(env, "time", 0)
    if completed_steps <= 0 and isinstance(env_time, (int, float)) and not isinstance(env_time, bool):
        completed_steps = int(env_time)
    if completed_steps <= 0:
        completed_steps = int(steps)
    last_start = max(1, int(completed_steps) - LAST_WINDOW_STEPS + 1)
    last_window = [index for index, step in enumerate(recorder.reward_steps) if int(step) >= last_start]
    last_rewards = [recorder.rewards[index] for index in last_window]
    # Pad so recorders filled without flags still line up with rewards.
    unflagged = len(recorder.rewards) - len(recorder.reward_greedy)
    greedy_flags = recorder.reward_greedy + [None] * unflagged
    from_decision = recorder.reward_from_decision + [True] * unflagged
    move_count = int(action_counts.get("move", 0))
    gather_count = int(action_counts.get("gather", 0))
    return {
        "greedy_agreement": _mean(recorder.agreements),
        "softmax_entropy": _mean(recorder.entropies),
        "uniform_entropy": float(math.log(n_actions)) if n_actions > 0 else 0.0,
        "n_actions": n_actions,
        "n_decisions": len(recorder.agreements),
        "probe_n": len(recorder.probes),
        "probe_n_evals_early": int(early.get("n_evals", 0)) if early else 0,
        "probe_n_evals_late": int(late.get("n_evals", 0)),
        "probe_greedy_defend_share_early": None if not early else early.get("defend_share"),
        "probe_greedy_defend_share_late": late.get("defend_share"),
        "probe_greedy_action_distribution_early": early.get("action_distribution", {}) if early else {},
        "probe_greedy_action_distribution_late": late.get("action_distribution", {}),
        "replay_stores": int(recorder.stores),
        "learn_steps": int(recorder.learn_steps),
        "trained_agent_fraction": float(len(recorder.trained_agents) / len(seen)) if seen else 0.0,
        "alive_count": len(alive),
        "agent_count": len(agents),
        "mean_step_reward": _mean(recorder.rewards),
        "mean_step_reward_last_100": _mean(last_rewards),
        "completed_steps": int(completed_steps),
        "last_window_start_step": int(last_start),
        "mean_agent_total_reward": _mean([float(getattr(a, "total_reward", 0.0) or 0.0) for a in agents]),
        "peak_rss_mb": float(recorder.peak_rss_mb),
        "wall_seconds": float(wall_seconds),
        "step_time_ms": float(wall_seconds * 1000.0 / completed_steps) if completed_steps else 0.0,
        "ms_per_agent_step": float(wall_seconds * 1000.0 / n_decisions) if n_decisions else 0.0,
        "action_counts": action_counts,
        "action_rates": action_share(recorder.executed_actions, n_actions, names),
        "move_count": move_count,
        "gather_count": gather_count,
        "move_rate": float(move_count / n_decisions) if n_decisions else 0.0,
        "gather_rate": float(gather_count / n_decisions) if n_decisions else 0.0,
        "gather_per_move": float(gather_count / move_count) if move_count else 0.0,
        "mean_alive_resources": _mean([float(getattr(a, "resource_level", 0.0) or 0.0) for a in alive]),
        **split_reward_by_source(recorder.rewards, from_decision),
        **split_reward_by_choice(recorder.rewards, greedy_flags),
        **split_reward_by_choice(last_rewards, [greedy_flags[index] for index in last_window], "_last_100"),
        **{f"deaths_{cause}": int(count) for cause, count in recorder.deaths.items()},
        # Minus the starting population, this is the number of births.
        "agents_ever_alive": sum(recorder.deaths.values()) + len(env.alive_agent_objects),
        "gather_success_count": int(recorder.gather_successes),
        "gather_success_rate": (
            float(recorder.gather_successes / recorder.gathers_executed) if recorder.gathers_executed else None
        ),
        "food_gathered": float(recorder.food_gathered),
        "steps": int(steps),
    }


def _config_for_arm(arm: str, environment: str, extra_channels: Sequence[str] = ()) -> SimulationConfig:
    config = copy.deepcopy(SimulationConfig.from_centralized_config(environment=environment))
    config.learning.dqn_spatial_avg_pool = arm == POOLED_ARM
    if arm == CHANNELS_ARM:
        if not extra_channels:
            raise ValueError(f"the {CHANNELS_ARM} arm needs at least one extra channel")
        observation = resolve_observation_config(config)
        channels = resolve_observation_channels([*resolve_observation_channels(observation.channels), *extra_channels])
        config.observation = observation.model_copy(update={"channels": channels})
    return config


def run_arm(
    arm: str,
    seed: int,
    steps: int,
    environment: str,
    output_dir: str,
    max_probes: int = 32,
    extra_channels: Sequence[str] = (),
) -> dict[str, Any]:
    recorder = ArmRecorder(arm=arm, max_probes=max_probes)
    late_step = max(0, steps - 1)
    early_step = min(19, max(0, late_step // 2 if steps < 40 else 19))
    recorder.capture_until = early_step + 1
    gc.collect()
    recorder.sample_rss()

    def on_step_end(env: Any, step: int) -> None:
        if step == early_step:
            recorder.probe_early = recorder.score_probes(env)
        if step == late_step:
            recorder.probe_late = recorder.score_probes(env)
        recorder.sample_rss()
        recorder.current_step = int(step) + 2

    started = time.perf_counter()
    with installed_arm(arm, recorder):
        env = run_simulation(
            num_steps=steps,
            config=_config_for_arm(arm, environment, extra_channels),
            path=output_dir,
            save_config=False,
            seed=seed,
            disable_console_logging=True,
            on_step_end=on_step_end,
        )
    wall_seconds = time.perf_counter() - started
    recorder.sample_rss()
    metrics = collect_run_metrics(env, recorder, steps, wall_seconds=wall_seconds)
    env.cleanup()
    return {"seed": int(seed), "arm": arm, "metrics": metrics}


def _summarize_metric(values: Sequence[float | None]) -> dict[str, float]:
    arr = [float(v) for v in values if v is not None]
    if not arr:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0}
    ci = bootstrap_ci(arr, rng=0, n_bootstrap=500)
    return {"mean": float(ci.point_estimate), "ci_low": float(ci.ci_low), "ci_high": float(ci.ci_high), "n": int(ci.n)}


def aggregate_runs(runs: Sequence[dict[str, Any]], arms: Sequence[str] | None = None) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for arm in arms or KNOWN_ARMS:
        rows = [run["metrics"] for run in runs if run["arm"] == arm]
        if not rows:
            continue
        summary[arm] = {key: _summarize_metric([row.get(key) for row in rows]) for key in SUMMARY_KEYS}
        summary[arm]["uniform_entropy"] = float(rows[0]["uniform_entropy"])
    return summary


def _paired_metric(
    runs: Sequence[dict[str, Any]],
    left_arm: str,
    right_arm: str,
    metric: str,
) -> dict[str, Any]:
    by_seed: dict[int, dict[str, float]] = {}
    for run in runs:
        by_seed.setdefault(int(run["seed"]), {})[str(run["arm"])] = float(run["metrics"][metric])
    seeds = [seed for seed, arms in by_seed.items() if left_arm in arms and right_arm in arms]
    left = [by_seed[seed][left_arm] for seed in seeds]
    right = [by_seed[seed][right_arm] for seed in seeds]
    diffs = [a - b for a, b in zip(left, right)]
    result = paired_ttest(left, right, confidence_level=0.95)
    return {
        "metric": metric,
        "left_arm": left_arm,
        "right_arm": right_arm,
        "seeds": seeds,
        "left": left,
        "right": right,
        "paired_differences": diffs,
        "mean_difference": float(result.mean_diff),
        "ci_low": float(result.ci_low),
        "ci_high": float(result.ci_high),
        "n": int(result.n_a),
        "method": "paired Student-t interval on per-seed differences (farm.stats.paired_ttest, 95%)",
    }


def apply_pooling_decision_rule(analysis: dict[str, Any]) -> dict[str, Any]:
    """Apply the pre-registered #1327 decision rule to paired reward intervals."""
    learning_gain = analysis["learning_gain"]
    pooled_delta = analysis.get("pooled_minus_current")
    gain_mean = float(learning_gain["mean_difference"])
    gain_n = learning_gain.get("n")
    if (gain_n is not None and int(gain_n) < 1) or not math.isfinite(gain_mean):
        return {
            "verdict": "incomplete",
            "reason": "Learning versus no-learning is missing, so the pooling comparison cannot be scored.",
            "learning_gain": gain_mean,
            "threshold": None,
        }
    if gain_mean <= 0.0:
        return {
            "verdict": "stop",
            "reason": "Learning does not beat no-learning on mean paired reward; the pooling comparison cannot say anything yet.",
            "learning_gain": gain_mean,
            "threshold": None,
        }
    if pooled_delta is None:
        return {
            "verdict": "incomplete",
            "reason": "Pooled arm is missing, so the pooling comparison cannot be scored.",
            "learning_gain": gain_mean,
            "threshold": -0.5 * gain_mean,
        }
    threshold = -0.5 * gain_mean
    ci_low = float(pooled_delta["ci_low"])
    ci_high = float(pooled_delta["ci_high"])
    pooled_n = pooled_delta.get("n")
    if (pooled_n is not None and int(pooled_n) < 2) or not math.isfinite(ci_low) or not math.isfinite(ci_high):
        return {
            "verdict": "underpowered",
            "reason": (
                "The (pooled - current) interval is unavailable with fewer than two paired seeds; "
                "add seeds instead of picking the better mean."
            ),
            "learning_gain": gain_mean,
            "threshold": threshold,
            "pooled_ci_low": ci_low,
            "pooled_ci_high": ci_high,
            "pooled_mean": float(pooled_delta["mean_difference"]),
        }
    if ci_low > threshold:
        verdict = "adopt_pooling"
        reason = (
            "Lower end of the (pooled - current) interval stays above "
            f"-0.5 * learning_gain ({threshold:.6f})."
        )
    elif ci_high < threshold:
        verdict = "keep_current"
        reason = (
            "Upper end of the (pooled - current) interval stays below "
            f"-0.5 * learning_gain ({threshold:.6f})."
        )
    else:
        verdict = "underpowered"
        reason = (
            "The (pooled - current) interval straddles "
            f"-0.5 * learning_gain ({threshold:.6f}); add seeds instead of picking the better mean."
        )
    return {
        "verdict": verdict,
        "reason": reason,
        "learning_gain": gain_mean,
        "threshold": threshold,
        "pooled_ci_low": ci_low,
        "pooled_ci_high": ci_high,
        "pooled_mean": float(pooled_delta["mean_difference"]),
    }


def analyze_learning_report(report: dict[str, Any], metric: str = "mean_step_reward") -> dict[str, Any]:
    runs = report.get("runs") or []
    analysis: dict[str, Any] = {
        "metric": metric,
        "learning_gain": _paired_metric(runs, "learning", "no_learning", metric),
    }
    arms = {run["arm"] for run in runs}
    if POOLED_ARM in arms and "learning" in arms:
        analysis["pooled_minus_current"] = _paired_metric(runs, POOLED_ARM, "learning", metric)
        analysis["decision"] = apply_pooling_decision_rule(analysis)
    if POOLED_ARM in arms and "learning" in arms:
        analysis["pooled_minus_current_last_100"] = _paired_metric(
            runs, POOLED_ARM, "learning", "mean_step_reward_last_100"
        )
    if "learning" in arms and "no_learning" in arms:
        analysis["learning_gain_last_100"] = _paired_metric(
            runs, "learning", "no_learning", "mean_step_reward_last_100"
        )
    analysis["versus_controls"] = [
        _paired_metric(runs, arm, control, name)
        for arm in ("learning", CHANNELS_ARM, *DECISION_ARMS)
        for control in ("learning", *CONTROL_ARMS, UNTRAINED_TWINS.get(arm))
        if arm != control and arm in arms and control in arms
        for name in (metric, f"{metric}_last_100")
    ]
    return analysis


def json_safe(value: Any) -> Any:
    """Replace non-finite floats with ``None`` so reports stay valid JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    return value


def build_report(runs: Sequence[dict[str, Any]], *, seeds: Sequence[int], steps: int, environment: str, arms: Sequence[str]) -> dict[str, Any]:
    report = {
        "schema_version": SCHEMA_VERSION,
        "task": environment,
        "environment": environment,
        "seeds": [int(s) for s in seeds],
        "steps": int(steps),
        "arms": list(arms),
        "preregistered": {
            "issue": 1239,
            "pooling_issue": 1327,
            "primary_endpoint": "mean_step_reward",
            "secondary_endpoint": "alive_count",
            "seeds": list(PREREGISTERED_SEEDS),
            "probe_set": "frozen early live observations, scored at early and late checkpoints",
            "weights_only": "sample chromosome/Chromosome-B prior; Q ignored at action time",
            "learning_pooled": "same as learning, with learning.dqn_spatial_avg_pool=true",
            "learning_channels": "same as learning, with extra observation channels (#1345)",
            "learning_uniform": "Q alone with uniform exploration, the default before #1345",
            "learning_explore": "learning_uniform with exploration drawn from the action weights (#1345)",
            "learning_both": "learning_prior and learning_explore together (#1345)",
            "no_learning_uniform": "learning_uniform with training off (#1345)",
            **{
                arm: f"learning_both with prior_strength={strength:g} (#1345)"
                for arm, strength in WEAK_PRIOR_ARMS.items()
            },
            "no_learning_explore": "learning_explore with training off (#1345)",
            "no_learning_both": "learning_both with training off (#1345)",
            "learning_prior": f"learning_uniform with prior_strength={PRIOR_ARM_STRENGTH:g} on greedy scores (#1345)",
        },
        "runs": list(runs),
        "summary": aggregate_runs(runs, arms=arms),
    }
    report["analysis"] = analyze_learning_report(report)
    return report


def _cell(metric: dict[str, float], width: int, digits: int) -> str:
    """Format a summary mean, or a dash when no run produced the metric."""
    return f"{metric['mean']:{width}.{digits}f}" if metric["n"] else f"{'-':>{width}}"


def _format_diagnostics(report: dict[str, Any], arms: Sequence[str]) -> list[str]:
    """Lines for the #1345 splits: reward source, greedy vs exploratory, gather success, and controls."""
    header = (
        f"{'arm':<23} {'r_decide':>9} {'deaths':>7} {'+decide':>8} {'+death':>8} {'starve':>7} {'combat':>7} {'agents':>7} "
        f"{'greedy':>8} {'r_greedy':>9} {'r_expl':>9} "
        f"{'gr_100':>8} {'r_gr_100':>9} {'r_ex_100':>9} {'gath_ok':>8} {'food':>8}"
    )
    lines = ["", header]
    for arm in arms:
        row = (report.get("summary") or {}).get(arm)
        if not row:
            continue
        lines.append(
            f"{arm:<23} {_cell(row['mean_decision_reward'], 9, 4)} {_cell(row['off_turn_deaths'], 7, 1)} "
            f"{_cell(row['reward_from_decisions'], 8, 4)} {_cell(row['reward_from_off_turn_deaths'], 8, 4)} "
            f"{_cell(row['deaths_starvation'], 7, 1)} {_cell(row['deaths_combat'], 7, 1)} "
            f"{_cell(row['agents_ever_alive'], 7, 1)} "
            f"{_cell(row['greedy_decision_rate'], 8, 3)} {_cell(row['mean_reward_greedy'], 9, 4)} "
            f"{_cell(row['mean_reward_exploratory'], 9, 4)} {_cell(row['greedy_decision_rate_last_100'], 8, 3)} "
            f"{_cell(row['mean_reward_greedy_last_100'], 9, 4)} "
            f"{_cell(row['mean_reward_exploratory_last_100'], 9, 4)} "
            f"{_cell(row['gather_success_rate'], 8, 3)} {_cell(row['food_gathered'], 8, 1)}"
        )
    for pair in (report.get("analysis") or {}).get("versus_controls") or []:
        wins = sum(diff > 0 for diff in pair["paired_differences"])
        lines.append(
            f"{pair['left_arm']} - {pair['right_arm']} {pair['metric']}: {pair['mean_difference']:+.4f} "
            f"[{pair['ci_low']:+.4f}, {pair['ci_high']:+.4f}] wins {wins}/{pair['n']}"
        )
    return lines


def format_summary_table(report: dict[str, Any]) -> str:
    header = (
        f"{'arm':<23} {'agree':>7} {'entropy':>8} {'H_unif':>7} {'def_e':>6} {'def_l':>6} "
        f"{'stores':>7} {'learn':>6} {'trained':>8} {'alive':>6} {'reward':>8} {'last100':>8} "
        f"{'rss_mb':>7} {'ms/step':>8} {'move':>7} {'gather':>7}"
    )
    lines = [
        "DQN learning evaluation harness",
        f"task={report['environment']} steps={report['steps']} seeds={report['seeds']}",
        header,
        "-" * len(header),
    ]
    for arm in report.get("arms") or ARMS:
        row = (report.get("summary") or {}).get(arm)
        if not row:
            continue
        lines.append(
            f"{arm:<23} {row['greedy_agreement']['mean']:7.3f} {row['softmax_entropy']['mean']:8.3f} "
            f"{row['uniform_entropy']:7.3f} {row['probe_greedy_defend_share_early']['mean']:6.3f} "
            f"{row['probe_greedy_defend_share_late']['mean']:6.3f} {row['replay_stores']['mean']:7.1f} "
            f"{row['learn_steps']['mean']:6.1f} {row['trained_agent_fraction']['mean']:8.3f} "
            f"{row['alive_count']['mean']:6.1f} {row['mean_step_reward']['mean']:8.4f} "
            f"{row['mean_step_reward_last_100']['mean']:8.4f} {row['peak_rss_mb']['mean']:7.1f} "
            f"{row['step_time_ms']['mean']:8.2f} {row['move_count']['mean']:7.1f} "
            f"{row['gather_count']['mean']:7.1f}"
        )
    lines.extend(_format_diagnostics(report, report.get("arms") or ARMS))
    analysis = report.get("analysis") or {}
    decision = analysis.get("decision")
    if decision:
        lines.append("")
        lines.append(f"decision={decision['verdict']}: {decision['reason']}")
    return "\n".join(lines)


def parse_seeds(raw: str) -> list[int]:
    seeds = [int(part.strip()) for part in raw.split(",") if part.strip()]
    if not seeds:
        raise ValueError("at least one seed is required")
    return seeds


def parse_arms(raw: str) -> list[str]:
    arms = [part.strip() for part in raw.split(",") if part.strip()]
    unknown = [arm for arm in arms if arm not in KNOWN_ARMS]
    if unknown:
        raise ValueError(f"unknown arms: {unknown}")
    return arms or list(ARMS)


def run_harness(
    *,
    seeds: Sequence[int],
    steps: int,
    environment: str = "development",
    arms: Sequence[str] = ARMS,
    max_probes: int = 32,
    extra_channels: Sequence[str] = (),
) -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="learning-eval-") as tmp:
        for seed in seeds:
            for arm in arms:
                run_dir = str(Path(tmp) / f"{arm}-{seed}")
                Path(run_dir).mkdir(parents=True, exist_ok=True)
                runs.append(
                    run_arm(
                        arm,
                        int(seed),
                        int(steps),
                        environment,
                        run_dir,
                        max_probes=max_probes,
                        extra_channels=extra_channels,
                    )
                )
    report = build_report(runs, seeds=seeds, steps=steps, environment=environment, arms=arms)
    report["extra_channels"] = list(extra_channels)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default=",".join(str(s) for s in PREREGISTERED_SEEDS))
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--environment", default="development")
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--include-pooled", action="store_true", help="Append the #1327 learning_pooled arm")
    parser.add_argument("--include-prior", action="store_true", help="Append the #1345 learning_prior arm")
    parser.add_argument(
        "--include-weak-prior",
        action="store_true",
        help="Append the #1345 learning_both arms with a weaker prior, each also with training off",
    )
    parser.add_argument(
        "--include-explore",
        action="store_true",
        help="Append the #1345 learning_explore and learning_both arms, each also with training off",
    )
    parser.add_argument(
        "--extra-channels", default="", help="Append the learning_channels arm with these comma-separated channels"
    )
    parser.add_argument("--max-probes", type=int, default=32)
    parser.add_argument("--output", default="simulations/learning_eval.json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    arms = parse_arms(args.arms)
    if args.include_pooled and POOLED_ARM not in arms:
        arms.append(POOLED_ARM)
    if args.include_prior and PRIOR_ARM not in arms:
        arms.append(PRIOR_ARM)
    if args.include_explore:
        explore = (EXPLORE_ARM, BOTH_ARM)
        arms.extend(arm for arm in (*explore, *(UNTRAINED_TWINS[arm] for arm in explore)) if arm not in arms)
    if args.include_weak_prior:
        arms.extend(arm for arm in (*WEAK_PRIOR_ARMS, *(UNTRAINED_TWINS[arm] for arm in WEAK_PRIOR_ARMS)) if arm not in arms)
    extra_channels = [name.strip() for name in args.extra_channels.split(",") if name.strip()]
    if extra_channels and CHANNELS_ARM not in arms:
        arms.append(CHANNELS_ARM)
    report = run_harness(
        seeds=parse_seeds(args.seeds),
        steps=int(args.steps),
        environment=args.environment,
        arms=arms,
        max_probes=int(args.max_probes),
        extra_channels=extra_channels,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(json_safe(report), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(format_summary_table(report))
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable, "-m", "scripts.evaluate_dqn_learning", *sys.argv[1:]])
    raise SystemExit(main())
