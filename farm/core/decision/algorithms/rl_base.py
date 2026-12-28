"""Base classes for reinforcement learning algorithms.

This module provides abstract base classes and interfaces for integrating
reinforcement learning algorithms with the AgentFarm action system.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Literal, Optional, Union, cast

import numpy as np
import torch

from farm.utils.logging import get_logger

from .base import ActionAlgorithm
from .observation_pack import (
    UnpackingExperience,
    copy_observation,
    pack_observation,
    packed_observations_bit_equal,
    stored_observation,
    unpack_observation,
    unpack_observation_batch,
)

logger = get_logger(__name__)


class RLAlgorithm(ActionAlgorithm, ABC):
    """Abstract base class for reinforcement learning algorithms.

    This class extends ActionAlgorithm with RL-specific methods for experience
    replay, training on batches of experiences, and model management. It provides
    a unified interface for integrating various RL algorithms (PPO, SAC, DQN, etc.)
    with the AgentFarm action selection system.

    Note: This class remains abstract as it doesn't implement ActionAlgorithm methods.
    Concrete RL implementations should inherit from this class and implement all
    required abstract methods.
    """

    def __init__(self, num_actions: int, **kwargs: Any) -> None:
        """Initialize the RL algorithm.

        Args:
            num_actions: Number of possible actions
            **kwargs: Algorithm-specific parameters
        """
        super().__init__(num_actions=num_actions, **kwargs)
        self._step_count = 0

        # Abstract attributes that concrete implementations should define
        self.replay_buffer: Any = None
        self.batch_size: int = 32

    @abstractmethod
    def store_experience(
        self,
        state: Union[np.ndarray, torch.Tensor],
        action: int,
        reward: float,
        next_state: Union[np.ndarray, torch.Tensor],
        done: bool,
        **kwargs: Any,
    ) -> None:
        """Store a single experience in the replay buffer.

        Args:
            state: Current state observation
            action: Action taken
            reward: Reward received
            next_state: Next state observation
            done: Whether the episode ended
            **kwargs: Additional experience data (e.g., log_prob for PPO)
        """
        pass

    @abstractmethod
    def train_on_batch(self, batch: Any, **kwargs: Any) -> Dict[str, float]:
        """Train the algorithm on a batch of experiences.

        Args:
            batch: Batch of experiences (format depends on algorithm)
            **kwargs: Additional training parameters

        Returns:
            Dictionary with training metrics (e.g., loss, value_loss, etc.)
        """
        pass

    @abstractmethod
    def should_train(self) -> bool:
        """Check if the algorithm should train on the current store.

        Concrete wrappers decide warmup and cadence. The Tianshou path trains
        on the first eligible pass once the replay buffer reaches
        ``batch_size``, then every ``train_freq`` stored transitions.

        Returns:
            True if training should occur, False otherwise
        """
        pass

    @abstractmethod
    def get_model_state(self) -> Dict[str, Any]:
        """Get the current model state for saving/checkpointing.

        Returns:
            Dictionary containing model state and training progress
        """
        pass

    @abstractmethod
    def load_model_state(self, state: Dict[str, Any]) -> None:
        """Load a saved model state.

        Args:
            state: Model state dictionary from get_model_state()
        """
        pass

    def update_step_count(self) -> None:
        """Increment the step counter."""
        self._step_count += 1

    @property
    def step_count(self) -> int:
        """Get the current step count."""
        return self._step_count


class ExperienceReplayBuffer(ABC):
    """Abstract base class for experience replay buffers.

    This class defines the interface for experience replay functionality.
    Concrete implementations like SimpleReplayBuffer should inherit from this class
    and implement all required abstract methods.
    """

    @abstractmethod
    def __len__(self) -> int:
        """Return the number of experiences in the buffer."""
        pass

    @abstractmethod
    def append(
        self,
        state: Union[np.ndarray, torch.Tensor],
        action: int,
        reward: float,
        next_state: Union[np.ndarray, torch.Tensor],
        done: bool,
        **kwargs: Any,
    ) -> None:
        """Add an experience to the buffer."""
        pass

    @abstractmethod
    def sample(self, batch_size: int) -> Any:
        """Sample a batch of experiences from the buffer."""
        pass

    @abstractmethod
    def clear(self) -> None:
        """Clear all experiences from the buffer."""
        pass


class SimpleReplayBuffer(ExperienceReplayBuffer):
    """Simple FIFO experience replay buffer."""

    def __init__(self, max_size: int = 10000):
        """Initialize the replay buffer.

        Args:
            max_size: Maximum number of experiences to store
        """
        self.max_size = max_size
        self.buffer: list = []
        self.position = 0

    def __len__(self) -> int:
        return len(self.buffer)

    def append(
        self,
        state: Union[np.ndarray, torch.Tensor],
        action: int,
        reward: float,
        next_state: Union[np.ndarray, torch.Tensor],
        done: bool,
        **kwargs: Any,
    ) -> None:
        """Add an experience to the buffer."""
        experience = {
            "state": state,
            "action": action,
            "reward": reward,
            "next_state": next_state,
            "done": done,
            **kwargs,
        }

        if len(self.buffer) < self.max_size:
            self.buffer.append(experience)
        else:
            self.buffer[self.position] = experience

        self.position = (self.position + 1) % self.max_size

    def sample(self, batch_size: int) -> Dict[str, Union[list, np.ndarray]]:
        """Sample a batch of experiences."""
        if len(self.buffer) < batch_size:
            raise ValueError(
                f"Not enough experiences in buffer ({len(self.buffer)}) for batch size {batch_size}"
            )

        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch: Dict[str, Union[list, np.ndarray]] = {
            key: [] for key in self.buffer[0].keys()
        }

        for idx in indices:
            for key, value in self.buffer[idx].items():
                # At this point, all values are still lists
                cast(list, batch[key]).append(value)

        # Convert lists to appropriate arrays
        for key in batch:
            if key in ["state", "next_state"]:
                batch[key] = np.array(batch[key])
            elif key in ["action", "done"]:
                batch[key] = np.array(batch[key])
            elif key == "reward":
                batch[key] = np.array(batch[key], dtype=np.float32)
            else:
                # Keep other keys as lists or convert to numpy arrays
                try:
                    batch[key] = np.array(batch[key])
                except Exception:
                    pass  # Keep as list if conversion fails

        return batch

    def clear(self) -> None:
        """Clear all experiences."""
        self.buffer.clear()
        self.position = 0


class PrioritizedReplayBuffer(ExperienceReplayBuffer):
    """Experience replay buffer with Prioritized Experience Replay (PER).

    Implements the proportional variant of PER from Schaul et al. (2015)
    (https://arxiv.org/abs/1511.05952).

    Transitions are sampled with probability proportional to ``priority^alpha``.
    Importance-sampling (IS) weights are returned to correct for the introduced bias.
    The IS exponent ``beta`` can be annealed toward 1.0 over training to remove bias
    gradually.

    When ``replay_strategy`` is ``"uniform"`` the buffer degrades gracefully to
    uniform sampling instead of priority-based sampling while preserving the same
    sample API as prioritized replay, including returned ``indices`` and
    ``is_weights`` fields for consistency.

    Args:
        max_size: Maximum number of experiences to store.
        alpha: Exponent that controls how much prioritisation is used
            (0 = uniform, 1 = full prioritisation).
        beta_start: Initial exponent for IS weight correction (0 = no correction,
            1 = full correction).
        beta_end: Final value of ``beta`` reached after ``beta_steps`` updates.
        beta_steps: Number of ``update_beta`` calls over which ``beta`` anneals
            from ``beta_start`` to ``beta_end``.
        epsilon: Small constant added to priorities to ensure every transition
            has a non-zero sampling probability.
        replay_strategy: ``"prioritized"`` (default) or ``"uniform"`` for
            ablation / debugging.
    """

    def __init__(
        self,
        max_size: int = 10000,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_end: float = 1.0,
        beta_steps: int = 100_000,
        epsilon: float = 1e-6,
        replay_strategy: Literal["prioritized", "uniform"] = "prioritized",
    ) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        if not 0.0 <= beta_start <= 1.0:
            raise ValueError(f"beta_start must be in [0, 1], got {beta_start}")
        if not 0.0 <= beta_end <= 1.0:
            raise ValueError(f"beta_end must be in [0, 1], got {beta_end}")
        if beta_steps <= 0:
            raise ValueError(f"beta_steps must be positive, got {beta_steps}")
        if epsilon <= 0:
            raise ValueError(f"epsilon must be positive, got {epsilon}")
        if replay_strategy not in ("prioritized", "uniform"):
            raise ValueError(
                f"replay_strategy must be 'prioritized' or 'uniform', got {replay_strategy!r}"
            )

        self.max_size = max_size
        self.alpha = alpha
        self.beta = beta_start
        self.beta_start = beta_start
        self.beta_end = beta_end
        self.beta_steps = beta_steps
        self.epsilon = epsilon
        self.replay_strategy = replay_strategy

        self.buffer: List[Dict[str, Any]] = []
        self.priorities: np.ndarray = np.zeros(max_size, dtype=np.float64)
        self.position = 0
        self._beta_step_count = 0
        self._obs_shape: Optional[tuple] = None
        self._next_aliased: np.ndarray = np.zeros(max_size, dtype=bool)

    # ------------------------------------------------------------------
    # ExperienceReplayBuffer interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.buffer)

    @staticmethod
    def _copy_observation(value: Union[np.ndarray, torch.Tensor, Any]) -> np.ndarray:
        """Return an owned contiguous float32 snapshot of an observation."""
        return copy_observation(value)

    def _ensure_obs_shape_tuple(self, shape: tuple[int, ...]) -> None:
        """Record or validate the observation shape stored by this buffer."""
        if self._obs_shape is None:
            self._obs_shape = shape
            return
        if shape != self._obs_shape:
            raise ValueError(
                f"observation shape {shape} does not match replay buffer shape {self._obs_shape}"
            )

    def _maybe_alias_previous_next_state(self, index: int, packed_state: Any) -> None:
        """Share ``state`` as the previous transition's ``next_state`` when consecutive."""
        n = len(self.buffer)
        if n < 2 or self.max_size < 2:
            return
        if n < self.max_size:
            previous = index - 1
            if previous < 0:
                return
        else:
            previous = (index - 1) % self.max_size
        previous_experience = self.buffer[previous]
        if previous_experience["done"]:
            return
        previous_next = stored_observation(previous_experience, "next_state")
        if not packed_observations_bit_equal(previous_next, packed_state):
            return
        self._next_aliased[previous] = True
        previous_experience["next_state"] = stored_observation(self.buffer[index], "state")

    def append(
        self,
        state: Union[np.ndarray, torch.Tensor],
        action: int,
        reward: float,
        next_state: Union[np.ndarray, torch.Tensor],
        done: bool,
        **kwargs: Any,
    ) -> None:
        """Add an experience to the buffer.

        Observations are packed into owned compact storage so later caller
        mutations cannot rewrite historical transitions. When a non-terminal
        ``next_state`` is bit-identical to the following stored ``state``, the
        buffer keeps a single packed copy and aliases ``next_state``.

        New transitions are assigned the current maximum priority (or 1.0 if
        the buffer is empty) so that they are sampled at least once.
        """
        self._append(None, state, action, reward, next_state, done, **kwargs)

    def _append(
        self,
        priority: float | None,
        /,
        state: np.ndarray | torch.Tensor,
        action: int,
        reward: float,
        next_state: np.ndarray | torch.Tensor,
        done: bool,
        **kwargs: Any,
    ) -> None:
        packed_state = pack_observation(state)
        packed_next = pack_observation(next_state)
        filled = len(self.buffer)
        wrapping = filled == self.max_size
        index = self.position if wrapping else filled

        if wrapping:
            previous = (index - 1) % self.max_size
            # Packed objects own their memory, so an aliased next_state keeps
            # the previous packed snapshot even after this slot is overwritten.
            self._next_aliased[previous] = False

        if packed_next.shape != packed_state.shape:
            raise ValueError(
                f"next_state shape {packed_next.shape} does not match state shape {packed_state.shape}"
            )
        self._ensure_obs_shape_tuple(packed_state.shape)

        self._next_aliased[index] = False
        experience = UnpackingExperience(
            {
                "state": packed_state,
                "action": action,
                "reward": reward,
                "next_state": packed_next,
                "done": done,
                **kwargs,
            }
        )

        if priority is None:
            priority = float(self.priorities[:filled].max()) if filled else 1.0
        if wrapping:
            self.buffer[index] = experience
        else:
            self.buffer.append(experience)

        self._maybe_alias_previous_next_state(index, packed_state)
        self.priorities[index] = priority
        self.position = (index + 1) % self.max_size

    def sample(self, batch_size: int) -> Dict[str, Any]:
        """Sample a batch of experiences.

        Both strategies (``"prioritized"`` and ``"uniform"``) always include the
        following extra keys in the returned batch:

        * ``"indices"`` – 1-D integer array of sampled buffer indices, needed
          to call :meth:`update_priorities` after computing TD errors.
        * ``"is_weights"`` – 1-D float32 array of importance-sampling weights
          (normalised to ``[0, 1]``), to be multiplied into the loss.

        When ``replay_strategy`` is ``"uniform"``, ``"is_weights"`` contains all
        1.0 values (no bias correction needed).  When ``replay_strategy`` is
        ``"prioritized"``, weights are computed as
        ``(N * P(i))^{-beta} / max_j(w_j)`` to down-weight over-represented
        high-priority transitions.

        Optional fields stored via ``append(..., **kwargs)`` are taken from the
        union of keys in the sampled entries. A missing value is filled with
        ``None`` so every returned field stays aligned with ``batch["indices"]``.

        Args:
            batch_size: Number of transitions to sample.

        Returns:
            Batch dictionary as described above.

        Raises:
            ValueError: If the buffer contains fewer experiences than
                ``batch_size``.
        """
        if len(self.buffer) < batch_size:
            raise ValueError(
                f"Not enough experiences in buffer ({len(self.buffer)}) for batch size {batch_size}"
            )

        n = len(self.buffer)
        if self.replay_strategy == "uniform":
            indices = np.random.choice(n, batch_size, replace=False)
            is_weights = np.ones(batch_size, dtype=np.float32)
        else:
            priorities = self.priorities[:n]
            probs = priorities ** self.alpha
            probs /= probs.sum()

            indices = np.random.choice(n, batch_size, replace=False, p=probs)
            # IS weights: w_i = (N * P(i))^{-beta} / max_j w_j
            weights = (n * probs[indices]) ** (-self.beta)
            is_weights = (weights / weights.max()).astype(np.float32)

        sampled_entries = [self.buffer[int(idx)] for idx in indices]
        packed_states = [stored_observation(entry, "state") for entry in sampled_entries]
        packed_next_states = [stored_observation(entry, "next_state") for entry in sampled_entries]
        batch: Dict[str, Any] = {
            "state": unpack_observation_batch(packed_states),
            "next_state": unpack_observation_batch(packed_next_states),
        }
        extra_keys = []
        seen_keys = {"state", "next_state"}
        for entry in sampled_entries:
            for key in entry:
                if key not in seen_keys:
                    extra_keys.append(key)
                    seen_keys.add(key)
        for key in extra_keys:
            batch[key] = [entry[key] if key in entry else None for entry in sampled_entries]

        # Convert lists to arrays (mirrors SimpleReplayBuffer behaviour)
        for key in extra_keys:
            if key in ("action", "done"):
                batch[key] = np.array(batch[key])
            elif key == "reward":
                batch[key] = np.array(batch[key], dtype=np.float32)
            else:
                try:
                    batch[key] = np.array(batch[key])
                except Exception:
                    pass  # Keep as list if conversion fails

        batch["indices"] = indices
        batch["is_weights"] = is_weights
        return batch

    def clear(self) -> None:
        """Clear all experiences and reset priorities."""
        self.buffer.clear()
        self.priorities[:] = 0.0
        self.position = 0
        self._beta_step_count = 0
        self.beta = self.beta_start
        self._obs_shape = None
        self._next_aliased[:] = False

    # ------------------------------------------------------------------
    # PER-specific API
    # ------------------------------------------------------------------

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray) -> None:
        """Update transition priorities from TD errors.

        Should be called after each training step using the ``"indices"`` key
        returned by :meth:`sample`.

        Args:
            indices: 1-D integer array of buffer indices (from the ``"indices"``
                key returned by :meth:`sample`).
            td_errors: 1-D array of absolute TD errors for the corresponding
                transitions. Scalar values and shapes that broadcast against
                ``indices`` are accepted.
        """
        indices_arr = np.asarray(indices, dtype=np.int64).reshape(-1)
        if indices_arr.size == 0:
            return

        td_errors_arr = np.asarray(td_errors, dtype=np.float64)
        try:
            td_errors_arr = np.broadcast_to(td_errors_arr, indices_arr.shape)
        except ValueError as exc:
            raise ValueError(
                f"td_errors shape {td_errors_arr.shape} is not broadcastable to "
                f"indices shape {indices_arr.shape}"
            ) from exc

        new_priorities = np.abs(td_errors_arr) + self.epsilon
        for idx, priority in zip(indices_arr, new_priorities):
            self.priorities[idx] = float(priority)

    def update_beta(self) -> float:
        """Anneal ``beta`` by one step toward ``beta_end``.

        Call this once per training iteration (not per gradient step).

        Returns:
            The updated ``beta`` value.
        """
        self._beta_step_count += 1
        fraction = min(1.0, self._beta_step_count / self.beta_steps)
        self.beta = self.beta_start + fraction * (self.beta_end - self.beta_start)
        return self.beta

    def diagnostics(self) -> Dict[str, float]:
        """Return a snapshot of internal priority statistics for logging.

        Returns:
            Dictionary with keys: ``priority_min``, ``priority_max``,
            ``priority_mean``, ``beta``, ``buffer_size``.
        """
        n = len(self.buffer)
        if n == 0:
            return {
                "priority_min": 0.0,
                "priority_max": 0.0,
                "priority_mean": 0.0,
                "beta": self.beta,
                "buffer_size": 0,
            }
        priorities = self.priorities[:n]
        return {
            "priority_min": float(priorities.min()),
            "priority_max": float(priorities.max()),
            "priority_mean": float(priorities.mean()),
            "beta": self.beta,
            "buffer_size": n,
        }

    def get_transfer_slice(self, max_size: int) -> Dict[str, Any]:
        """Extract a bounded, deterministic slice of the replay buffer for transfer.

        Returns a size-capped subset of experiences and their priorities that can
        be loaded into a child's buffer. Selection is the most-recent ``max_size``
        transitions in chronological insertion order, which is inherently
        deterministic and reproducible under ``PYTHONHASHSEED=0``.

        When the buffer contains fewer than ``max_size`` experiences, the entire
        buffer is returned.

        Args:
            max_size: Maximum number of experiences to include in the slice.
                Must be positive.

        Returns:
            Dictionary with keys:
                * ``"experiences"`` – List of experience dictionaries (each
                  containing ``state``, ``action``, ``reward``, ``next_state``,
                  ``done``, and any additional kwargs stored with the transition).
                * ``"priorities"`` – 1-D float64 array of priorities corresponding
                  to each experience.
                * ``"metadata"`` – Dictionary with ``"alpha"``, ``"epsilon"``,
                  ``"replay_strategy"`` to validate compatibility during load.

        Raises:
            ValueError: If ``max_size`` is not positive.

        Example:
            >>> buffer = PrioritizedReplayBuffer(max_size=1000)
            >>> # ... add experiences ...
            >>> slice_data = buffer.get_transfer_slice(max_size=100)
            >>> # Transfer to child buffer
            >>> child_buffer = PrioritizedReplayBuffer(max_size=1000)
            >>> child_buffer.load_transfer_slice(slice_data)
        """
        if max_size <= 0:
            raise ValueError(f"max_size must be positive, got {max_size}")

        n = len(self.buffer)
        if n == 0:
            return {
                "experiences": [],
                "priorities": np.array([], dtype=np.float64),
                "metadata": {
                    "alpha": self.alpha,
                    "epsilon": self.epsilon,
                    "replay_strategy": self.replay_strategy,
                },
            }

        # Select most recent K experiences (deterministic, chronological order)
        # When buffer is circular and has wrapped, most-recent means taking the
        # last K in insertion order.
        slice_size = min(n, max_size)

        # Compute starting index for the slice
        # If buffer has not wrapped (n < max_size), take the last slice_size items
        # If buffer has wrapped, position points to the next insertion slot,
        # so we take slice_size items ending just before position
        if n < self.max_size:
            # Buffer has not wrapped yet
            start_idx = max(0, n - slice_size)
            indices = list(range(start_idx, n))
        else:
            # Buffer has wrapped, position is the oldest item
            # Most recent items are the slice_size items before position (wrapping around)
            indices = [
                (self.position - slice_size + i) % self.max_size
                for i in range(slice_size)
            ]

        # Deep-copy experiences to avoid aliasing issues. Packed observations
        # unpack to owned float32 arrays so checkpoint/transfer formats stay
        # unchanged.
        experiences = []
        for idx in indices:
            exp = self.buffer[idx]
            raw_entry = exp.data if isinstance(exp, UnpackingExperience) else exp
            exp_copy = {}
            for key, value in raw_entry.items():
                if key in ("state", "next_state"):
                    exp_copy[key] = unpack_observation(stored_observation(exp, key))
                elif isinstance(value, (np.ndarray, torch.Tensor)):
                    exp_copy[key] = value.copy() if isinstance(value, np.ndarray) else value.clone()
                else:
                    exp_copy[key] = value
            experiences.append(exp_copy)

        # Extract corresponding priorities
        priorities = np.array([self.priorities[idx] for idx in indices], dtype=np.float64)

        return {
            "experiences": experiences,
            "priorities": priorities,
            "metadata": {
                "alpha": self.alpha,
                "epsilon": self.epsilon,
                "replay_strategy": self.replay_strategy,
            },
        }

    def load_transfer_slice(self, slice_data: Dict[str, Any]) -> None:
        """Load a transfer slice into this buffer.

        Accepts the output of :meth:`get_transfer_slice` and populates this buffer
        with the transferred experiences and priorities. The buffer must be empty
        before loading (enforced to prevent accidental data loss).

        The slice metadata (``alpha``, ``epsilon``, ``replay_strategy``) is validated
        for compatibility with this buffer's settings. Mismatches trigger a warning
        but do not block the load, since downstream code may override these values.

        Args:
            slice_data: Dictionary returned by :meth:`get_transfer_slice`, with
                keys ``"experiences"``, ``"priorities"``, and ``"metadata"``.

        Raises:
            ValueError: If the buffer is not empty, or if the slice data is
                malformed (missing keys, mismatched lengths).

        Example:
            >>> parent_buffer = PrioritizedReplayBuffer(max_size=1000)
            >>> # ... parent adds experiences ...
            >>> slice_data = parent_buffer.get_transfer_slice(max_size=100)
            >>> child_buffer = PrioritizedReplayBuffer(max_size=1000)
            >>> child_buffer.load_transfer_slice(slice_data)
        """
        if len(self.buffer) > 0:
            raise ValueError(
                "Buffer must be empty before loading a transfer slice. "
                "Call clear() first if intentional."
            )

        # Validate slice_data structure
        if not isinstance(slice_data, dict):
            raise ValueError("slice_data must be a dictionary")
        required_keys = {"experiences", "priorities", "metadata"}
        if not required_keys.issubset(slice_data.keys()):
            raise ValueError(
                f"slice_data missing required keys. Expected {required_keys}, "
                f"got {set(slice_data.keys())}"
            )

        experiences = slice_data["experiences"]
        priorities = slice_data["priorities"]
        metadata = slice_data["metadata"]

        if not isinstance(experiences, list):
            raise ValueError("experiences must be a list")
        if not isinstance(priorities, np.ndarray):
            raise ValueError("priorities must be a numpy array")
        if len(experiences) != len(priorities):
            raise ValueError(
                f"experiences and priorities length mismatch: "
                f"{len(experiences)} vs {len(priorities)}"
            )

        # Validate metadata compatibility (warn but don't block)
        if metadata.get("alpha") != self.alpha:
            logger.warning(
                "replay_buffer_transfer_alpha_mismatch",
                parent_alpha=metadata.get("alpha"),
                child_alpha=self.alpha,
            )
        if metadata.get("epsilon") != self.epsilon:
            logger.warning(
                "replay_buffer_transfer_epsilon_mismatch",
                parent_epsilon=metadata.get("epsilon"),
                child_epsilon=self.epsilon,
            )
        if metadata.get("replay_strategy") != self.replay_strategy:
            logger.warning(
                "replay_buffer_transfer_strategy_mismatch",
                parent_strategy=metadata.get("replay_strategy"),
                child_strategy=self.replay_strategy,
            )

        # Load experiences into ring storage with their original priorities.
        core_keys = {"state", "action", "reward", "next_state", "done"}
        for exp, priority in zip(experiences, priorities):
            extra = {key: value for key, value in exp.items() if key not in core_keys}
            self._append(
                float(priority),
                exp["state"],
                exp["action"],
                exp["reward"],
                exp["next_state"],
                exp["done"],
                **extra,
            )

    def export_ring_state(self) -> Dict[str, Any]:
        """Serialize the live ring, including packed observations and the write cursor.

        Unlike :meth:`get_transfer_slice`, this keeps slot order, aliases, and
        ``position`` so a restored buffer samples the same indices as the
        original. Observations stay in the packed representation from
        :mod:`farm.core.decision.algorithms.observation_pack`.
        """
        entries: List[Dict[str, Any]] = []
        for index, experience in enumerate(self.buffer):
            raw = experience.data if isinstance(experience, UnpackingExperience) else experience
            packed_state = raw["state"]
            if not hasattr(packed_state, "shape"):
                packed_state = pack_observation(packed_state)
            aliased = bool(self._next_aliased[index])
            item: Dict[str, Any] = {
                key: value for key, value in raw.items() if key not in ("state", "next_state")
            }
            item["state"] = packed_state
            item["next_aliased"] = aliased
            if not aliased:
                packed_next = raw["next_state"]
                if not hasattr(packed_next, "shape"):
                    packed_next = pack_observation(packed_next)
                item["next_state"] = packed_next
            entries.append(item)
        return {
            "format": "packed_ring_v1",
            "max_size": int(self.max_size),
            "position": int(self.position),
            "entries": entries,
            "priorities": self.priorities[: len(self.buffer)].tolist(),
            "next_aliased": [bool(flag) for flag in self._next_aliased[: len(self.buffer)]],
            "beta": float(self.beta),
            "beta_step_count": int(self._beta_step_count),
            "alpha": float(self.alpha),
            "epsilon": float(self.epsilon),
            "replay_strategy": self.replay_strategy,
            "obs_shape": list(self._obs_shape) if self._obs_shape is not None else None,
        }

    def load_ring_state(self, ring_state: Dict[str, Any]) -> None:
        """Restore a payload produced by :meth:`export_ring_state`."""
        if not isinstance(ring_state, dict):
            raise ValueError("ring_state must be a dictionary")
        entries = ring_state.get("entries")
        if not isinstance(entries, list):
            raise ValueError("ring_state entries must be a list")
        if len(entries) > self.max_size:
            raise ValueError(
                f"ring_state has {len(entries)} entries but buffer max_size is {self.max_size}"
            )

        restored: List[UnpackingExperience] = []
        obs_shape = None
        for index, raw in enumerate(entries):
            if not isinstance(raw, dict) or "state" not in raw or "action" not in raw:
                raise ValueError(f"ring entry at index {index} is missing required fields")
            packed_state = raw["state"]
            if not hasattr(packed_state, "shape"):
                packed_state = pack_observation(unpack_observation(packed_state))
            if obs_shape is None:
                obs_shape = tuple(int(dim) for dim in packed_state.shape)
            elif tuple(int(dim) for dim in packed_state.shape) != obs_shape:
                raise ValueError(f"ring entry at index {index} has mismatched observation shape")
            aliased = bool(raw.get("next_aliased", False))
            packed_next = packed_state if aliased else raw.get("next_state")
            if packed_next is None:
                raise ValueError(f"ring entry at index {index} is missing next_state")
            if not hasattr(packed_next, "shape"):
                packed_next = pack_observation(unpack_observation(packed_next))
            extra = {
                key: value
                for key, value in raw.items()
                if key not in {"state", "action", "reward", "next_state", "done", "next_aliased"}
            }
            restored.append(
                UnpackingExperience(
                    {
                        "state": packed_state,
                        "action": raw["action"],
                        "reward": raw["reward"],
                        "next_state": packed_next,
                        "done": raw["done"],
                        **extra,
                    }
                )
            )

        self.clear()
        self.buffer = restored
        if obs_shape is not None:
            self._obs_shape = obs_shape
        n = len(self.buffer)
        raw_priorities = ring_state.get("priorities", [])
        priorities = np.asarray(raw_priorities, dtype=np.float64).reshape(-1)
        if priorities.shape[0] != n:
            raise ValueError(
                f"ring_state priorities length {priorities.shape[0]} does not match entries {n}"
            )
        self.priorities[:n] = priorities
        aliased_flags = ring_state.get("next_aliased")
        if isinstance(aliased_flags, list) and len(aliased_flags) == n:
            self._next_aliased[:n] = np.asarray(aliased_flags, dtype=bool)
        else:
            for index, raw in enumerate(entries):
                self._next_aliased[index] = bool(raw.get("next_aliased", False))
        for index, experience in enumerate(self.buffer):
            if self._next_aliased[index] and n > 0:
                raw_next = self.buffer[(index + 1) % n]
                packed_next = (
                    raw_next.data["state"] if isinstance(raw_next, UnpackingExperience) else raw_next["state"]
                )
                if isinstance(experience, UnpackingExperience):
                    experience.data["next_state"] = packed_next
                else:
                    experience["next_state"] = packed_next
        position = ring_state.get("position")
        self.position = int(position) % self.max_size if position is not None else (n % self.max_size)
        if ring_state.get("beta") is not None:
            self.beta = float(ring_state["beta"])
        if ring_state.get("beta_step_count") is not None:
            self._beta_step_count = int(ring_state["beta_step_count"])
        if ring_state.get("replay_strategy") in ("uniform", "prioritized"):
            self.replay_strategy = ring_state["replay_strategy"]
