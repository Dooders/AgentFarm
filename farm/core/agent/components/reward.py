"""
Reward tracking component.

Records the training rewards that ``AgentCore`` already computed and passed to
``behavior.update``. This component does not apply a second reward formula or
write ``agent.total_reward``.
"""

from typing import Dict

from farm.core.agent.config.component_configs import RewardConfig
from farm.core.agent.services import AgentServices

from .base import AgentComponent


class RewardComponent(AgentComponent):
    """
    Tracks training rewards for an agent.

    Responsibilities:
    - Record each training reward after it is passed to ``behavior.update``
    - Track cumulative and step rewards
    - Provide reward history and statistics
    """

    def __init__(self, services: AgentServices, config: RewardConfig):
        """
        Initialize reward component.

        Args:
            services: Agent services
            config: Reward configuration
        """
        super().__init__(services, "RewardComponent")
        self.config = config
        self.cumulative_reward = 0.0
        self.step_reward = 0.0
        self.reward_history: list[float] = []
        self.last_action_reward = 0.0

    def attach(self, core) -> None:
        """Attach to core and initialize reward tracking."""
        super().attach(core)
        self.cumulative_reward = 0.0
        self.step_reward = 0.0
        self.reward_history = []
        self.last_action_reward = 0.0

    def on_step_start(self) -> None:
        """Called at start of step. Training reward is recorded after the action."""
        return

    def on_step_end(self) -> None:
        """Called at end of step. ``AgentCore`` already recorded the training reward."""
        return

    def on_terminate(self) -> None:
        """Called when agent dies. The terminal training reward is recorded once by ``AgentCore``."""
        return

    def record_training_reward(self, reward: float) -> None:
        """Record one training reward that was passed to ``behavior.update``."""
        value = float(reward)
        self.step_reward = value
        self.last_action_reward = value
        self._append_reward(value)
        self._log_debug(f"Recorded training reward: {value:.3f}, cumulative: {self.cumulative_reward:.3f}")

    def add_reward(self, amount: float, reason: str = "") -> None:
        """
        Manually record a reward on this component's history.

        Live agent steps use :meth:`record_training_reward`. This helper does
        not write ``core.total_reward``.

        Args:
            amount: Reward amount to add
            reason: Optional reason for the reward
        """
        value = float(amount)
        self.step_reward = value
        self.last_action_reward = value
        self._append_reward(value)
        if reason:
            self._log_debug(f"Manual reward added: {value:.3f} ({reason})")

    def _append_reward(self, reward: float) -> None:
        """Append a reward to history and keep the history within its limit."""
        self.cumulative_reward += reward
        self.reward_history.append(reward)
        if len(self.reward_history) > self.config.max_history_length:
            self.reward_history = self.reward_history[-self.config.max_history_length :]

    def get_reward_stats(self) -> Dict[str, float]:
        """Get reward statistics for the agent."""
        if not self.reward_history:
            return {
                "cumulative": 0.0,
                "average": 0.0,
                "min": 0.0,
                "max": 0.0,
                "recent_average": 0.0,
            }

        recent_rewards = self.reward_history[-self.config.recent_window :]

        return {
            "cumulative": self.cumulative_reward,
            "average": sum(self.reward_history) / len(self.reward_history),
            "min": min(self.reward_history),
            "max": max(self.reward_history),
            "recent_average": sum(recent_rewards) / len(recent_rewards),
            "last_action": self.last_action_reward,
        }

    def reset_rewards(self) -> None:
        """Reset reward tracking and the agent's recorded cumulative total."""
        self.cumulative_reward = 0.0
        self.step_reward = 0.0
        self.reward_history = []
        self.last_action_reward = 0.0

        if self.core is not None and hasattr(self.core, "state") and self.core.state is not None:
            self.core.state.reset_reward()

        self._log_debug("Reward tracking reset")

    @property
    def current_reward(self) -> float:
        """Get current step reward."""
        return self.step_reward

    @property
    def total_reward(self) -> float:
        """Get cumulative reward."""
        return self.cumulative_reward
