"""Pydantic-based configuration system for action modules.

This module provides a unified configuration system using Pydantic for validation
and type safety. It reduces duplication by providing a base DQN configuration
that can be extended by specific action modules with only their unique parameters.
"""

from typing import Any, Dict, List, Optional, TypeVar

from pydantic import BaseModel, Field, field_validator

# Live DecisionModule training cannot run these algorithms correctly.
# Refuse them until Double DQN, an on-policy collector, and a matching
# continuous-action trainer exist.
UNSUPPORTED_DECISION_ALGORITHMS = {
    "ddqn": (
        "Double DQN is not implemented on the live Tianshou path; "
        "the current dqn trainer is vanilla one-step DQN"
    ),
    "ppo": (
        "PPO is on-policy and cannot train from the DQN replay buffer"
    ),
    "a2c": (
        "A2C is on-policy and cannot train from the DQN replay buffer"
    ),
    "sac": (
        "SAC cannot train on the live discrete replay path"
    ),
    "ddpg": (
        "DDPG cannot construct or train on the live discrete path"
    ),
}


def refuse_unsupported_algorithm(algorithm_type: str) -> None:
    """Raise ``ValueError`` when ``algorithm_type`` is a refused live algorithm."""
    reason = UNSUPPORTED_DECISION_ALGORITHMS.get(algorithm_type)
    if reason is None:
        return
    raise ValueError(
        f"algorithm_type={algorithm_type!r} is refused: {reason}. "
        "Use algorithm_type='dqn' until a correct trainer exists."
    )


class BaseDQNConfig(BaseModel):
    """Base configuration for all DQN-based action modules.

    This class provides sensible defaults for all DQN parameters and can be
    extended by specific action modules to add their unique parameters.

    Attributes:
        target_update_freq: Frequency of hard target network updates in Tianshou DQN
        memory_size: Maximum size of experience replay buffer
        learning_rate: Learning rate for the Adam optimizer
        gamma: Discount factor for future rewards
        epsilon_start: Initial exploration rate for epsilon-greedy strategy
        epsilon_min: Minimum exploration rate
        epsilon_decay: Decay rate for exploration (multiplied each step)
        dqn_hidden_size: Number of neurons in hidden layers
        dqn_spatial_avg_pool: If true, pool the spatial feature map to 4x4 before the Q-head
        batch_size: Number of experiences to sample for training
        tau: Legacy soft update parameter (0 < tau < 1); ignored by Tianshou DQN
        seed: Random seed for reproducibility
    """

    # Core DQN parameters
    target_update_freq: int = Field(
        default=100, description="Frequency of hard target network updates"
    )
    memory_size: int = Field(
        default=2000, description="Maximum size of experience replay buffer"
    )
    learning_rate: float = Field(
        default=0.001, description="Learning rate for the Adam optimizer"
    )
    gamma: float = Field(default=0.95, description="Discount factor for future rewards")
    epsilon_start: float = Field(
        default=1.0, description="Initial exploration rate for epsilon-greedy strategy"
    )
    epsilon_min: float = Field(default=0.01, description="Minimum exploration rate")
    epsilon_decay: float = Field(
        default=0.995, description="Decay rate for exploration (multiplied each step)"
    )
    dqn_hidden_size: int = Field(
        default=24, description="Number of neurons in hidden layers"
    )
    dqn_spatial_avg_pool: bool = Field(
        default=False,
        description=(
            "If true, apply 4x4 adaptive average pooling to the spatial DQN "
            "feature map before the wide Linear layer. Default false keeps "
            "the measured unpooled flatten."
        ),
    )
    batch_size: int = Field(
        default=32, description="Number of experiences to sample for training"
    )
    tau: float = Field(
        default=0.005,
        description="Legacy soft update parameter (0 < tau < 1); ignored by Tianshou DQN",
    )
    seed: Optional[int] = Field(
        default=None, description="Random seed for reproducibility"
    )

    @field_validator("tau")
    @classmethod
    def validate_tau(cls, v):
        """Validate tau is between 0 and 1."""
        if not 0 < v < 1:
            raise ValueError("tau must be between 0 and 1")
        return v

    @field_validator("gamma")
    @classmethod
    def validate_gamma(cls, v):
        """Validate gamma is between 0 and 1."""
        if not 0 <= v <= 1:
            raise ValueError("gamma must be between 0 and 1")
        return v

    @field_validator("epsilon_start", "epsilon_min")
    @classmethod
    def validate_epsilon(cls, v):
        """Validate epsilon values are between 0 and 1."""
        if not 0 <= v <= 1:
            raise ValueError("epsilon values must be between 0 and 1")
        return v

    @field_validator("epsilon_decay")
    @classmethod
    def validate_epsilon_decay(cls, v):
        """Validate epsilon decay is between 0 and 1."""
        if not 0 < v <= 1:
            raise ValueError("epsilon_decay must be between 0 and 1")
        return v

    @field_validator("learning_rate")
    @classmethod
    def validate_learning_rate(cls, v):
        """Validate learning rate is positive."""
        if v <= 0:
            raise ValueError("learning_rate must be > 0")
        return v

    @field_validator("memory_size")
    @classmethod
    def validate_memory_size(cls, v):
        """Validate memory size is positive."""
        if v <= 0:
            raise ValueError("memory_size must be > 0")
        return v


class DecisionConfig(BaseDQNConfig):
    """Configuration for select action module.

    Extends BaseDQNConfig with selection-specific parameters for action prioritization.
    """

    prior_strength: float = Field(
        default=0.1,
        ge=0.0,
        allow_inf_nan=False,
        description="DQN greedy score bonus: prior_strength * log(action weight); 0 disables the prior",
    )
    explore_by_action_weight: bool = Field(
        default=True,
        description=(
            "Draw DQN exploration steps in proportion to the action weights; False draws them uniformly. "
            "Independent of prior_strength, which only affects greedy steps"
        ),
    )

    # Base action weights
    move_weight: float = Field(
        default=0.3, description="Base probability weight for move actions"
    )
    gather_weight: float = Field(
        default=0.3, description="Base probability weight for gather actions"
    )
    share_weight: float = Field(
        default=0.15, description="Base probability weight for share actions"
    )
    attack_weight: float = Field(
        default=0.1, description="Base probability weight for attack actions"
    )
    reproduce_weight: float = Field(
        default=0.15, description="Base probability weight for reproduce actions"
    )

    # Algorithm selection (traditional ML path)
    algorithm_type: str = Field(
        default="dqn",
        description=(
            "Action algorithm type: one of ['dqn','mlp','svm','random_forest','gradient_boost','naive_bayes','knn','fallback']. "
            "ddqn, ppo, a2c, sac, and ddpg are refused until correct trainers exist."
        ),
    )
    algorithm_params: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional parameters for algorithm constructor",
    )

    # RL algorithm configuration
    rl_state_dim: int = Field(
        default=8, description="State dimension for RL algorithms"
    )
    rl_buffer_size: int = Field(
        default=2000, description="Experience replay buffer size for RL algorithms"
    )
    rl_batch_size: int = Field(
        default=32, description="Batch size for RL algorithm training"
    )
    rl_train_freq: int = Field(
        default=4, description="How often to train RL algorithms (every N steps)"
    )

    # Prioritized Experience Replay (PER) configuration
    replay_strategy: str = Field(
        default="uniform",
        description="Replay sampling strategy: 'uniform' (default) or 'prioritized'",
    )
    per_alpha: float = Field(
        default=0.6,
        description="PER exponent controlling prioritisation strength (0=uniform, 1=full)",
    )
    per_beta_start: float = Field(
        default=0.4,
        description="Initial IS-weight correction exponent for PER annealing",
    )
    per_beta_end: float = Field(
        default=1.0,
        description="Final IS-weight correction exponent (reached after per_beta_steps updates)",
    )
    per_beta_steps: int = Field(
        default=100_000,
        description="Number of update_beta() calls over which beta anneals from per_beta_start to per_beta_end",
    )
    per_epsilon: float = Field(
        default=1e-6,
        description="Small stability floor added to priorities to avoid zero-probability transitions",
    )
    feature_engineering: List[str] = Field(
        default_factory=list, description="Optional feature engineering flags"
    )
    ensemble_size: int = Field(
        default=1, description="Optional ensemble size for algorithms that support it"
    )
    use_exploration_bonus: bool = Field(
        default=True,
        description="If true, add small exploration bonus to probabilities",
    )

    # State-based multipliers
    move_mult_no_resources: float = Field(
        default=1.5, description="Multiplier for move when no resources nearby"
    )
    gather_mult_low_resources: float = Field(
        default=1.5, description="Multiplier for gather when resources are low"
    )
    share_mult_wealthy: float = Field(
        default=1.3, description="Multiplier for share when agent is wealthy"
    )
    share_mult_poor: float = Field(
        default=0.5, description="Multiplier for share when agent is poor"
    )
    attack_mult_desperate: float = Field(
        default=1.4, description="Multiplier for attack when desperate (starving)"
    )
    attack_mult_stable: float = Field(
        default=0.6, description="Multiplier for attack when stable"
    )
    reproduce_mult_wealthy: float = Field(
        default=1.4, description="Multiplier for reproduce when wealthy"
    )
    reproduce_mult_poor: float = Field(
        default=0.3, description="Multiplier for reproduce when poor"
    )

    # Thresholds
    attack_starvation_threshold: float = Field(
        default=0.5, description="Threshold for desperate attack behavior"
    )
    attack_defense_threshold: float = Field(
        default=0.3, description="Threshold for defensive attack behavior"
    )
    reproduce_resource_threshold: float = Field(
        default=0.7, description="Threshold for reproduction resource requirements"
    )

    # Curriculum learning. Empty list and None are equivalent: AgentCore treats
    # both as "no curriculum" and leaves every action enabled.
    curriculum_phases: Optional[List[Dict[str, Any]]] = Field(
        default_factory=list,
        description=(
            "List of curriculum learning phases with restricted action sets. "
            "An empty list and None both mean no curriculum (every action stays enabled). "
            "SimulationConfig.curriculum.curriculum_phases defaults to [] and is copied here."
        ),
    )

    @field_validator(
        "move_weight",
        "gather_weight",
        "share_weight",
        "attack_weight",
        "reproduce_weight",
    )
    @classmethod
    def validate_weights(cls, v):
        """Validate weights are non-negative."""
        if v < 0:
            raise ValueError("weights must be non-negative")
        return v

    @field_validator("replay_strategy")
    @classmethod
    def validate_replay_strategy(cls, v):
        """Validate replay strategy is one of the supported values."""
        if v not in ("uniform", "prioritized"):
            raise ValueError("replay_strategy must be 'uniform' or 'prioritized'")
        return v

    @field_validator("per_alpha", "per_beta_start", "per_beta_end")
    @classmethod
    def validate_per_exponents(cls, v):
        """Validate PER exponents are in [0, 1]."""
        if not 0.0 <= v <= 1.0:
            raise ValueError("PER exponents must be in [0, 1]")
        return v

    @field_validator("per_epsilon")
    @classmethod
    def validate_per_epsilon(cls, v):
        """Validate per_epsilon is positive."""
        if v <= 0:
            raise ValueError("per_epsilon must be positive")
        return v

    @field_validator("per_beta_steps")
    @classmethod
    def validate_per_beta_steps(cls, v):
        """Validate per_beta_steps is positive."""
        if v <= 0:
            raise ValueError("per_beta_steps must be positive")
        return v

    @field_validator("algorithm_type")
    @classmethod
    def validate_algorithm_type(cls, v):
        refuse_unsupported_algorithm(v)
        valid = [
            "dqn",
            "mlp",
            "svm",
            "random_forest",
            "gradient_boost",
            "naive_bayes",
            "knn",
            "fallback",  # Fallback random algorithm
        ]
        # Instead of raising an error, log a warning and return 'fallback'
        # This allows the DecisionModule to handle invalid algorithms gracefully
        if v not in valid:
            from farm.utils.logging import get_logger

            logger = get_logger(__name__)
            logger.warning(
                "invalid_algorithm_type",
                algorithm_type=v,
                valid_options=valid,
                message="Falling back to 'fallback' algorithm."
            )
            return "fallback"
        return v


# Type variable for configuration classes
ConfigT = TypeVar("ConfigT", bound=BaseDQNConfig)


# Default configuration instances
DEFAULT_DECISION_CONFIG = DecisionConfig()
DEFAULT_DQN_CONFIG = BaseDQNConfig()


def create_config_from_dict(
    config_dict: Dict[str, Any], config_class: type[ConfigT]
) -> ConfigT:
    """Create a configuration instance from a dictionary.

    This function allows creating configuration instances from dictionaries,
    which is useful for loading configurations from YAML files or other sources.

    Args:
        config_dict: Dictionary containing configuration parameters
        config_class: The configuration class to instantiate

    Returns:
        Configuration instance of the specified class
    """
    return config_class(**config_dict)


def merge_configs(
    base_config: BaseDQNConfig, override_config: Dict[str, Any]
) -> BaseDQNConfig:
    """Merge a base configuration with override values.

    This function allows updating specific parameters in a configuration
    while keeping the rest unchanged.

    Args:
        base_config: Base configuration to merge from
        override_config: Dictionary of parameters to override

    Returns:
        New configuration instance with merged values
    """
    base_dict = base_config.model_dump()
    base_dict.update(override_config)
    return type(base_config)(**base_dict)
