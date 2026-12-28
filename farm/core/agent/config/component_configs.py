"""
Configuration dataclasses for individual agent components.

Each component has its own configuration object that defines its behavior,
parameters, and thresholds. These are frozen dataclasses to ensure immutability
and make configurations safe to share across agents.
"""

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

from farm.config.config import LearningConfig
from farm.core.decision.config import DecisionConfig
from farm.core.observations import resolve_observation_config
from farm.utils.logging import get_logger

logger = get_logger(__name__)

_DQN_DEFAULT_FIELDS = (
    ("gamma", "gamma"),
    ("memory_size", "memory_size"),
    ("memory_size", "rl_buffer_size"),
    ("dqn_hidden_size", "dqn_hidden_size"),
    ("dqn_spatial_avg_pool", "dqn_spatial_avg_pool"),
    ("prior_strength", "prior_strength"),
    ("explore_by_action_weight", "explore_by_action_weight"),
)


def dqn_config_conflicts(learning: Any, decision: Any) -> list[str]:
    """Return DQN fields that disagree between a learning config and a decision config."""
    conflicts: list[str] = []
    for learning_field, decision_field in _DQN_DEFAULT_FIELDS:
        if not hasattr(learning, learning_field) or not hasattr(decision, decision_field):
            continue
        learning_value = getattr(learning, learning_field)
        decision_value = getattr(decision, decision_field)
        if learning_value != decision_value:
            conflicts.append(
                f"{learning_field}/{decision_field}: learning={learning_value} decision={decision_value}"
            )
    return conflicts


def warn_if_dqn_defaults_disagree() -> list[str]:
    """Warn when ``LearningConfig`` and ``DecisionConfig`` class defaults diverge."""
    conflicts = dqn_config_conflicts(LearningConfig(), DecisionConfig())
    if conflicts:
        logger.warning("dqn_default_sets_disagree", conflicts=conflicts)
    return conflicts


@dataclass(frozen=True)
class MovementConfig:
    """Configuration for agent movement and position handling."""
    
    max_movement: float = 8.0
    """Maximum distance agent can move in a single step."""
    
    perception_radius: int = 5
    """Radius for spatial awareness queries."""


@dataclass(frozen=True)
class ResourceConfig:
    """Configuration for resource management and starvation mechanics."""
    
    base_consumption_rate: float = 1.0
    """Resources consumed per turn for basic maintenance."""
    
    starvation_threshold: int = 100
    """Number of steps agent can survive with zero resources."""
    
    offspring_initial_resources: float = 10.0
    """Starting resources for newly created offspring."""
    
    offspring_cost: float = 5.0
    """Resources consumed by parent when reproducing."""


@dataclass(frozen=True)
class CombatConfig:
    """Configuration for combat mechanics and health."""
    
    starting_health: float = 100.0
    """Maximum health points for agent."""
    
    base_attack_strength: float = 10.0
    """Base damage dealt per attack."""
    
    base_defense_strength: float = 5.0
    """Defense bonus when in defensive stance."""
    
    defense_damage_reduction: float = 0.5
    """Damage reduction multiplier when defending (0.5 = 50% reduction)."""
    
    defense_timer_duration: int = 3
    """Number of turns defensive stance lasts."""


@dataclass(frozen=True)
class PerceptionConfig:
    """Configuration for agent perception and observation."""
    
    perception_radius: int = 5
    """Radius for perception queries and the fallback perception grid.

    ``AgentComponentConfig.from_simulation_config`` sets this to the observation window
    radius (``ObservationConfig.R``). World layers for the observation system are always
    built at the window radius, whatever this value is.
    """
    
    position_discretization_method: str = "floor"
    """How to discretize positions: 'floor', 'ceil', or 'round'."""


@dataclass(frozen=True)
class CommunicationConfig:
    """Configuration for agent-to-agent communication."""

    communication_range: float = 50.0
    """Maximum distance (environment units) at which messages can be delivered."""

    inbox_capacity: int = 20
    """Maximum number of messages stored in the inbox before old ones are dropped."""

    outbox_capacity: int = 20
    """Maximum queued outbound messages before oldest are dropped (per agent)."""

    broadcast_cost: float = 0.0
    """Resource cost per broadcast message (0.0 = free by default)."""

    reward_per_message: float = 0.01
    """Small reward given for successfully delivering a message."""


@dataclass(frozen=True)
class ReproductionConfig:
    """Configuration for reproduction mechanics."""
    
    offspring_initial_resources: float = 10.0
    """Starting resources for newly created offspring."""
    
    offspring_cost: float = 5.0
    """Resources consumed by parent when reproducing."""

    min_reproduction_resources: float = 8.0
    """Minimum resources required before reproduction can be attempted."""

    reproduction_chance: float = 0.5
    """Probability gate for each reproduction attempt."""


@dataclass(frozen=True)
class ReproductionPressureConfig:
    """Configuration for density-dependent reproduction cost.

    When attached to an :class:`IntrinsicEvolutionPolicy` (via the
    ``reproduction_pressure`` field), the effective offspring cost is
    increased by:

    - ``local_density_coefficient * n_neighbors`` where *n_neighbors* is
      the number of alive agents within ``local_density_radius`` of the
      reproducing agent.
    - ``global_carrying_capacity_coefficient * base_cost * (pop / K)``
      where *pop* is the current total alive population and *K* is
      ``global_carrying_capacity``.  This term is only applied when
      ``global_carrying_capacity > 0``.

    Setting all coefficients to zero (the default) disables
    density-dependent costs and matches legacy behaviour exactly.
    """

    local_density_radius: float = 5.0
    """Radius (in environment units) used to count local neighbours."""

    local_density_coefficient: float = 0.0
    """Extra resource cost per local neighbour within ``local_density_radius``."""

    global_carrying_capacity: int = 0
    """Population size treated as the carrying capacity *K*.
    Zero disables the global component entirely."""

    global_carrying_capacity_coefficient: float = 0.0
    """Scale factor for the global ``pop / K`` cost term.
    The extra cost added is ``global_carrying_capacity_coefficient * base_cost * (pop / K)``."""


@dataclass(frozen=True)
class ActionConfig:
    """Parameters for gather, attack, share, and defend actions.

    Defaults match the published YAML / runtime share-and-defend values so
    ``AgentComponentConfig.default()`` and ``from_simulation_config`` agree.
    Invalid values raise at construction time rather than at action execution.
    """

    gathering_range: float = 30.0
    """Maximum distance for gathering resources."""

    max_gather_amount: float = 3.0
    """Maximum resources gathered in a single gather action."""

    attack_range: float = 20.0
    """Maximum distance for attack targeting."""

    share_range: float = 30.0
    """Maximum distance for sharing resources with another agent."""

    share_amount: float = 2.0
    """Fixed amount transferred by a successful share action."""

    min_keep_resources: float = 5.0
    """Resources the sharing agent must retain."""

    defense_duration: int = 3
    """Turns a defend action keeps the agent in a defensive stance."""

    defense_healing: float = 0.1
    """Health restored when defend succeeds."""

    defense_cost: float = 0.0
    """Resource cost to activate defend."""

    def __post_init__(self) -> None:
        """Reject missing or non-physical action parameters at config construction."""
        _require_positive("gathering_range", self.gathering_range)
        _require_positive("max_gather_amount", self.max_gather_amount)
        _require_positive("attack_range", self.attack_range)
        _require_positive("share_range", self.share_range)
        _require_positive("share_amount", self.share_amount)
        _require_non_negative("min_keep_resources", self.min_keep_resources)
        if type(self.defense_duration) is bool or not isinstance(self.defense_duration, int):
            raise ValueError(f"defense_duration must be an int >= 1, got {self.defense_duration!r}")
        if self.defense_duration < 1:
            raise ValueError(f"defense_duration must be >= 1, got {self.defense_duration}")
        _require_non_negative("defense_healing", self.defense_healing)
        _require_non_negative("defense_cost", self.defense_cost)


def _require_positive(name: str, value: Any) -> None:
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number > 0, got {value!r}")
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")


def _require_non_negative(name: str, value: Any) -> None:
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number >= 0, got {value!r}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")


def _require_action_param(section: Any, section_name: str, field_name: str) -> Any:
    """Read a required action parameter from a simulation config section."""
    if section is None or not hasattr(section, field_name):
        raise ValueError(f"Missing action parameter '{section_name}.{field_name}'")
    value = getattr(section, field_name)
    if value is None:
        raise ValueError(f"Missing action parameter '{section_name}.{field_name}'")
    return value


@dataclass(frozen=True)
class RewardConfig:
    """Configuration for reward calculation and tracking."""
    
    # Reward scales
    resource_reward_scale: float = 1.0
    """Multiplier for resource-based rewards."""
    
    health_reward_scale: float = 0.5
    """Multiplier for health-based rewards."""
    
    # Survival rewards
    survival_bonus: float = 0.1
    """Reward for staying alive each step."""
    
    death_penalty: float = -10.0
    """Penalty for dying."""
    
    age_bonus: float = 0.01
    """Small bonus for each step survived."""
    
    # Action-specific rewards (can be extended)
    combat_success_bonus: float = 2.0
    """Bonus for successful combat actions."""
    
    reproduction_bonus: float = 5.0
    """Bonus for successful reproduction."""
    
    cooperation_bonus: float = 1.0
    """Bonus for cooperative actions."""
    
    # History tracking
    max_history_length: int = 1000
    """Maximum number of rewards to keep in history."""
    
    recent_window: int = 100
    """Window size for recent reward calculations."""
    
    # Reward calculation strategy
    use_delta_rewards: bool = True
    """Whether to use delta-based rewards (better for RL)."""

    include_metabolic_cost: bool = True
    """Whether the training reward includes this step's base metabolic consumption.

    ``True`` (default) measures resource change from the pre-step baseline captured
    before ``on_step_start``, so the per-step RL reward includes metabolism.
    ``False`` measures from the post-metabolism baseline captured after
    ``on_step_start`` and before the action executes.
    """
    
    normalize_rewards: bool = False
    """Whether to normalize rewards to [-1, 1] range."""
    
    # Normalization parameters for state-based rewards
    max_resource_level: float = 100.0
    """Maximum resource level for normalization."""
    
    max_health: float = 100.0
    """Maximum health for normalization."""
    
    max_age: float = 1000.0
    """Maximum age for normalization."""


@dataclass(frozen=False)
class AgentComponentConfig:
    """
    Complete agent configuration combining all component configs.
    
    This is the master configuration object that defines all aspects
    of an agent's behavior. It can be passed to the factory to create
    agents with specific configurations.
    """
    
    movement: MovementConfig = field(default_factory=MovementConfig)
    """Movement component configuration."""
    
    resource: ResourceConfig = field(default_factory=ResourceConfig)
    """Resource management configuration."""
    
    combat: CombatConfig = field(default_factory=CombatConfig)
    """Combat mechanics configuration."""
    
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    """Perception configuration."""
    
    reproduction: ReproductionConfig = field(default_factory=ReproductionConfig)
    """Reproduction configuration."""
    
    reward: RewardConfig = field(default_factory=RewardConfig)
    """Reward calculation configuration."""
    
    decision: DecisionConfig = field(default_factory=DecisionConfig)
    """Decision-making configuration."""
    
    communication: CommunicationConfig = field(default_factory=CommunicationConfig)
    """Agent-to-agent communication configuration."""

    action: ActionConfig = field(default_factory=ActionConfig)
    """Gather, attack, share, and defend action parameters."""

    device_preference: str = "auto"
    """Compute device preference copied from ``SimulationConfig.device``.

    ``AgentCore`` resolves this through ``create_device_from_config``.
    ``cpu_threads`` is intentionally not copied here: that setting is applied
    by the process bootstrap, and projecting it onto agents would change the
    current CPU thread count of default runs.
    """

    device_fallback: bool = True
    """Whether to fall back to CPU when the preferred device is unavailable."""

    device_memory_fraction: float | None = None
    """Optional CUDA memory fraction."""

    device_validate_compatibility: bool = True
    """Whether to validate tensor compatibility when moving devices."""

    @classmethod
    def default(cls) -> "AgentComponentConfig":
        """Create a default configuration with standard values."""
        return cls()
    
    @classmethod
    def aggressive(cls) -> "AgentComponentConfig":
        """Create an aggressive agent configuration with high combat stats."""
        return cls(
            combat=CombatConfig(
                starting_health=150.0,
                base_attack_strength=20.0,
                base_defense_strength=8.0,
            ),
            resource=ResourceConfig(
                base_consumption_rate=2.0,
                offspring_cost=10.0,
            ),
        )
    
    @classmethod
    def defensive(cls) -> "AgentComponentConfig":
        """Create a defensive agent configuration with high health."""
        return cls(
            combat=CombatConfig(
                starting_health=200.0,
                base_attack_strength=5.0,
                base_defense_strength=15.0,
                defense_damage_reduction=0.7,
            ),
            resource=ResourceConfig(
                base_consumption_rate=1.5,
            ),
        )
    
    @classmethod
    def efficient(cls) -> "AgentComponentConfig":
        """Create an efficient agent configuration with low resource consumption."""
        return cls(
            resource=ResourceConfig(
                base_consumption_rate=0.5,
                offspring_cost=3.0,
            ),
            combat=CombatConfig(
                starting_health=80.0,
            ),
        )
    
    @classmethod
    def from_simulation_config(cls, sim_config) -> "AgentComponentConfig":
        """
        Create component configuration from main simulation configuration.
        
        Args:
            sim_config: Main simulation configuration object
            
        Returns:
            AgentComponentConfig with values from simulation config
        """
        # Extract values from simulation config with fallbacks
        agent_behavior = getattr(sim_config, 'agent_behavior', None)
        learning = getattr(sim_config, "learning", None)
        sim_device = getattr(sim_config, "device", None)
        device_preference = getattr(sim_device, "device_preference", "auto")
        device_fallback = getattr(sim_device, "device_fallback", True)
        device_memory_fraction = getattr(sim_device, "device_memory_fraction", None)
        device_validate_compatibility = getattr(sim_device, "device_validate_compatibility", True)
        
        if agent_behavior:
            # Use values from agent_behavior config
            base_consumption_rate = getattr(agent_behavior, 'base_consumption_rate', 1.0)
            starvation_threshold = getattr(agent_behavior, 'starvation_threshold', 10)
            offspring_cost = getattr(agent_behavior, 'offspring_cost', 5.0)
            offspring_initial_resources = getattr(agent_behavior, 'offspring_initial_resources', 10.0)
            min_reproduction_resources = getattr(agent_behavior, "min_reproduction_resources", 8.0)
            reproduction_chance = getattr(agent_behavior, "reproduction_chance", 0.5)
            
            # Combat config
            starting_health = getattr(agent_behavior, 'starting_health', 100.0)
            base_attack_strength = getattr(agent_behavior, 'base_attack_strength', 10.0)
            base_defense_strength = getattr(agent_behavior, 'base_defense_strength', 5.0)
        else:
            # Fallback to default values
            base_consumption_rate = 1.0
            starvation_threshold = 10
            offspring_cost = 5.0
            offspring_initial_resources = 10.0
            min_reproduction_resources = 8.0
            reproduction_chance = 0.5
            starting_health = 100.0
            base_attack_strength = 10.0
            base_defense_strength = 5.0
        
        warn_if_dqn_defaults_disagree()
        decision_kwargs = {}
        if learning:
            # Each YAML ``learning.*`` knob can flow into one or more
            # ``DecisionConfig`` fields. Memory/batch size are duplicated so
            # both the legacy ``BaseDQNModule`` (``memory_size``/``batch_size``)
            # and the active Tianshou DQN wrapper
            # (``rl_buffer_size``/``rl_batch_size``) honor the same YAML value.
            # Without this, knobs like ``learning.memory_size`` were silently
            # ignored on the Tianshou code path.
            learning_to_decision_fields = (
                ("learning_rate", "learning_rate"),
                ("gamma", "gamma"),
                ("epsilon_start", "epsilon_start"),
                ("epsilon_min", "epsilon_min"),
                ("epsilon_decay", "epsilon_decay"),
                ("memory_size", "memory_size"),
                ("memory_size", "rl_buffer_size"),
                ("batch_size", "batch_size"),
                ("batch_size", "rl_batch_size"),
                ("training_frequency", "rl_train_freq"),
                ("dqn_hidden_size", "dqn_hidden_size"),
                ("dqn_spatial_avg_pool", "dqn_spatial_avg_pool"),
                ("prior_strength", "prior_strength"),
                ("explore_by_action_weight", "explore_by_action_weight"),
                ("tau", "tau"),
            )
            for learning_field, decision_field in learning_to_decision_fields:
                if hasattr(learning, learning_field):
                    decision_kwargs[decision_field] = getattr(learning, learning_field)

        combat = getattr(sim_config, "combat", None)
        modules = getattr(sim_config, "modules", None)
        curriculum = getattr(sim_config, "curriculum", None)
        if curriculum is None or not hasattr(curriculum, "curriculum_phases"):
            raise ValueError("Missing action parameter 'curriculum.curriculum_phases'")
        curriculum_phases = curriculum.curriculum_phases
        if curriculum_phases is None:
            raise ValueError("Missing action parameter 'curriculum.curriculum_phases'")
        decision_kwargs["curriculum_phases"] = deepcopy(list(curriculum_phases))

        action = ActionConfig(
            gathering_range=_require_action_param(agent_behavior, "agent_behavior", "gathering_range"),
            max_gather_amount=_require_action_param(agent_behavior, "agent_behavior", "max_gather_amount"),
            attack_range=_require_action_param(combat, "combat", "attack_range"),
            share_range=_require_action_param(modules, "modules", "share_range"),
            share_amount=_require_action_param(modules, "modules", "share_amount"),
            min_keep_resources=_require_action_param(modules, "modules", "min_keep_resources"),
            defense_duration=_require_action_param(combat, "combat", "defense_duration"),
            defense_healing=_require_action_param(combat, "combat", "defense_healing"),
            defense_cost=_require_action_param(combat, "combat", "defense_cost"),
        )

        return cls(
            movement=MovementConfig(
                max_movement=getattr(agent_behavior, "max_movement", MovementConfig.max_movement),
            ),
            resource=ResourceConfig(
                base_consumption_rate=base_consumption_rate,
                starvation_threshold=starvation_threshold,
                offspring_cost=offspring_cost,
                offspring_initial_resources=offspring_initial_resources,
            ),
            combat=CombatConfig(
                starting_health=starting_health,
                base_attack_strength=base_attack_strength,
                base_defense_strength=base_defense_strength,
            ),
            # The observation window is the single source of truth for how far an agent
            # perceives, so every perception query covers the same area the agent observes.
            perception=PerceptionConfig(
                perception_radius=resolve_observation_config(sim_config).R,
            ),
            reproduction=ReproductionConfig(
                offspring_cost=offspring_cost,
                offspring_initial_resources=offspring_initial_resources,
                min_reproduction_resources=min_reproduction_resources,
                reproduction_chance=reproduction_chance,
            ),
            decision=DecisionConfig(**decision_kwargs),
            action=action,
            device_preference=device_preference,
            device_fallback=device_fallback,
            device_memory_fraction=device_memory_fraction,
            device_validate_compatibility=device_validate_compatibility,
        )
