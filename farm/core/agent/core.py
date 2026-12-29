"""
Agent core - the coordinator for component-based agents.

AgentCore is the minimal agent that coordinates components and behaviors.
Most capabilities are provided by components, but it contains some agent-specific
logic for reward calculation, lifecycle management, and orchestration.
"""

import math
import random as _module_random
from copy import deepcopy
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import torch

from farm.core.action import Action, action_registry, registry_action_index
from farm.core.population import is_population_at_cap
from farm.core.agent.behaviors.base import IAgentBehavior
from farm.core.agent.components.base import AgentComponent
from farm.core.agent.config.component_configs import AgentComponentConfig
from farm.core.agent.services import AgentServices
from farm.core.decision.config import DecisionConfig
from farm.core.device_utils import create_device_from_config
from farm.core.hyperparameter_chromosome import (
    INTRINSIC_REWARD_ACTION_BONUS_GENES,
    HyperparameterChromosome,
    apply_chromosome_to_learning_config,
    chromosome_from_learning_config,
    clamp_memory_size_to_gene_bounds,
    crossover_chromosomes,
    default_reward_weights,
    mutate_chromosome,
    observation_num_channels_from_sources,
    observation_radius_from_sources,
    reward_weights_from_chromosome,
)
from farm.core.environment import _AgentList
from farm.core.inheritance_telemetry import InheritanceTelemetry
from farm.core.policy_inheritance import (
    P2_PLASTICITY_DAMPING,
    P3_REPLAY_BUFFER_LIMIT,
    P4_BLEND_ALPHA,
    P4_FITNESS_GATE_MIN_RESOURCES,
    apply_dosed_policy_warmstart,
    apply_lamarckian_policy_warmstart,
    apply_newborn_epsilon,
    apply_p2_policy_warmstart,
    apply_p3_policy_warmstart,
    apply_p4_policy_warmstart,
    capture_birth_policy,
    draws_cold_birth,
    training_updates,
)
from farm.core.state import AgentState, AgentStateManager
from farm.core.services.interfaces import IMetricsService, IValidationService
from farm.utils.logging import get_logger

if TYPE_CHECKING:
    from farm.core.environment import Environment


logger = get_logger(__name__)


# Maps a configured ``inheritance_mode`` to its warm-start hook. ``baldwinian``
# is intentionally absent (cold-start: no warm-start is applied).
_WARMSTART_DISPATCH = {
    "lamarckian": apply_lamarckian_policy_warmstart,
    "p2": apply_p2_policy_warmstart,
    "p3": apply_p3_policy_warmstart,
    "p4": apply_p4_policy_warmstart,
    "dose": apply_dosed_policy_warmstart,
}

# Shape-sensitive loci are pinned to the parent's value whenever a warm-start
# inheritance mode is active, so policy tensors remain load-compatible.
_WARMSTART_SHAPE_LOCKED_GENES = ("dqn_hidden_size",)


def _warmstart_kwargs_for_mode(mode: str, policy: Any) -> Dict[str, Any]:
    """Build the per-mode tuning kwargs for a warm-start hook from ``policy``.

    The richer variants (P2/P3/P4) expose tunable knobs on the runner's
    :class:`IntrinsicEvolutionPolicy`. We read them via ``getattr`` with the
    module-default fallback so test doubles and legacy policy objects that do
    not carry the ``warmstart_*`` fields still warm-start with the documented
    defaults instead of raising.
    """
    if mode == "p2":
        return {
            "plasticity_damping": getattr(
                policy, "warmstart_plasticity_damping", P2_PLASTICITY_DAMPING
            )
        }
    if mode == "p3":
        return {
            "replay_buffer_limit": getattr(
                policy, "warmstart_replay_buffer_limit", P3_REPLAY_BUFFER_LIMIT
            )
        }
    if mode == "p4":
        return {
            "blend_alpha": getattr(policy, "warmstart_blend_alpha", P4_BLEND_ALPHA),
            "fitness_gate_min_resources": getattr(
                policy,
                "warmstart_fitness_gate_min_resources",
                P4_FITNESS_GATE_MIN_RESOURCES,
            ),
        }
    if mode == "dose":
        return {
            "dose": getattr(policy, "warmstart_dose", 1.0),
            "scramble": getattr(policy, "warmstart_scramble", False),
        }
    return {}


def compute_effective_reproduction_cost(agent: Any, base_cost: float) -> float:
    """Return the density-adjusted reproduction cost for *agent*.

    When the agent's environment carries an enabled
    ``intrinsic_evolution_policy`` whose ``reproduction_pressure`` config has
    non-zero coefficients, the effective cost is:

    .. code-block:: text

        effective = base_cost
                  + local_density_coefficient * n_local_neighbours
                  + global_carrying_capacity_coefficient * base_cost * (pop / K)

    The second term is only included when ``global_carrying_capacity > 0``.
    When no policy / pressure config is present, *base_cost* is returned
    unchanged, preserving backward compatibility.
    """
    env = getattr(agent, "environment", None)
    if env is None:
        return base_cost
    policy = getattr(env, "intrinsic_evolution_policy", None)
    if policy is None or not getattr(policy, "enabled", False):
        return base_cost
    pressure = getattr(policy, "reproduction_pressure", None)
    if pressure is None:
        return base_cost

    extra = 0.0

    # Local density term
    local_coeff = getattr(pressure, "local_density_coefficient", 0.0)
    local_radius = getattr(pressure, "local_density_radius", 0.0)
    if local_coeff > 0.0 and local_radius > 0.0:
        get_nearby = getattr(env, "get_nearby_agents", None)
        if callable(get_nearby):
            try:
                nearby = get_nearby(agent.position, local_radius)
                n_neighbours = sum(1 for a in nearby if a is not agent)
                extra += local_coeff * n_neighbours
            except Exception:
                pass  # Spatial index may not be initialised yet; skip silently.

    # Global carrying-capacity term
    global_k = getattr(pressure, "global_carrying_capacity", 0)
    global_coeff = getattr(pressure, "global_carrying_capacity_coefficient", 0.0)
    if global_k > 0 and global_coeff > 0.0:
        alive_objects = getattr(env, "alive_agent_objects", None)
        if alive_objects is not None:
            try:
                pop = len(alive_objects)
                extra += global_coeff * base_cost * (pop / global_k)
            except Exception:
                pass  # Population source may be transient/unavailable; skip adjustment.

    return base_cost + extra


class AgentCore:
    """
    Minimal coordinator for component-based agents.

    Responsibilities:
    - Manage component lifecycle
    - Coordinate components and behavior
    - Provide interface for actions to interact with agent
    - Delegate all capability logic to components

    Design principles:
    - Single Responsibility: Only coordinates, doesn't implement capabilities
    - Composition over Inheritance: Built from pluggable components
    - Open/Closed: Easy to extend with new components
    """

    def __init__(
        self,
        agent_id: str,
        position: tuple[float, float],
        services: AgentServices,
        behavior: IAgentBehavior,
        components: list[AgentComponent],
        config: AgentComponentConfig,
        environment: Optional["Environment"] = None,
        device: Optional[torch.device] = None,
        initial_resources: float = 100.0,
        generation: int = 0,
        parent_ids: Optional[list[str]] = None,
        agent_type: str = "AgentCore",
    ):
        """
        Initialize agent core.

        Args:
            agent_id: Unique agent identifier
            position: Initial (x, y) position
            services: AgentServices container with all services
            behavior: IAgentBehavior implementation for decision-making
            components: List of components to attach to agent
            config: AgentComponentConfig with all settings
            environment: Optional environment reference
            device: Optional torch device for computations
            initial_resources: Starting resource level
            generation: Generation number
            parent_ids: IDs of parent agents
            agent_type: Type of agent (e.g., 'system', 'independent', 'control')
        """
        self.agent_id = agent_id
        self.agent_type = agent_type
        self.services = services
        self.behavior = behavior
        self.config = config
        self.environment = environment
        self.alive = True
        self.generation = generation
        # Decisions made since birth. Offspring only; see _record_newborn_decision.
        self._decisions_made = 0
        # Food taken from resource nodes since birth. Read by experiments only.
        self.food_gathered: float = 0.0
        # Copy of the network this agent started life with, when the run's
        # policy tracks it (see policy_inheritance.capture_birth_policy).
        self.birth_policy_state: Optional[Dict[str, Any]] = None

        # Name of the most recently executed action this agent took.  Set in
        # ``_execute_action`` and used for lightweight behavioural telemetry
        # (e.g. per-step action-mix snapshots in goal-diversity experiments).
        self.last_action_name: Optional[str] = None

        # Cache of the intrinsic-reward (goal) weights derived from the agent's
        # hyperparameter chromosome.  Rebuilt only when the chromosome object
        # identity changes (the chromosome is immutable and replaced wholesale
        # on mutation / seeding), keeping ``_calculate_reward`` O(1) per step.
        self._reward_weight_cache: Optional[Dict[str, float]] = None
        self._reward_weight_cache_key: Optional[int] = None

        # Device setup
        if device is not None:
            self.device = device
        else:
            self.device = create_device_from_config(config)

        # Actions - get base actions from registry
        base_actions = action_registry.get_all(normalized=False)
        
        # Customize action weights based on agent type
        self.actions = self._customize_action_weights(base_actions, agent_type, environment)

        # State management
        current_time = services.get_current_time()
        self.state = AgentStateManager(
            agent_id=agent_id,
            position=position,
            step_number=current_time,
            generation=generation,
            parent_ids=parent_ids,
            genome_id="",  # Will be set by factory
            birth_time=current_time,
        )

        # Component storage
        self._components: Dict[str, AgentComponent] = {}

        # Short-lived observation cache (per-step).  Invalidated at the start of
        # each step and whenever position, health, or resource level changes.
        self._obs_cache: Optional[torch.Tensor] = None
        self._obs_cache_valid: bool = False

        # Last observation / in-flight action context used to store exactly one
        # terminal replay transition when ``terminate()`` runs (starvation,
        # combat on another agent's turn, or death during this agent's action).
        self._last_observation: Optional[torch.Tensor] = None
        self._pending_transition: Optional[tuple[torch.Tensor, Action, AgentState]] = None
        self._terminal_transition_stored: bool = False
        # Step number of the single ``agent_actions`` row written for this agent.
        self._action_logged_step: Optional[int] = None
        # True while ``Environment._process_action`` is executing this turn.
        self._action_in_flight: bool = False

        # Explicit reward baselines for the current step. The pre-metabolism
        # snapshot is taken from ``self.state`` before ``on_step_start`` so
        # default training rewards stay identical to the historical timing.
        self._pre_metabolism_reward_state: Optional[AgentState] = None
        self._post_metabolism_reward_state: Optional[AgentState] = None
        self._pre_step_component_resources: Optional[float] = None

        # Attach all components
        for component in components:
            self.attach_component(component)

        # Initialize resource level
        resource_comp = self.get_component("resource")
        if resource_comp:
            resource_comp.level = initial_resources
            self.state.update_resource_level(initial_resources)

        # Initialize combat component
        combat_comp = self.get_component("combat")
        if combat_comp:
            self.state.update_health(combat_comp.health)

        # Initialize movement component
        movement_comp = self.get_component("movement")
        if movement_comp:
            movement_comp.position = position
            self.state.update_position(position)

        # Maintain a typed hyperparameter track in parallel with action/module genome data.
        self._validate_decision_config_for_hyperparameters()
        observation_radius = observation_radius_from_sources(environment=self.environment)
        observation_channels = observation_num_channels_from_sources(environment=self.environment)
        self._clamp_decision_memory_to_gene_bound(observation_radius, observation_channels)
        try:
            self.hyperparameter_chromosome = chromosome_from_learning_config(
                self.config.decision,
                observation_radius=observation_radius,
                num_channels=observation_channels,
            )
        except ValueError as exc:
            raise ValueError(
                "Invalid config.decision values for hyperparameter chromosome initialization: "
                f"{exc}"
            ) from exc

    def _clamp_decision_memory_to_gene_bound(
        self, observation_radius: int, num_channels: Optional[int] = None
    ) -> None:
        """Keep live replay-buffer sizes inside the R-scaled ``memory_size`` cap.

        When the observation-radius cap lowers ``rl_buffer_size`` below
        ``rl_batch_size``, the batch is reduced to the clamped buffer so
        Tianshou can still sample a full batch. Offspring construction can
        hit this path when a chromosome was evolved under a wider cap than
        the live environment radius.
        """
        decision = self.config.decision
        updates: Dict[str, int] = {}
        memory_size = getattr(decision, "memory_size", None)
        if isinstance(memory_size, (int, float)) and not isinstance(memory_size, bool):
            clamped = int(
                clamp_memory_size_to_gene_bounds(
                    memory_size,
                    observation_radius=observation_radius,
                    num_channels=num_channels,
                )
            )
            if int(memory_size) != clamped:
                updates["memory_size"] = clamped
        rl_buffer_size = getattr(decision, "rl_buffer_size", None)
        if isinstance(rl_buffer_size, (int, float)) and not isinstance(rl_buffer_size, bool):
            clamped_buffer = int(
                clamp_memory_size_to_gene_bounds(
                    rl_buffer_size,
                    observation_radius=observation_radius,
                    num_channels=num_channels,
                )
            )
            if int(rl_buffer_size) != clamped_buffer:
                updates["rl_buffer_size"] = clamped_buffer
        final_buffer = updates.get("rl_buffer_size", rl_buffer_size)
        batch_size = getattr(decision, "rl_batch_size", None)
        if (
            isinstance(final_buffer, (int, float))
            and not isinstance(final_buffer, bool)
            and isinstance(batch_size, (int, float))
            and not isinstance(batch_size, bool)
            and int(final_buffer) > 0
            and int(batch_size) > int(final_buffer)
        ):
            updates["rl_batch_size"] = int(final_buffer)
        if not updates:
            return
        model_copy = getattr(decision, "model_copy", None)
        if callable(model_copy):
            self.config.decision = decision.model_copy(update=updates)
            return
        for key, value in updates.items():
            setattr(decision, key, value)

    def _validate_decision_config_for_hyperparameters(self) -> None:
        """Validate decision-config values that must satisfy chromosome bounds.

        Keeps failures explicit and easier to diagnose during agent construction
        instead of relying on lower-level chromosome conversion to raise a less
        contextual error.

        This serves as an additional guard for plain (non-Pydantic) config
        objects that lack field validators, and for configs that may have been
        mutated after initial validation, providing a consistent safety net
        regardless of config type.
        """
        decision_config = self.config.decision

        validations = (
            ("learning_rate", "must be > 0"),
            ("memory_size", "must be > 0"),
        )

        for field_name, requirement in validations:
            if hasattr(decision_config, field_name):
                value = getattr(decision_config, field_name)
                if value is not None and value <= 0:
                    raise ValueError(
                        f"config.decision.{field_name}={value!r} is invalid; {requirement}."
                    )

    # Map of action names whose base weights are evolvable via Chromosome B
    # (genes living on :class:`farm.core.decision.config.DecisionConfig`).
    # When the named ``DecisionConfig`` attribute is present **and** its current
    # value differs from the Pydantic default, the chromosome value wins over
    # the global ``agent_parameters`` override.
    _DECISION_ACTION_WEIGHT_FIELDS = {
        "move": "move_weight",
        "gather": "gather_weight",
        "share": "share_weight",
        "attack": "attack_weight",
        "reproduce": "reproduce_weight",
    }

    def _customize_action_weights(
        self, base_actions: list[Action], agent_type: str, environment: Optional["Environment"]
    ) -> list[Action]:
        """
        Customize action weights based on agent type from configuration.

        Precedence (highest wins):

        1. Per-agent ``DecisionConfig.{move,gather,share,attack,reproduce}_weight``
           — sourced from the agent's hyperparameter chromosome via
           :func:`apply_chromosome_to_learning_config`.  This is the path that
           lets evolutionary pressure on Chromosome B reshape the policy.
        2. Environment-level ``agent_parameters[<AgentType>]`` ``share_weight``
           / ``attack_weight`` overrides (legacy global biasing).
        3. Action registry defaults.

        Args:
            base_actions: List of base actions from registry
            agent_type: Agent type (e.g., 'system', 'independent', 'control')
            environment: Environment instance that may contain config

        Returns:
            List of Action objects with normalized customized weights
        """
        agent_type_map = {
            "system": "SystemAgent",
            "independent": "IndependentAgent",
            "control": "ControlAgent",
            "order": "OrderAgent",
            "chaos": "ChaosAgent",
        }
        config_key = agent_type_map.get(agent_type.lower())

        share_weight = None
        attack_weight = None
        if environment and hasattr(environment, "config") and environment.config:
            agent_params = getattr(environment.config, "agent_parameters", None)
            if agent_params and config_key and config_key in agent_params:
                params = agent_params[config_key]
                share_weight = params.get("share_weight")
                attack_weight = params.get("attack_weight")

        decision_overrides = self._action_weight_overrides_from_decision_config()

        custom_actions: list[Action] = []
        for action in base_actions:
            new_weight = action.weight

            # Legacy environment-level overrides for share / attack.
            if action.name == "share" and share_weight is not None:
                new_weight = share_weight
            elif action.name == "attack" and attack_weight is not None:
                new_weight = attack_weight

            # Per-agent chromosome value wins when explicitly set.
            if action.name in decision_overrides:
                new_weight = decision_overrides[action.name]

            custom_actions.append(Action(action.name, new_weight, action.function))

        self._normalize_action_weights(custom_actions)
        return custom_actions

    def _action_weight_overrides_from_decision_config(self) -> Dict[str, float]:
        """Resolve per-action weight overrides from ``self.config.decision``.

        Only fields whose current value differs from the Pydantic default are
        treated as overrides, so plain ``DecisionConfig()`` instances with
        unmodified action weights fall through to the legacy precedence chain
        and existing scenarios are preserved.
        """
        overrides: Dict[str, float] = {}
        decision_config = getattr(self.config, "decision", None)
        if decision_config is None:
            return overrides
        defaults = self._decision_action_weight_defaults()
        for action_name, field_name in self._DECISION_ACTION_WEIGHT_FIELDS.items():
            if not hasattr(decision_config, field_name):
                continue
            value = getattr(decision_config, field_name)
            if value is None or not isinstance(value, (int, float)):
                continue
            default_value = defaults.get(field_name)
            if default_value is not None and float(value) == float(default_value):
                continue
            overrides[action_name] = float(value)
        return overrides

    @staticmethod
    def _decision_action_weight_defaults() -> Dict[str, float]:
        """Return the Pydantic-default values of the action-weight fields.

        Cached on the class so :func:`getattr` for each agent does not
        instantiate :class:`DecisionConfig` repeatedly.
        """
        cached = getattr(AgentCore, "_DECISION_ACTION_WEIGHT_DEFAULTS_CACHE", None)
        if cached is not None:
            return cached
        try:
            defaults_obj = DecisionConfig()
        except Exception:
            cached = {}
        else:
            cached = {
                field_name: float(getattr(defaults_obj, field_name))
                for field_name in AgentCore._DECISION_ACTION_WEIGHT_FIELDS.values()
                if hasattr(defaults_obj, field_name)
            }
        AgentCore._DECISION_ACTION_WEIGHT_DEFAULTS_CACHE = cached
        return cached

    @staticmethod
    def _normalize_action_weights(actions: list[Action]) -> None:
        """Normalize a list of :class:`Action` weights in place to sum to 1.0.

        Falls back to a uniform distribution when every weight is zero (or
        negative) so the policy never receives a degenerate ``[0, 0, …]``
        weight vector.
        """
        if not actions:
            return
        total_weight = sum(max(0.0, action.weight) for action in actions)
        if total_weight > 0:
            for action in actions:
                action.weight = max(0.0, action.weight) / total_weight
            return
        uniform_weight = 1.0 / len(actions)
        for action in actions:
            action.weight = uniform_weight

    def refresh_action_weights_from_decision_config(self) -> None:
        """Re-derive ``self.actions[*].weight`` from the current ``DecisionConfig``.

        Called after the agent's hyperparameter chromosome is re-applied
        (e.g. by ``ChromosomeDiversitySource``) so any mutated Chromosome B
        action-weight gene takes effect on the very next decision step.
        """
        if not getattr(self, "actions", None):
            return
        overrides = self._action_weight_overrides_from_decision_config()
        if not overrides:
            return
        for action in self.actions:
            if action.name in overrides:
                action.weight = overrides[action.name]
        self._normalize_action_weights(self.actions)

    def attach_component(self, component: AgentComponent) -> None:
        """
        Attach a component to this agent.

        Args:
            component: Component to attach
        """
        component.attach(self)
        name = component.name.lower().replace("component", "")
        self._components[name] = component

    def get_component(self, name: str) -> Optional[AgentComponent]:
        """
        Get a component by name.

        Args:
            name: Component name (e.g., "movement", "resource", "combat")

        Returns:
            Component or None if not found
        """
        return self._components.get(name.lower())

    def step(self) -> None:
        """
        Execute one simulation step.

        Orchestrates:
        1. Component on_step_start (pre-decision logic)
        2. Decision and action execution
        3. Component on_step_end (post-action logic)
        """
        if not self.alive:
            return

        # Clear prior-step action telemetry; only a successful _execute_action
        # sets last_action_name for the current step.
        self.last_action_name = None

        # Invalidate observation cache so the first _create_observation() call
        # this step always builds a fresh tensor from the current world state.
        self._invalidate_obs_cache()

        # Capture the pre-metabolism reward baseline before consumption runs.
        self._pre_metabolism_reward_state = self._capture_reward_baseline()
        self._pre_step_component_resources = self._numeric_resource_level()
        try:
            # Call on_step_start on all components
            for component_name, component in self._components.items():
                try:
                    component.on_step_start()
                except Exception as exc:
                    logger.warning(
                        "agent_component_hook_failed",
                        agent_id=self.agent_id,
                        component=component_name,
                        hook="on_step_start",
                        error_type=type(exc).__name__,
                        error_message=str(exc),
                        exc_info=True,
                    )

            # Capture the post-metabolism baseline before the action executes.
            self._post_metabolism_reward_state = self._capture_post_metabolism_reward_baseline()

            # Check if agent should die from starvation
            resource_comp = self.get_component("resource")
            if resource_comp and resource_comp.starvation_counter >= resource_comp.config.starvation_threshold:
                self.terminate()
                return

            # Get current state and decision
            state_tensor = self._create_observation()
            self._last_observation = self._clone_observation(state_tensor)

            # Get enabled actions (for curriculum learning)
            enabled_actions = self._get_enabled_actions()

            # Decide and execute action.
            #
            # Failures here used to be silently swallowed, which masked real
            # decision/execution bugs as "the agent simply isn't learning". Log
            # them at warning level (with the agent id and exception type) so they
            # are visible without crashing the whole simulation, and also bump
            # the per-run telemetry counter when one is attached so paired A/B
            # comparisons can flag arms with elevated failure rates.
            try:
                action = self.behavior.decide_action(self, state_tensor, enabled_actions)
                self._record_newborn_decision()
                self._execute_action(action, state_tensor)
            except Exception as exc:
                logger.warning(
                    "agent_step_failed",
                    agent_id=self.agent_id,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    exc_info=True,
                )
                telemetry = getattr(self.environment, "inheritance_telemetry", None)
                if isinstance(telemetry, InheritanceTelemetry):
                    telemetry.record_decide_action_failure(type(exc).__name__)

            # Call on_step_end on all components
            for component_name, component in self._components.items():
                try:
                    component.on_step_end()
                except Exception as exc:
                    logger.warning(
                        "agent_component_hook_failed",
                        agent_id=self.agent_id,
                        component=component_name,
                        hook="on_step_end",
                        error_type=type(exc).__name__,
                        error_message=str(exc),
                        exc_info=True,
                    )
        finally:
            self._pre_metabolism_reward_state = None
            self._post_metabolism_reward_state = None
            self._pre_step_component_resources = None

    def _record_newborn_decision(self) -> None:
        """Count whether an offspring's early decision used its Q-network.

        Age is the agent's own decision count, one per step, so it survives a
        checkpoint resume. Founders and runs without inheritance telemetry are
        not counted.
        """
        if self.generation <= 0:
            return
        age = self._decisions_made
        self._decisions_made += 1
        telemetry = getattr(self.environment, "inheritance_telemetry", None)
        if not isinstance(telemetry, InheritanceTelemetry):
            return
        algorithm = getattr(getattr(self.behavior, "decision_module", None), "algorithm", None)
        greedy = getattr(algorithm, "last_action_was_greedy", None)
        if isinstance(greedy, bool):
            telemetry.record_newborn_decision(age, greedy)

    def train_learning_if_ready(self) -> bool:
        """Run one deferred learning update if the behavior exposes it."""
        decision_module = getattr(self.behavior, "decision_module", None)
        if decision_module is None:
            return False

        train_if_ready = getattr(decision_module, "train_if_ready", None)
        if not callable(train_if_ready):
            return False

        try:
            return bool(train_if_ready())
        except Exception as exc:
            logger.warning(
                "Failed deferred learning update for agent %s: %s",
                self.agent_id,
                exc,
            )
            return False

    def act(self) -> None:
        """
        Alias for step() for consistency with agent lifecycle.

        Executes one simulation step orchestrating component lifecycle,
        decision-making, and action execution.
        """
        self.step()

    def _invalidate_obs_cache(self) -> None:
        """Invalidate the observation cache, forcing recomputation on next call."""
        self._obs_cache_valid = False
        self._obs_cache = None

    def _create_observation(self) -> torch.Tensor:
        """
        Create observation tensor for decision-making using the perception component.

        Returns a cached tensor when the agent's position, health, and resource
        level are unchanged since the last call (e.g. no-op/pass actions). The
        cache is invalidated at the start of every step and whenever
        ``_invalidate_obs_cache`` is called explicitly after a state change.
        """
        # Return cached observation if still valid (avoids duplicate spatial
        # query and tensor build for no-op equivalent steps).
        if self._obs_cache_valid and self._obs_cache is not None:
            return self._obs_cache

        perception_comp = self.get_component("perception")
        if perception_comp:
            try:
                result = perception_comp.get_observation_tensor(self.device)
            except Exception as e:
                logger.error(f"Failed to get observation from perception component: {e}")
                result = torch.zeros((1, 11, 11), dtype=torch.float32, device=self.device)
        else:
            # If no perception component, return zero tensor
            logger.warning("No perception component available for agent observation")
            result = torch.zeros((1, 11, 11), dtype=torch.float32, device=self.device)

        self._obs_cache = result
        self._obs_cache_valid = True
        return result

    def _get_enabled_actions(self) -> Optional[list[Action]]:
        """Get list of enabled actions based on curriculum learning if configured."""
        if not self.config.decision.curriculum_phases:
            return None

        current_step = self.services.get_current_time()
        curriculum_phases = self.config.decision.curriculum_phases

        for phase in curriculum_phases:
            if current_step < phase.get("steps", -1) or phase.get("steps") == -1:
                enabled_action_names = phase.get("enabled_actions", [])
                return [a for a in self.actions if a.name in enabled_action_names]

        return None

    def _execute_action(self, action: Action, state_tensor: torch.Tensor) -> None:
        """
        Execute an action and handle learning update.

        Args:
            action: Action to execute
            state_tensor: State tensor before action
        """
        # Record the action chosen this step for behavioural telemetry.
        self.last_action_name = action.name

        # Store pre-action reward baseline (explicit step window, not stale state)
        pre_action_state = self._reward_pre_action_state()
        self._pending_transition = (self._clone_observation(state_tensor), action, pre_action_state)
        try:
            self._execute_action_body(action, self._pending_transition[0], pre_action_state)
        finally:
            # Always drop the in-flight action so a later off-turn death cannot
            # reuse a stale pending transition after a failed step.
            self._pending_transition = None

    def _execute_action_body(
        self,
        action: Action,
        state_tensor: torch.Tensor,
        pre_action_state: AgentState,
    ) -> None:
        """Execute one action and store the resulting learning transition."""
        # Capture resource level before action execution for accurate logging
        resources_before = pre_action_state.resource_level

        # Capture component-level values before the action so we can detect
        # action-caused changes without being confused by the deferred state-sync
        # that _update_state_snapshot() performs after on_step_start() runs.
        movement_comp = self.get_component("movement")
        combat_comp = self.get_component("combat")
        resource_comp_ref = self.get_component("resource")
        _pre_position = movement_comp.position if movement_comp else None
        _pre_health = combat_comp.health if combat_comp else None
        _pre_resources = resource_comp_ref.level if resource_comp_ref else None

        # Execute action
        try:
            action_result = action.execute(self)
        except Exception:
            action_result = {"success": False, "error": "Action execution failed"}
        if action.name == "gather":
            self._record_food_gathered(action_result)

        # Update state snapshot to reflect any changes from action execution
        self._update_state_snapshot()

        # Get post-action state
        post_action_state = self.state.snapshot(self.services.get_current_time())

        # Capture resource level after action execution
        resources_after = post_action_state.resource_level

        # Calculate reward (simple: based on state changes)
        reward = self._calculate_reward(pre_action_state, post_action_state, action)

        # Update the action logging with the calculated reward
        if (
            self.environment
            and hasattr(self.environment, "db")
            and self.environment.db
            and hasattr(self.environment.db, "logger")
        ):
            try:
                # Get current time step
                current_time = self.services.get_current_time()

                # Extract target_id from action result if available
                action_target_id = None
                if isinstance(action_result, dict) and "details" in action_result:
                    details = action_result["details"]
                    if isinstance(details, dict):
                        # For gather actions, use resource_id as target_id
                        if action.name == "gather" and "resource_id" in details:
                            action_target_id = details["resource_id"]
                        # For other actions, use target_id if available
                        elif "target_id" in details:
                            action_target_id = details["target_id"]

                # One row per agent-step: executed action, core details, and
                # learning metadata when this agent stores replay transitions.
                self.environment.db.logger.log_agent_action(
                    step_number=current_time,
                    agent_id=self.agent_id,
                    action_type=action.name,
                    action_target_id=action_target_id,
                    reward=reward,
                    details=action_result.get("details", {}) if isinstance(action_result, dict) else {},
                    **self._learning_action_log_fields(action),
                )
                self._action_logged_step = current_time
            except Exception as e:
                # Log warning but don't crash on database logging failure
                logger.warning(f"Failed to log agent action {action.name}: {e}")

        # Invalidate the observation cache for any non-noop action. Many actions
        # can change observation-relevant world state without changing this
        # agent's own position/health/resource level (for example, attacking or
        # gathering can change nearby entities returned by perception queries).
        # Keep the cache only for explicit no-op/pass actions that we know leave
        # the world unchanged.
        _post_position = movement_comp.position if movement_comp else None
        _post_health = combat_comp.health if combat_comp else None
        _post_resources = resource_comp_ref.level if resource_comp_ref else None
        _self_state_changed = (
            _post_position != _pre_position
            or _post_health != _pre_health
            or _post_resources != _pre_resources
        )
        if action.name != "pass" or _self_state_changed:
            self._invalidate_obs_cache()

        # Get next state (uses cache when nothing changed, e.g. pass/no-op)
        next_state_tensor = self._create_observation()

        train_now = not (
            self.environment is not None
            and getattr(self.environment, "defer_learning_training", False)
        )

        # Update behavior with experience. Death during this action is stored
        # once by ``terminate()``; skip a second write in that case.
        try:
            if not self._terminal_transition_stored:
                self.behavior.update(
                    state=state_tensor,
                    action=action,
                    reward=reward,
                    next_state=next_state_tensor,
                    done=not self.alive,
                    train_now=train_now,
                    log_action=False,
                )
                self._record_training_reward(reward)
                if not self.alive:
                    self._train_terminal_transition()
                    self._terminal_transition_stored = True
        except Exception as e:
            # Log but don't crash on behavior update failure
            logger.warning(f"Failed to update behavior for agent {self.agent_id}: {e}", exc_info=True)
        if self.alive:
            self._last_observation = self._clone_observation(next_state_tensor)

    def _record_food_gathered(self, action_result: Any) -> None:
        """Add one gather action's take to the agent's lifetime total."""
        details = action_result.get("details") if isinstance(action_result, dict) else None
        amount = details.get("amount_gathered") if isinstance(details, dict) else None
        if isinstance(amount, (int, float)):
            self.food_gathered = getattr(self, "food_gathered", 0.0) + float(amount)

    def mark_action_logged(self, step_number: int) -> None:
        """Record that this step already has its single ``agent_actions`` row."""
        self._action_logged_step = step_number

    def _learning_action_log_fields(self, action: Action) -> Dict[str, Any]:
        """Return learning metadata for the single ``agent_actions`` row.

        ``DecisionModule.update`` used to insert a second row with these fields.
        Live agent steps now keep the core row and copy the metadata onto it.
        """
        decision_module = getattr(self.behavior, "decision_module", None)
        algorithm = getattr(decision_module, "algorithm", None) if decision_module is not None else None
        if algorithm is None or not callable(getattr(algorithm, "store_experience", None)):
            return {}

        config = getattr(decision_module, "config", None)
        try:
            action_taken = registry_action_index(action.name, self.actions)
        except ValueError:
            action_taken = None

        fields: Dict[str, Any] = {
            "module_type": getattr(config, "algorithm_type", None),
            # Each agent has its own learner. A memory address would be reused by
            # later agents once this one is freed.
            "module_id": self.agent_id,
            "action_taken_mapped": action.name,
        }
        if action_taken is not None:
            fields["action_taken"] = action_taken
        return fields

    def _reward_weights(self) -> Dict[str, float]:
        """Return this agent's intrinsic-reward (goal) weights.

        Values are read from the agent's :class:`HyperparameterChromosome`
        (Chromosome C) and cached until the chromosome object is replaced, so
        each agent can carry a distinct, heritable reinforcement goal without
        re-scanning the gene list on every step.
        """
        chromosome = getattr(self, "hyperparameter_chromosome", None)
        if chromosome is None:
            return default_reward_weights()
        cache_key = id(chromosome)
        cached = getattr(self, "_reward_weight_cache", None)
        if getattr(self, "_reward_weight_cache_key", None) != cache_key or cached is None:
            cached = reward_weights_from_chromosome(chromosome)
            self._reward_weight_cache = cached
            self._reward_weight_cache_key = cache_key
        return cached

    def _calculate_reward(self, pre_state: AgentState, post_state: AgentState, action: Action) -> float:
        """
        Calculate the per-step RL reward for a state transition.

        The reward is shaped by the agent's *intrinsic goal* — the Chromosome C
        weights returned by :meth:`_reward_weights`.  Because those weights are
        inherited and mutated like any other gene, different agents (and
        different lineages) can optimize for genuinely different objectives:
        hoarding resources, preserving health, sheer survival, or specific
        actions such as sharing (prosocial), attacking (aggressive), gathering,
        or reproducing.

        With the default chromosome this reduces exactly to the historical
        formula ``resource_delta * 0.1 + health_delta * 0.5 + survival/death +
        0.05 per non-pass action``.

        Args:
            pre_state: State before action
            post_state: State after action
            action: Action executed

        Returns:
            Calculated reward
        """
        weights = self._reward_weights()

        resource_delta = (post_state.resource_level - pre_state.resource_level) * weights[
            "reward_resource_weight"
        ]
        health_delta = (post_state.current_health - pre_state.current_health) * weights[
            "reward_health_weight"
        ]
        survival = weights["reward_survival_weight"] if self.alive else -weights["reward_death_penalty"]

        reward = resource_delta + health_delta + survival
        if action.name != "pass":
            reward += weights["reward_action_bonus"]

        action_bonus_gene = INTRINSIC_REWARD_ACTION_BONUS_GENES.get(action.name)
        if action_bonus_gene is not None:
            reward += weights[action_bonus_gene]

        return reward

    def _record_training_reward(self, reward: float) -> None:
        """Add one training reward to the recorded cumulative total.

        ``behavior.update`` is the only consumer of the training scalar. The
        recorded total, ``agent.state.total_reward``, and ``RewardComponent``
        history all follow that same value so analyses of ``total_reward``
        match the learning signal.
        """
        self.state.add_reward(reward)
        reward_comp = self.get_component("reward")
        record = getattr(reward_comp, "record_training_reward", None) if reward_comp is not None else None
        if callable(record):
            record(reward)

    def _include_metabolic_cost(self) -> bool:
        """Return whether training reward should include this step's metabolism."""
        reward_config = getattr(self.config, "reward", None)
        if reward_config is None:
            return True
        return bool(getattr(reward_config, "include_metabolic_cost", True))

    def _numeric_resource_level(self) -> Optional[float]:
        """Return the live resource-component level when it is a real number."""
        resource_comp = self.get_component("resource")
        level = getattr(resource_comp, "level", None) if resource_comp is not None else None
        if isinstance(level, (int, float)) and not isinstance(level, bool):
            return float(level)
        return None

    def _capture_reward_baseline(self) -> AgentState:
        """Snapshot the training-reward pre-state used by the historical path.

        Current ``dev`` rewards read ``self.state`` at action time, before the
        post-action snapshot sync. Capturing that state at the start of
        ``step()`` keeps the same resource/health baseline, including off-turn
        share and combat effects that have not yet been written back to state.
        """
        return self.state.snapshot(self.services.get_current_time())

    def _capture_post_metabolism_reward_baseline(self) -> AgentState:
        """Return the pre-step baseline with this step's consumption removed."""
        pre_state = self._pre_metabolism_reward_state
        if pre_state is None:
            pre_state = self._capture_reward_baseline()
        resources_before = self._pre_step_component_resources
        resources_after = self._numeric_resource_level()
        if (
            resources_before is None
            or resources_after is None
            or not hasattr(pre_state, "model_copy")
            or not hasattr(pre_state, "resource_level")
        ):
            return pre_state
        consumed = resources_before - resources_after
        pre_resource = pre_state.resource_level
        if not isinstance(pre_resource, (int, float)) or isinstance(pre_resource, bool):
            return pre_state
        return pre_state.model_copy(update={"resource_level": float(pre_resource) - consumed})

    def _reward_pre_action_state(self) -> AgentState:
        """Return the reward baseline for the current action or terminal death.

        When ``include_metabolic_cost`` is true, this is the pre-step baseline
        captured before ``on_step_start``. When false, it is the post-metabolism
        baseline captured after ``on_step_start``. Direct ``_execute_action``
        calls outside ``step()`` fall back to the current state snapshot.
        """
        if self._include_metabolic_cost():
            baseline = self._pre_metabolism_reward_state
        else:
            baseline = self._post_metabolism_reward_state
            if baseline is None and self._pre_metabolism_reward_state is not None:
                baseline = self._capture_post_metabolism_reward_baseline()
        if baseline is not None:
            return baseline
        return self.state.snapshot(self.services.get_current_time())

    def _update_state_snapshot(self) -> None:
        """Update state snapshot from components."""
        resource_comp = self.get_component("resource")
        if resource_comp:
            self.state.update_resource_level(resource_comp.level)

        combat_comp = self.get_component("combat")
        if combat_comp:
            self.state.update_health(combat_comp.health)
            self.state.set_defending(combat_comp.is_defending)
            self.state.update_defense_timer(combat_comp.defense_timer)

        movement_comp = self.get_component("movement")
        if movement_comp:
            self.state.update_position(movement_comp.position)

    def terminate(self) -> None:
        """
        Terminate the agent.

        Calls on_terminate on all components and marks agent as dead.
        The first successful call stores exactly one terminal learning
        transition with ``done=True`` and the death penalty applied.
        """
        if not self.alive:
            return

        self.alive = False
        self.state.set_dead(self.services.get_current_time())
        # Store while the agent is still registered so the terminal observation
        # can be built from the current world state.
        self._store_terminal_transition()
        # Starvation and off-turn deaths never reach ``_execute_action_body``.
        # Write the missing agent-step row here. A death during this agent's
        # own action still logs the executed action after ``execute`` returns.
        if self._pending_transition is None and not self._action_in_flight:
            self._log_unacted_death_step()

        # Notify all components
        for component_name, component in self._components.items():
            try:
                component.on_terminate()
            except Exception as exc:
                logger.warning(
                    "agent_component_hook_failed",
                    agent_id=self.agent_id,
                    component=component_name,
                    hook="on_terminate",
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    exc_info=True,
                )

        # Remove from lifecycle service
        if self.services.lifecycle_service:
            try:
                self.services.lifecycle_service.remove_agent(self)
            except Exception as exc:
                logger.warning(
                    "agent_lifecycle_remove_failed",
                    agent_id=self.agent_id,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    exc_info=True,
                )

    def _store_terminal_transition(self) -> None:
        """Push one ``done=True`` transition with the death penalty applied.

        Starvation and off-turn combat deaths have no in-flight action, so the
        last observation is used as both ``state`` and ``next_state`` and the
        stored action is ``pass``. A death during this agent's own action uses
        the pending pre-action observation and action instead.
        """
        if self._terminal_transition_stored:
            return

        pending = self._pending_transition
        try:
            if pending is not None:
                state_tensor, action, pre_state = pending
                self._invalidate_obs_cache()
                next_state = self._clone_observation(self._create_observation())
            else:
                action = action_registry.get("pass")
                pre_state = self._reward_pre_action_state()
                if self._last_observation is not None:
                    state_tensor = self._last_observation
                    next_state = self._last_observation
                else:
                    self._invalidate_obs_cache()
                    state_tensor = self._clone_observation(self._create_observation())
                    next_state = state_tensor
            if action is None:
                logger.warning(
                    "terminal_transition_missing_action",
                    agent_id=self.agent_id,
                )
                return

            self._update_state_snapshot()
            post_state = self.state.snapshot(self.services.get_current_time())
            reward = self._calculate_reward(pre_state, post_state, action)
            # Store first; deferred training never revisits a removed agent, and
            # train-frequency gating would otherwise skip the only chance for
            # this terminal sample to reach a Q-target.
            self.behavior.update(
                state=state_tensor,
                action=action,
                reward=reward,
                next_state=next_state,
                done=True,
                train_now=False,
                # The executed action is logged once by ``_execute_action_body``.
                # Deaths before an action write one ``pass`` row from ``terminate``.
                log_action=False,
            )
            self._record_training_reward(reward)
            self._train_terminal_transition()
            self._terminal_transition_stored = True
            self._last_observation = next_state
        except Exception as exc:
            logger.warning(
                "terminal_transition_store_failed",
                agent_id=self.agent_id,
                error_type=type(exc).__name__,
                error_message=str(exc),
                exc_info=True,
            )

    def _log_unacted_death_step(self) -> None:
        """Write one ``pass`` row when death happens before this step's action.

        Starvation returns from ``step`` before a decision, and an off-turn
        combat death can remove the agent before its turn. Both still count as
        agent-steps, so the database needs the same one-row record as a live
        action. A death after the action was already logged is left unchanged.
        """
        if (
            not self.environment
            or not hasattr(self.environment, "db")
            or not self.environment.db
            or not hasattr(self.environment.db, "logger")
            or not self.environment.db.logger
        ):
            return

        try:
            current_time = self.services.get_current_time()
            if self._action_logged_step == current_time:
                return
            counts_as_step = getattr(self.environment, "agent_counts_as_step_start", None)
            if callable(counts_as_step) and not counts_as_step(self.agent_id):
                return

            action = action_registry.get("pass")
            if action is None:
                logger.warning(
                    "unacted_death_missing_pass_action",
                    agent_id=self.agent_id,
                )
                return

            pre_state = self._reward_pre_action_state()
            self._update_state_snapshot()
            post_state = self.state.snapshot(current_time)
            reward = self._calculate_reward(pre_state, post_state, action)
            resource_comp = self.get_component("resource")
            combat_comp = self.get_component("combat")
            details = {
                "success": False,
                "died_before_action": True,
                "starvation_counter": getattr(resource_comp, "starvation_counter", None),
                "health": getattr(combat_comp, "health", None),
            }
            self.environment.db.logger.log_agent_action(
                step_number=current_time,
                agent_id=self.agent_id,
                action_type=action.name,
                action_target_id=None,
                reward=reward,
                details=details,
                **self._learning_action_log_fields(action),
            )
            self._action_logged_step = current_time
            self.last_action_name = action.name
        except Exception as exc:
            logger.warning(
                "unacted_death_action_log_failed",
                agent_id=self.agent_id,
                error_type=type(exc).__name__,
                error_message=str(exc),
                exc_info=True,
            )

    def _clone_observation(self, observation: torch.Tensor) -> torch.Tensor:
        """Return an independent copy so later cache rebuilds cannot rewrite it."""
        if torch.is_tensor(observation):
            return observation.detach().clone()
        return observation

    def _train_terminal_transition(self) -> None:
        """Run one learning update so the death penalty can reach a Q-target."""
        decision_module = getattr(self.behavior, "decision_module", None)
        algorithm = getattr(decision_module, "algorithm", None) if decision_module is not None else None
        if algorithm is None:
            return

        if getattr(algorithm, "training_enabled", True) is False:
            return

        buffer = getattr(algorithm, "replay_buffer", None)
        if buffer is None:
            buffer = getattr(algorithm, "memory", None)
        if buffer is None or len(buffer) <= 0:
            return

        # Bypass train-frequency gating, but keep explicit training-disable
        # switches used by fingerprint and profiling runs.
        train_on_batch = getattr(algorithm, "train_on_batch", None)
        train_fn = getattr(algorithm, "train", None)
        try:
            if callable(train_on_batch):
                train_on_batch({}, include_latest=True)
            elif callable(train_fn):
                train_fn(batch=None)
            else:
                return
            if decision_module is not None:
                decision_module._is_trained = True
        except Exception as exc:
            logger.warning(
                "terminal_transition_train_failed",
                agent_id=self.agent_id,
                error_type=type(exc).__name__,
                error_message=str(exc),
                exc_info=True,
            )

    # Properties delegating to components

    @property
    def total_reward(self) -> float:
        """Cumulative training reward recorded on ``state``."""
        return float(self.state.total_reward)

    @total_reward.setter
    def total_reward(self, value: float) -> None:
        """Set the cumulative recorded reward. Live steps use ``_record_training_reward``."""
        self.state.set_total_reward(float(value))

    @property
    def position(self) -> tuple[float, float]:
        """Get agent position."""
        return self.state.position

    @position.setter
    def position(self, value: tuple[float, float]) -> None:
        """Set agent position."""
        movement_comp = self.get_component("movement")
        if movement_comp and movement_comp.set_position(value):
            self.state.update_position(value)
            self._invalidate_obs_cache()

    def move_to(self, position: tuple[float, float]) -> bool:
        """Move through the movement component and synchronize agent state."""
        movement_comp = self.get_component("movement")
        if movement_comp is None or not movement_comp.move_to(position):
            return False
        self.state.update_position(movement_comp.position)
        self._invalidate_obs_cache()
        return True

    @property
    def resource_level(self) -> float:
        """Get resource level."""
        resource_comp = self.get_component("resource")
        return resource_comp.level if resource_comp else 0.0

    @resource_level.setter
    def resource_level(self, value: float) -> None:
        """Set resource level."""
        resource_comp = self.get_component("resource")
        if resource_comp:
            resource_comp.level = value

    @property
    def current_health(self) -> float:
        """Get current health."""
        combat_comp = self.get_component("combat")
        return combat_comp.health if combat_comp else 0.0

    @property
    def is_defending(self) -> bool:
        """Check if agent is defending."""
        combat_comp = self.get_component("combat")
        return combat_comp.is_defending if combat_comp else False

    @is_defending.setter
    def is_defending(self, value: bool) -> None:
        """Set agent defending status."""
        combat_comp = self.get_component("combat")
        if combat_comp:
            combat_comp.is_defending = value

    @property
    def defense_timer(self) -> int:
        """Get defense timer."""
        combat_comp = self.get_component("combat")
        return combat_comp.defense_timer if combat_comp else 0

    @defense_timer.setter
    def defense_timer(self, value: int) -> None:
        """Set defense timer."""
        combat_comp = self.get_component("combat")
        if combat_comp:
            combat_comp.defense_timer = value
            self.state.update_defense_timer(value)

    @property
    def birth_time(self) -> int:
        """Get birth time."""
        return self.state.birth_time

    @property
    def genome_id(self) -> str:
        """Get genome ID."""
        return self.state.genome_id

    @property
    def starting_health(self) -> float:
        """Get starting health."""
        combat_comp = self.get_component("combat")
        return combat_comp.config.starting_health if combat_comp else 100.0

    @property
    def attack_strength(self) -> float:
        """Get attack strength."""
        combat_comp = self.get_component("combat")
        return combat_comp.attack_strength if combat_comp else 0.0

    @property
    def defense_strength(self) -> float:
        """Get defense strength."""
        combat_comp = self.get_component("combat")
        return combat_comp.defense_strength if combat_comp else 0.0

    def get_state(self) -> AgentState:
        """Get complete state snapshot."""
        return self.state.snapshot(self.services.get_current_time())

    def get_action_weights(self) -> Dict[str, float]:
        """
        Get action weights for this agent.

        Returns a dictionary mapping action names to their selection weights.
        These weights represent the initial probability/weight for each action type.

        Returns:
            Dictionary mapping action names (str) to weights (float)
        """
        return {action.name: action.weight for action in self.actions}

    @property
    def step_reward(self) -> float:
        """Get current step reward from reward component."""
        reward_comp = self.get_component("reward")
        if reward_comp:
            return reward_comp.step_reward
        return 0.0

    @property
    def spatial_service(self):
        """Get spatial service from services container."""
        if self.services is None:
            return None
        return getattr(self.services, "spatial_service", None)

    @spatial_service.setter
    def spatial_service(self, value):
        """Set spatial service in services container."""
        if self.services is None:
            # Create a minimal services container if none exists
            from farm.core.agent.services import AgentServices

            self.services = AgentServices(spatial_service=value)
        else:
            self.services.spatial_service = value

    @property
    def validation_service(self) -> IValidationService | None:
        """Get the explicitly injected position validation service."""
        return self.services.validation_service

    @validation_service.setter
    def validation_service(self, value: IValidationService | None) -> None:
        """Set validation in the shared services container for all components."""
        self.services.validation_service = value

    @property
    def metrics_service(self) -> IMetricsService | None:
        """Get the metrics service from the shared services container."""
        if self.services is None:
            return None
        return self.services.metrics_service

    @metrics_service.setter
    def metrics_service(self, value: IMetricsService | None) -> None:
        """Set metrics in the shared services container for all components."""
        self.services.metrics_service = value

    def _derive_child_chromosome(
        self, parent_chromosome: HyperparameterChromosome
    ) -> HyperparameterChromosome:
        """Produce the child's chromosome from the parent's, honoring policy.

        When the environment carries an enabled ``intrinsic_evolution_policy``,
        the child is the result of (optional) crossover with a co-parent
        followed by mutation.  When no policy is set or the policy is
        disabled, the child inherits a deep copy of the parent's chromosome
        unchanged.
        """
        policy = getattr(self.environment, "intrinsic_evolution_policy", None)
        if policy is None or not getattr(policy, "enabled", False):
            return deepcopy(parent_chromosome)

        rng = getattr(self.environment, "intrinsic_evolution_rng", None)
        base = parent_chromosome
        if policy.crossover_enabled:
            coparent = self._select_coparent(policy, rng)
            if coparent is not None:
                base = crossover_chromosomes(
                    parent_chromosome,
                    coparent.hyperparameter_chromosome,
                    mode=policy.crossover_mode,
                    blend_alpha=policy.blend_alpha,
                    num_crossover_points=policy.num_crossover_points,
                    rng=rng,
                )

        inheritance_mode = getattr(policy, "inheritance_mode", "baldwinian")
        lock_shapes = inheritance_mode in _WARMSTART_DISPATCH
        parent_gene_names = {gene.name for gene in parent_chromosome.genes}
        locked_genes = (
            tuple(
                gene_name
                for gene_name in _WARMSTART_SHAPE_LOCKED_GENES
                if gene_name in parent_gene_names
            )
            if lock_shapes
            else ()
        )
        overrides = {
            gene_name: parent_chromosome.get_value(gene_name) for gene_name in locked_genes
        }
        child_chromosome = mutate_chromosome(
            base,
            mutation_rate=policy.mutation_rate,
            mutation_scale=policy.mutation_scale,
            mutation_mode=policy.mutation_mode,
            boundary_mode=policy.boundary_mode,
            interior_bias_fraction=policy.interior_bias_fraction,
            per_gene_rate_multipliers=dict.fromkeys(getattr(policy, "fixed_genes", ()), 0.0),
            rng=rng,
        )
        return child_chromosome.with_overrides(overrides) if overrides else child_chromosome

    def _select_coparent(self, policy, rng) -> Optional["AgentCore"]:
        """Pick a co-parent for crossover according to the policy.

        Filters to alive agents (excluding self) with a chromosome attribute,
        optionally constrained to ``policy.coparent_max_radius`` Euclidean
        distance from self.  By default only agents of the same
        ``agent_type`` are eligible; set
        ``policy.allow_cross_type_pollination=True`` to include agents from
        all types.
        Returns ``None`` when no eligible candidate exists, in which case
        reproduction falls back to asexual (mutation-only) inheritance.
        """
        if self.environment is None:
            return None

        allow_cross_type = getattr(policy, "allow_cross_type_pollination", False)

        candidates: List["AgentCore"] = []
        for other in self.environment.alive_agent_objects:
            if other is self:
                continue
            if not allow_cross_type and other.agent_type != self.agent_type:
                continue
            if getattr(other, "hyperparameter_chromosome", None) is None:
                continue
            candidates.append(other)

        if policy.coparent_max_radius is not None:
            radius = policy.coparent_max_radius
            candidates = [
                a for a in candidates if math.dist(a.position, self.position) <= radius
            ]

        if not candidates:
            return None

        if policy.coparent_strategy == "nearest_alive_same_type":
            return min(candidates, key=lambda a: math.dist(a.position, self.position))

        chooser = rng if rng is not None else _module_random
        return chooser.choice(candidates)

    def reproduce(self) -> bool:
        """
        Create offspring agent.

        Checks if agent can reproduce, deducts resources, creates offspring
        using the factory pattern, and adds it to the environment.

        When the environment carries an enabled ``intrinsic_evolution_policy``
        with a ``reproduction_pressure`` config, the effective reproduction
        cost is increased by density-dependent terms (local neighbour count
        and/or global population fraction relative to carrying capacity).
        The resource deduction uses the effective cost, so agents at high
        density face a real resource barrier and reproduce less often.

        Returns:
            bool: True if reproduction succeeded, False otherwise
        """
        # Get reproduction component
        repro_comp = self.get_component("reproduction")
        if not repro_comp:
            return False

        # First-pass affordability check using the base cost.  This preserves
        # the existing API contract; the final remove() below uses the
        # (potentially higher) density-adjusted effective cost.
        if not repro_comp.can_reproduce():
            return False

        # Check if we have environment to add offspring to
        if not self.environment:
            return False

        if is_population_at_cap(self.environment):
            return False

        resource_comp = self.get_component("resource")
        base_cost = repro_comp.config.offspring_cost
        offspring_cost = compute_effective_reproduction_cost(self, base_cost)

        # Store initial resources for logging
        initial_resources = self.resource_level

        resource_deducted = False
        offspring_id: Optional[str] = None

        try:
            # Deduct reproduction cost (remove() returns False if insufficient).
            if resource_comp:
                if not resource_comp.remove(offspring_cost):
                    return False
                resource_deducted = True

            # Get offspring initial resources from reproduction component config
            # This uses offspring_initial_resources (not initial_resource_level which is for initial population)
            offspring_resources = repro_comp.config.offspring_initial_resources

            # Create offspring using environment's factory/lifecycle
            # We need to get the factory from somewhere - check if environment has one
            from farm.core.agent.factory import AgentFactory

            # Create services for offspring (same as parent)
            offspring_services = self.services

            # Create factory
            factory = AgentFactory(offspring_services)

            # Generate new agent ID
            offspring_id = self.environment.get_next_agent_id()

            # Inherit the hyperparameter chromosome.  When the environment exposes
            # an enabled `intrinsic_evolution_policy`, optionally cross with a
            # co-parent and then mutate; otherwise the child inherits the parent
            # chromosome unchanged so deterministic / outer-loop experiments
            # observe a homogeneous population.
            parent_chromosome = getattr(self, "hyperparameter_chromosome", None)
            if parent_chromosome is None:
                parent_chromosome = chromosome_from_learning_config(
                    self.config.decision,
                    observation_radius=observation_radius_from_sources(
                        environment=self.environment,
                    ),
                    num_channels=observation_num_channels_from_sources(
                        environment=self.environment,
                    ),
                )
                self.hyperparameter_chromosome = deepcopy(parent_chromosome)

            child_chromosome = self._derive_child_chromosome(parent_chromosome)
            child_config = deepcopy(self.config)
            child_config.decision = apply_chromosome_to_learning_config(
                child_config.decision,
                child_chromosome,
            )

            # Create offspring at same position as parent - use create_learning_agent to match initial agents
            offspring = factory.create_learning_agent(
                agent_id=offspring_id,
                position=self.position,
                initial_resources=offspring_resources,
                config=child_config,
                environment=self.environment,
                agent_type=self.agent_type,
            )

            # Set offspring generation
            offspring.generation = self.generation + 1
            offspring.hyperparameter_chromosome = child_chromosome

            # Set offspring parent IDs (genome_id will be generated in add_agent() using parent info)
            offspring.state._state = offspring.state._state.model_copy(update={"parent_ids": [self.agent_id]})

            # Optional Lamarckian step: copy parent policy weights into the
            # already-constructed offspring before the env sees the child, so
            # the first decide() call uses warm-started weights.
            inheritance_outcome = self._apply_policy_inheritance_if_enabled(offspring)

            # Add offspring to environment with immediate flush to ensure it's in database
            # Genome ID will be generated in add_agent() using parent info
            self.environment.add_agent(offspring, flush_immediately=True)
        except Exception:
            should_refund = bool(resource_comp and resource_deducted)
            rollback_attempted = False
            rollback_ok = False
            if offspring_id and self._is_agent_present_in_environment(offspring_id):
                rollback_attempted = True
                rollback_ok = self._rollback_offspring_from_environment(offspring_id)
                if not rollback_ok:
                    logger.exception(
                        "agent_reproduction_partial_offspring_rollback_failed",
                        agent_id=self.agent_id,
                        generation=self.generation,
                        offspring_id=offspring_id,
                    )
                    # Refund unless we still have strong evidence that offspring
                    # may remain active (to avoid double-crediting parent resources).
                    if should_refund and self._is_agent_present_in_environment(offspring_id):
                        should_refund = False
                        logger.warning(
                            "agent_reproduction_refund_suppressed_unresolved_offspring_state",
                            agent_id=self.agent_id,
                            generation=self.generation,
                            offspring_id=offspring_id,
                            rollback_attempted=True,
                            rollback_ok=False,
                            suppression_reason="offspring_still_present_after_rollback_attempt",
                        )
            if should_refund and resource_comp:
                try:
                    resource_comp.add(offspring_cost)
                except Exception:
                    logger.exception(
                        "agent_reproduction_resource_refund_failed",
                        agent_id=self.agent_id,
                        generation=self.generation,
                        offspring_cost=offspring_cost,
                        offspring_id=offspring_id,
                        rollback_attempted=rollback_attempted,
                        rollback_ok=rollback_ok,
                    )
            logger.exception(
                "agent_reproduction_failed",
                agent_id=self.agent_id,
                generation=self.generation,
                initial_resources=initial_resources,
                offspring_id=offspring_id,
            )
            return False

        # Offspring insertion succeeded: reproduction is successful. Any bookkeeping
        # errors below should not convert the operation into a failed reproduction.
        try:
            repro_comp.offspring_created += 1
            self._log_birth_if_enabled(offspring, inheritance_outcome)
        except Exception:
            logger.exception(
                "agent_reproduction_post_add_bookkeeping_failed",
                agent_id=self.agent_id,
                generation=self.generation,
                offspring_id=offspring_id,
            )
        return True

    def _apply_policy_inheritance_if_enabled(self, offspring: "AgentCore") -> Optional[str]:
        """Apply optional policy warm-start and newborn exploration to a child.

        Dispatches to the appropriate variant hook based on the runner's
        configured ``inheritance_mode``:

        - ``"baldwinian"``: no warm-start.
        - ``"lamarckian"`` (P1): copy policy weights.
        - ``"p2"``: weights + plasticity damping (lower child LR/ε).
        - ``"p3"``: weights + optimizer state + bounded replay slice.
        - ``"p4"``: gated/blended transfer (fitness gate + weight blend).
        - ``"dose"``: parent's birth network plus a dose of what it learned.

        With a ``cold_birth_share``, that share of births skips the warm start
        and begins cold, as in ``"baldwinian"`` mode.

        A configured ``newborn_epsilon`` is applied last and in every mode, so
        it also replaces P2's damped ε and covers children whose warm-start was
        skipped.

        When the runner has attached an :class:`InheritanceTelemetry` to the
        environment, outcome counters are updated through it (one applied or
        one skipped, with the skip-reason recorded). Environments without a
        telemetry container silently no-op the bookkeeping so unit tests and
        non-intrinsic-evolution runs are unaffected.

        Returns how the child started: ``"cold"``, ``"applied"``, or the reason a
        warm start was skipped. ``None`` when no policy is attached.
        """
        if not self.environment:
            return None
        policy = getattr(self.environment, "intrinsic_evolution_policy", None)
        if policy is None or not getattr(policy, "enabled", False):
            return None

        outcome = self._apply_policy_warmstart(offspring, policy)

        newborn_epsilon = getattr(policy, "newborn_epsilon", None)
        if newborn_epsilon is not None:
            apply_newborn_epsilon(offspring, newborn_epsilon)
        # ``is True`` keeps stand-in policies without the setting switched off.
        if getattr(policy, "tracks_birth_policy", False) is True:
            capture_birth_policy(offspring)
        return outcome

    def _log_birth_if_enabled(self, offspring: "AgentCore", outcome: Optional[str]) -> None:
        """Record one row about a completed birth when the run's policy asks for it."""
        policy = getattr(self.environment, "intrinsic_evolution_policy", None)
        telemetry = getattr(self.environment, "inheritance_telemetry", None)
        if getattr(policy, "log_births", False) is not True or not isinstance(telemetry, InheritanceTelemetry):
            return
        # The start this child got, which can differ from the run's mode: a run with a
        # ``cold_birth_share`` draws one for each birth.
        mode = "baldwinian" if outcome == "cold" else policy.inheritance_mode
        algorithm = getattr(getattr(offspring.behavior, "decision_module", None), "algorithm", None)
        telemetry.record_birth(
            {
                "step": int(self.environment.time),
                "child_id": offspring.agent_id,
                "parent_id": self.agent_id,
                "mode": mode,
                "dose": policy.warmstart_dose if mode == "dose" else None,
                "scramble": policy.warmstart_scramble if mode == "dose" else None,
                "outcome": outcome,
                "parent_age": int(self.environment.time) - int(self.birth_time),
                "parent_training_updates": training_updates(self),
                "child_generation": offspring.generation,
                "child_epsilon": getattr(algorithm, "epsilon", None),
            }
        )

    def _apply_policy_warmstart(self, offspring: "AgentCore", policy: Any) -> str:
        """Run the warm-start hook for the configured mode and return its outcome."""
        inheritance_mode = getattr(policy, "inheritance_mode", "baldwinian")
        warmstart_hook = _WARMSTART_DISPATCH.get(inheritance_mode)
        if warmstart_hook is None:
            # ``baldwinian`` (cold start) and any unrecognized mode are no-ops.
            return "cold"
        cold_share = getattr(policy, "cold_birth_share", 0.0)
        # The type check keeps stand-in policies without the setting switched off.
        if isinstance(cold_share, (int, float)) and cold_share > 0:
            if draws_cold_birth(cold_share, policy.seed, offspring.agent_id):
                return "cold"

        warmstart_kwargs = _warmstart_kwargs_for_mode(inheritance_mode, policy)
        skip_reason = warmstart_hook(self, offspring, **warmstart_kwargs)
        outcome = "applied" if skip_reason is None else skip_reason

        telemetry = getattr(self.environment, "inheritance_telemetry", None)
        if not isinstance(telemetry, InheritanceTelemetry):
            return outcome
        # The P4 blend coefficient is a run-level constant; record it
        # regardless of this birth's per-attempt skip outcome so the serialized
        # metadata surfaces the effective alpha alongside coverage. Recording it
        # also marks the run as P4 for ``InheritanceTelemetry._gate_hit_rate``,
        # which is gated on ``blend_alpha`` being set.
        if inheritance_mode == "p4":
            telemetry.record_blend_alpha(warmstart_kwargs.get("blend_alpha"))
        if skip_reason is None:
            telemetry.record_applied()
        else:
            telemetry.record_skipped(skip_reason)
        return outcome

    def _is_agent_present_in_environment(self, agent_id: str) -> bool:
        """Return whether an agent ID appears in environment tracking structures."""
        if not self.environment:
            return False

        agent_objects = getattr(self.environment, "_agent_objects", None)
        in_objects = bool(isinstance(agent_objects, dict) and agent_id in agent_objects)
        agent_ids = getattr(self.environment, "agents", None)
        in_ids = bool(isinstance(agent_ids, (list, _AgentList)) and agent_id in agent_ids)
        return in_objects or in_ids

    def _rollback_offspring_from_environment(self, agent_id: str) -> bool:
        """Best-effort rollback for a partially inserted offspring.

        Prefers an environment-provided compensation hook that can roll back
        in-memory structures plus persistence/metrics side effects; falls back
        to local in-memory cleanup for test doubles and legacy environments.
        """
        if not self.environment:
            return True

        rollback_hook = getattr(self.environment, "rollback_partial_agent_add", None)
        if callable(rollback_hook):
            try:
                return bool(rollback_hook(agent_id))
            except Exception:
                logger.exception(
                    "agent_reproduction_partial_offspring_environment_rollback_failed",
                    agent_id=self.agent_id,
                    generation=self.generation,
                    offspring_id=agent_id,
                )
                return False

        if not self._is_agent_present_in_environment(agent_id):
            return True

        # Directly clean up tracking structures, bypassing remove_agent so that
        # no death events, DB writes, or metrics updates occur for an agent that
        # was never fully inserted.
        try:
            if (
                hasattr(self.environment, "_agent_objects")
                and isinstance(self.environment._agent_objects, dict)
            ):
                self.environment._agent_objects.pop(agent_id, None)
            if (
                hasattr(self.environment, "agents")
                and isinstance(self.environment.agents, (list, _AgentList))
                and agent_id in self.environment.agents
            ):
                self.environment.agents.remove(agent_id)
            for mapping_name in (
                "rewards",
                "_cumulative_rewards",
                "terminations",
                "truncations",
                "infos",
                "observations",
                "agent_observations",
            ):
                mapping = getattr(self.environment, mapping_name, None)
                if hasattr(mapping, "pop"):
                    mapping.pop(agent_id, None)
        except Exception:
            logger.exception(
                "agent_reproduction_partial_offspring_cleanup_failed",
                agent_id=self.agent_id,
                generation=self.generation,
                offspring_id=agent_id,
            )
            return False

        # Refresh the spatial index so the removed offspring is no longer
        # visible in KD-tree queries.  mark_positions_dirty() alone only flags
        # the index as stale but does not evict the object reference from
        # SpatialIndex._agents; set_references() must be called with the
        # current agent list to fully remove the ghost entry.
        if hasattr(self.environment, "spatial_index"):
            try:
                spatial_index = self.environment.spatial_index
                if hasattr(spatial_index, "set_references"):
                    agents = (
                        list(self.environment._agent_objects.values())
                        if hasattr(self.environment, "_agent_objects")
                        and isinstance(self.environment._agent_objects, dict)
                        else []
                    )
                    resources = getattr(self.environment, "resources", [])
                    spatial_index.set_references(agents, resources)
                else:
                    spatial_index.mark_positions_dirty()
            except Exception:
                logger.exception(
                    "agent_reproduction_partial_offspring_spatial_cleanup_failed",
                    agent_id=self.agent_id,
                    generation=self.generation,
                    offspring_id=agent_id,
                )
        return not self._is_agent_present_in_environment(agent_id)

    def take_damage(self, damage: float) -> float:
        """
        Delegate damage to combat component.

        Args:
            damage: Damage amount to apply

        Returns:
            Actual damage dealt after defense calculations
        """
        combat_comp = self.get_component("combat")
        if combat_comp:
            return combat_comp.take_damage(damage)
        return 0.0
