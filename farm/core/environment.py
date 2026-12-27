"""Environment for AgentFarm multi-agent simulations.

Overview
--------
The Environment orchestrates a 2D multi-agent world using the PettingZoo AEC
pattern. It manages agents, resources, spatial indexing, metrics, and optional
SQLite-based logging. The design favors composability (services) and clear
integration points for RL.

Key Responsibilities
--------------------
- Agent lifecycle: add/remove agents, selection order, and step cycle
- Resource lifecycle: initialization, regeneration, consumption (via ResourceManager)
- Spatial queries: KD-tree accelerated nearby/nearest via `SpatialIndex`
- Observation/Action spaces: multi-channel observations and dynamic action mapping
- Reward calculation: per-step, delta-aware rewards with survival handling
- Metrics: step and cumulative metrics via `MetricsTracker` (optional DB logging)

Core Integrations
-----------------
- Channels/Observations: multi-channel perception buffers with decay and visibility
- Services: adapters for validation, time, lifecycle, metrics, and logging
- Database: structured step, agent, resource, and interaction logging when enabled

Determinism
-----------
A seed (explicit or from `SimulationConfig`) controls deterministic aspects
(e.g., identities, resources, and torch RNG when available).

Notes
-----
- Action mapping is dynamic and may be updated at runtime (curriculum/pruning)
- Spatial index rebuilds are optimized with dirty flags and hashing
- In-memory DB mode is supported for tests or ephemeral runs
"""

import math
import random
import time as _time
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import torch
from gymnasium import spaces
from pettingzoo import AECEnv

from farm.config import ResourceConfig, SimulationConfig

# Use action registry for cleaner action management
from farm.core.action import ActionType, action_registry
from farm.core.channels import (
    build_channel_registry,
    get_channel_registry,
    registered_channel_names,
    require_observation_channel_world_sources,
    resolve_goal_world_pos,
    resolve_landmarks_world,
    resolve_observation_channels,
)
from farm.core.geometry import discretize_position_continuous
from farm.core.interfaces import DatabaseFactoryProtocol, DatabaseProtocol
from farm.core.environment_grids import EnvironmentalGridManager
from farm.core.metrics_tracker import MetricsTracker
from farm.core.observations import AgentObservation, ObservationConfig, resolve_observation_config
from farm.core.resource_manager import ResourceManager
from farm.core.temporal_grids import TemporalGridManager
from farm.core.services.implementations import (
    EnvironmentAgentLifecycleService,
    EnvironmentLoggingService,
    EnvironmentMetricsService,
    EnvironmentTimeService,
    EnvironmentValidationService,
    SpatialIndexAdapter,
)
from farm.core.spatial import SpatialIndex
from farm.core.state import EnvironmentState
from farm.utils.identity import Identity, IdentityConfig
from farm.utils.logging import get_logger
from farm.utils.spatial import bilinear_distribute_value, observation_resource_query_radius

logger = get_logger(__name__)

# Soft cap on genome IDs retained in Environment._genome_id_cache.
# Live agents' IDs are never evicted, so the cache may exceed this when the
# live population is larger than the cap. Dead IDs stay unique after eviction:
# with a database, AgentModel still stores every assigned genome_id; without a
# database, Identity._genome_id_registry keeps the highest counter per lineage.
_GENOME_ID_CACHE_CAP = 1024


class _AgentList:
    """Ordered collection of agent IDs with O(1) membership testing and removal.

    Replaces the plain ``list`` used for PettingZoo's ``agents`` attribute so
    that :py:meth:`~Environment.remove_agent` and
    :py:meth:`~Environment.rollback_partial_agent_add` can evict agents in O(1)
    instead of O(N).  Insertion order is preserved (Python 3.7+ ``dict``
    ordering) so that round-robin scheduling remains stable.

    A lazily-rebuilt list cache makes positional access (``__getitem__``,
    ``index``) amortised O(1) between mutations, matching the performance of a
    plain ``list`` for the common read-heavy case.

    Supports the full list-like interface expected by PettingZoo and the
    Environment internals: ``append``, ``remove``, ``__contains__``,
    ``__len__``, ``__bool__``, ``__iter__``, ``__getitem__``, and ``index``.
    """

    __slots__ = ("_d", "_list_cache")

    def __init__(self, items=None) -> None:
        self._d: dict = dict.fromkeys(items) if items is not None else {}
        self._list_cache: Optional[List[str]] = None

    # -- O(1) hot-path operations ------------------------------------------

    def append(self, item: str) -> None:
        """Add *item* to the end; O(1) amortised."""
        if item in self._d:
            return
        self._d[item] = None
        if self._list_cache is not None:
            self._list_cache.append(item)

    def remove(self, item: str) -> None:
        """Remove *item* by key; O(1).  Raises ``ValueError`` if absent."""
        try:
            del self._d[item]
        except KeyError:
            raise ValueError(f"{item!r} not in _AgentList") from None
        self._list_cache = None  # positional order changed; invalidate

    def discard(self, item: str) -> None:
        """Remove *item* if present; O(1), no error if absent."""
        if item in self._d:
            del self._d[item]
            self._list_cache = None

    def __contains__(self, item: object) -> bool:
        """O(1) membership test."""
        return item in self._d

    def __len__(self) -> int:
        return len(self._d)

    def __bool__(self) -> bool:
        return bool(self._d)

    # -- Amortised-O(1) positional access (uses lazy list cache) -----------

    def _ensure_cache(self) -> List[str]:
        if self._list_cache is None:
            self._list_cache = list(self._d)
        return self._list_cache

    def __getitem__(self, idx):
        """Positional access; amortised O(1) between mutations."""
        return self._ensure_cache()[idx]

    def index(self, item: str) -> int:
        """Return position of *item*; O(N) scan, but uses fast C list.index."""
        return self._ensure_cache().index(item)

    # -- Iteration ---------------------------------------------------------

    def __iter__(self):
        """Iterate in insertion order; O(N)."""
        return iter(self._d)

    def __eq__(self, other: object) -> bool:
        """Value equality with list-like containers by ordered contents."""
        if isinstance(other, _AgentList):
            return self._d.keys() == other._d.keys()
        if isinstance(other, list):
            return self._ensure_cache() == other
        return False

    def copy(self) -> List[str]:
        """Return a shallow list copy of the ordered agent IDs."""
        return list(self._d)

    # -- Representation ----------------------------------------------------

    def __repr__(self) -> str:
        return f"_AgentList({list(self._d)!r})"


class Environment(AECEnv):
    """Multi-agent simulation environment for AgentFarm.

    The Environment class manages a 2D world containing agents and resources,
    supporting multi-agent reinforcement learning through the PettingZoo API.
    It handles agent lifecycle, resource management, spatial relationships,
    combat interactions, and evolutionary dynamics.

    The environment provides:
    - Spatial indexing for efficient proximity queries
    - Resource spawning and regeneration
    - Agent birth, death, and reproduction
    - Combat and cooperation mechanics
    - Observation generation for RL training
    - Comprehensive metrics tracking
    - Database logging for analysis

    Attributes:
        width (int): Environment width in grid units
        height (int): Environment height in grid units
        agents (_AgentList): Ordered set of active agent IDs (PettingZoo requirement);
            supports O(1) membership testing and removal
        resources (list): List of resource nodes in the environment
        time (int): Current simulation time step
        simulation_id (str): Unique identifier for this simulation run
        spatial_index (SpatialIndex): Efficient spatial query system
        resource_manager (ResourceManager): Handles resource lifecycle
        metrics_tracker (MetricsTracker): Tracks simulation statistics
        db (DatabaseProtocol): Optional database implementing DatabaseProtocol

    Inherits from:
        AECEnv: PettingZoo's Agent-Environment-Cycle environment base class
    """

    def __init__(
        self,
        width: int,
        height: int,
        resource_distribution: Union[Dict[str, Any], Callable],
        db_path: str = "simulation.db",
        max_resource: Optional[float] = None,
        config: Optional[Any] = None,
        simulation_id: Optional[str] = None,
        seed: Optional[int] = None,
        initial_agents: Optional[List[Any]] = None,
        db_factory: Optional[DatabaseFactoryProtocol] = None,
    ) -> None:
        """Initialize the AgentFarm environment.

        Creates a new simulation environment with specified dimensions and
        configuration. Sets up spatial indexing, resource management, metrics
        tracking, and database logging.

        Parameters
        ----------
        width : int
            Width of the environment in grid units
        height : int
            Height of the environment in grid units
        resource_distribution : dict or callable
            Configuration for initial resource placement. Can be a dictionary
            specifying resource parameters or a callable that generates resources.
        db_path : str, optional
            Path to SQLite database file for logging simulation data.
            Defaults to "simulation.db".
        max_resource : float, optional
            Maximum resource amount for normalization. If None, uses config
            value or defaults to reasonable value.
        config : object, optional
            Configuration object containing simulation parameters like
            max_steps, agent counts, observation settings, etc.
        simulation_id : str, optional
            Unique identifier for this simulation. If None, generates a new
            short UUID.
        seed : int, optional
            Random seed for deterministic simulation. If None, uses config
            seed or remains non-deterministic.
        initial_agents : list, optional
            Pre-instantiated agents to add to the environment at initialization.
            If provided, these agents will be added after environment setup.
        db_factory : DatabaseFactoryProtocol, optional
            Factory for creating database instances. If None, uses default
            database setup.

        Raises
        ------
        ValueError
            If width or height are non-positive
        Exception
            If database setup fails or resource initialization fails
        """
        # Initialise the backing store for the ``agents`` property *before*
        # calling super().__init__() so that any base-class code that reads
        # ``self.agents`` does not trigger an AttributeError.
        self._agents_list = _AgentList()
        super().__init__()
        # Set seed if provided
        self.seed_value = seed if seed is not None else config.seed if config and config.seed else None
        if self.seed_value is not None:
            random.seed(self.seed_value)
            np.random.seed(self.seed_value)
            try:
                torch.manual_seed(self.seed_value)
            except RuntimeError as e:
                logger.warning("Failed to seed torch with value %s: %s", self.seed_value, e)

        # Initialize basic attributes
        self.width = width
        self.height = height
        self.agents = []
        self._agent_objects = {}  # Internal mapping: agent_id -> agent object
        self._alive_agents: set[str] = set()  # Set of agent_ids that are currently alive
        # Agents alive when the current step began. Mid-step births are absent.
        self._step_start_agent_ids: Optional[set[str]] = None
        self._agent_step_open = False
        self.resources = []
        self.time = 0

        # Initialize identity service (deterministic if seed provided)
        self.identity = Identity(IdentityConfig(deterministic_seed=self.seed_value))

        # Store simulation ID
        self.simulation_id = simulation_id or self.identity.simulation_id()

        # Keep a per-environment config copy so two runs that start from one
        # SimulationConfig cannot rewrite each other's resolved channel list.
        if config is not None:
            copy_config = getattr(config, "copy", None)
            config = copy_config() if callable(copy_config) else config
            self._record_resolved_observation_channels(config)

        # Setup database and get initialized database instance
        if db_factory is not None:
            self.db = db_factory.setup_db(db_path, self.simulation_id, config.to_dict() if config else None)
        else:
            # Import setup_db only when needed to avoid circular imports
            from farm.database.utilities import setup_db

            self.db = setup_db(db_path, self.simulation_id, config.to_dict() if config else None)

        # Use self.identity for all ID needs
        self.max_resource = max_resource
        self.config = config

        # Warn if config is None as it may cause issues in some scenarios
        if config is None:
            logger.warning(
                "environment_created_without_config",
                message="Environment created with config=None. Some features may not work as expected.",
                simulation_id=self.simulation_id,
            )

        self.resource_distribution = resource_distribution
        self.max_steps = config.max_steps if config and hasattr(config, "max_steps") else 1000

        # Initialize action mapping based on configuration and available actions
        self._initialize_action_mapping()

        # Initialize PettingZoo required attributes
        self.agent_selection = None
        self.rewards = {}
        self._cumulative_rewards = {}
        self.terminations = {}
        self.truncations = {}
        self.infos = {}
        self.observations = {}

        # Initialize spatial index attributes
        self._quadtree_enabled = False
        self._spatial_hash_enabled = False

        # Initialize spatial index for efficient spatial queries with batch updates
        from farm.utils.config_utils import resolve_spatial_index_config

        spatial_config = resolve_spatial_index_config(config)

        if spatial_config:
            self.spatial_index = SpatialIndex(
                self.width,
                self.height,
                enable_batch_updates=spatial_config.enable_batch_updates,
                region_size=spatial_config.region_size,
                max_batch_size=spatial_config.max_batch_size,
                dirty_region_batch_size=getattr(spatial_config, "dirty_region_batch_size", 10),
            )

            # Enable additional index types if configured
            if spatial_config.enable_quadtree_indices:
                self.enable_quadtree_indices()
            if spatial_config.enable_spatial_hash_indices:
                self.enable_spatial_hash_indices(spatial_config.spatial_hash_cell_size)
        else:
            # Default configuration with batch updates enabled
            self.spatial_index = SpatialIndex(
                self.width,
                self.height,
                enable_batch_updates=True,
                region_size=50.0,
                max_batch_size=100,
                dirty_region_batch_size=10,
            )

        # Provide spatial service via adapter around spatial_index
        self.spatial_service = SpatialIndexAdapter(self.spatial_index)

        # Initialize metrics tracker
        self.metrics_tracker = MetricsTracker()
        # Provide metrics service delegating to the environment
        self.metrics_service = EnvironmentMetricsService(self)

        # Initialize resource sharing counters
        self.resources_shared = 0.0
        self.resources_shared_this_step = 0.0

        # Cache total resources to avoid recomputing on every step
        self.cached_total_resources = 0.0

        # Initialize cycle tracking for proper timestep semantics
        self._agents_acted_this_cycle = 0
        self._cycle_complete = False

        # Simulation-level optimization: collect RL experiences during agent
        # execution, then run bounded deferred training updates once per global
        # step in the simulation loop.
        self.defer_learning_training = False

        # Initialize resource manager
        self.resource_manager = ResourceManager(
            width=self.width,
            height=self.height,
            config=self.config,
            seed=self.seed_value,
            database_logger=self.db.logger if self.db else None,
            spatial_index=self.spatial_index,
            simulation_id=self.simulation_id,
            identity_service=self.identity,
        )

        # Initialize environment
        self.initialize_resources(self.resource_distribution)

        # Add observation space setup:
        self._setup_observation_space(self.config)

        # Initialize environmental and temporal world-grid managers (memmap-aware).
        # Both managers fall back gracefully to in-RAM arrays when memmap is
        # disabled, so downstream code does not need conditional branches to
        # use them.
        memmap_cfg = getattr(self.config, "memmap", None) if self.config else None
        self.environmental_grids = EnvironmentalGridManager(
            height=int(self.height),
            width=int(self.width),
            memmap_config=memmap_cfg,
            simulation_id=self.simulation_id,
        )
        self.temporal_grids = TemporalGridManager(
            height=int(self.height),
            width=int(self.width),
            memmap_config=memmap_cfg,
            simulation_id=self.simulation_id,
            observation_config=self.observation_config,
        )

        # Add action space setup call:
        self._setup_action_space()

        # Initialize agent observations mapping before adding any agents
        self.agent_observations = {}

        # In-memory cache of genome IDs known to exist for this simulation run.
        # Avoids per-agent DB queries during bulk population initialization.
        # Must be initialized before the initial_agents loop so that add_agent()
        # can reference _genome_id_cache without raising AttributeError.
        #
        # The cache is a bounded fast path, not the uniqueness authority.
        # While `_genome_id_cache_complete` is True the set holds every genome
        # ID assigned in this simulation (including dead agents) and a miss
        # means the ID is free. Once dead IDs are evicted to enforce
        # `_genome_id_cache_cap`, a miss falls through to the database or, when
        # no database is attached, to Identity._genome_id_registry.
        self._genome_id_cache: set = set()
        self._genome_id_cache_loaded: bool = False
        self._genome_id_cache_complete: bool = False
        self._genome_id_cache_cap: int = _GENOME_ID_CACHE_CAP
        # Genome IDs currently held by registered agents, with a holder count
        # so duplicate preset IDs stay live until the last holder is removed.
        # Maintained on add, remove, reset, and rollback so cache trimming
        # does not rescan the whole population on every birth or death.
        self._live_genome_id_set: set = set()
        self._live_genome_id_counts: Dict[str, int] = {}
        self._load_genome_id_cache()

        # add_agent() records population milestones, including during the
        # initial_agents loop, so this set must exist before those adds.
        self._logged_population_milestones = set()

        # If pre-instantiated agents are provided, add them now
        if initial_agents:
            for agent in initial_agents:
                self.add_agent(agent)

        # Update spatial index references now that resources and agents are initialized
        # Pass a live view of agent objects to avoid accidental string ID lists
        self.spatial_index.set_references(list(self._agent_objects.values()), self.resources)
        self.spatial_index.update()

        # Quadtree and spatial hash indices are already initialized above

        # Zero-value template for the perception profiler dictionaries.  Using
        # a shared template avoids coupling the reset logic to key-name patterns.
        self._perception_profile_zeros: Dict[str, Any] = {
            "spatial_query_time_s": 0.0,
            "bilinear_time_s": 0.0,
            "nearest_time_s": 0.0,
            "bilinear_points": 0,
            "nearest_points": 0,
        }

        # Perception profiler accumulators (step-level; reset each update() call)
        self._perception_profile: Dict[str, Any] = dict(self._perception_profile_zeros)

        # Cumulative perception profiler accumulators (full simulation lifetime)
        self._perception_profile_cumulative: Dict[str, Any] = dict(self._perception_profile_zeros)

        # Resource depletion warning tracking
        self._initial_total_resources = None
        self._warned_10_percent = False
        self._warned_25_percent = False

        # Log environment initialization completion
        logger.info(
            "environment_initialized",
            simulation_id=self.simulation_id,
            dimensions=(self.width, self.height),
            initial_agents=len(self.agents),
            initial_resources=len(self.resources),
            total_resource_amount=sum(r.amount for r in self.resources),
            seed=self.seed_value,
            max_steps=self.max_steps,
            database_path=self.db.db_path if self.db else None,
            observation_channels=getattr(self, "num_observation_channels", None),
            action_count=(len(self._action_mapping) if hasattr(self, "_action_mapping") else None),
        )

    # ------------------------------------------------------------------
    # agents property – O(1) backed ordered set
    # ------------------------------------------------------------------

    @property
    def agents(self) -> "_AgentList":
        """Ordered collection of active agent IDs with O(1) membership and removal.

        Preserves insertion order for stable round-robin scheduling while
        providing O(1) ``append``, ``remove``, and ``in`` operations.
        Compatible with the PettingZoo AEC iteration protocol.
        """
        return self._agents_list

    @agents.setter
    def agents(self, value) -> None:
        """Replace the agent collection; accepts any iterable."""
        if isinstance(value, _AgentList):
            self._agents_list = value
        else:
            self._agents_list = _AgentList(value)

    def _initialize_action_mapping(self) -> None:
        """Initialize the action mapping based on configuration and available actions.

        Creates a dynamic mapping between Action enum values and action registry names.
        Allows for flexible action configuration where simulations can enable/disable
        specific actions and handle missing actions gracefully.

        The mapping supports:
        - Configuration-driven action enabling/disabling
        - Dynamic discovery of available actions in registry
        - Validation of required actions
        - Graceful handling of missing actions
        """
        # Discrete indices follow registry / live-policy order, not ActionType.
        name_to_action_type = {
            "defend": ActionType.DEFEND,
            "attack": ActionType.ATTACK,
            "gather": ActionType.GATHER,
            "share": ActionType.SHARE,
            "move": ActionType.MOVE,
            "reproduce": ActionType.REPRODUCE,
            "pass": ActionType.PASS,
            "communicate": ActionType.COMMUNICATE,
        }
        registry_names = [action.name for action in action_registry.get_all(normalized=False)]

        enabled_names: Optional[List[str]] = None
        if self.config and hasattr(self.config, "enabled_actions"):
            enabled_actions = getattr(self.config, "enabled_actions")
            if isinstance(enabled_actions, list):
                enabled_names = enabled_actions

        ordered_names = registry_names if enabled_names is None else [
            name for name in registry_names if name in enabled_names
        ]
        self._action_mapping = {}
        for action_name in ordered_names:
            action_enum = name_to_action_type.get(action_name)
            if action_enum is not None:
                self._action_mapping[action_enum] = action_name

        # Validate that all mapped actions exist in the registry
        missing_actions = []
        for action_enum, action_name in self._action_mapping.items():
            if not action_registry.get(action_name):
                missing_actions.append(action_name)

        if missing_actions:
            logger.warning("missing_actions_in_registry", missing_actions=missing_actions)
            # Remove missing actions from mapping
            self._action_mapping = {k: v for k, v in self._action_mapping.items() if v not in missing_actions}

        # Log the final action mapping
        available_actions = list(self._action_mapping.values())
        logger.info(
            "action_mapping_initialized",
            action_count=len(available_actions),
            available_actions=available_actions,
        )

    @property
    def agent_objects(self) -> List[Any]:
        """Backward compatibility property to get all agent objects as a list."""
        return list(self._agent_objects.values())

    def _load_genome_id_cache(self) -> None:
        """Pre-populate the genome ID cache from the database.

        Loads genome IDs recorded for this simulation into the in-memory set so
        that subsequent agent additions can be checked without issuing
        per-agent DB queries. After loading, dead IDs above the cache cap are
        dropped; uniqueness then falls back to the database, which retains
        every assigned ``genome_id`` for the simulation, including dead agents.
        """
        if not hasattr(self, "db") or self.db is None:
            # No DB – cache is empty but complete (nothing historical to load).
            # Sequential uniqueness without a DB is provided by
            # Identity._genome_id_registry, whose counters only increase.
            self._genome_id_cache_loaded = True
            self._genome_id_cache_complete = True
            return
        try:
            from farm.database.models import AgentModel

            genome_ids = self.db._execute_in_transaction(
                lambda session: [
                    row.genome_id
                    for row in session.query(AgentModel.genome_id)
                    .filter(AgentModel.simulation_id == self.simulation_id)
                    .all()
                ]
            )
            if genome_ids:
                self._genome_id_cache.update(gid for gid in genome_ids if gid is not None)
            # Mark cache as fully loaded so the checker can skip DB on miss
            # until eviction makes the in-memory set incomplete.
            self._genome_id_cache_loaded = True
            self._genome_id_cache_complete = True
            self._trim_genome_id_cache()
        except Exception:
            logger.warning(
                "genome_id_cache_preload_failed",
                simulation_id=self.simulation_id,
            )
            # _genome_id_cache_loaded remains False; checker will fall back to DB.
            self._genome_id_cache_complete = False

    def _live_genome_ids(self) -> set:
        """Return genome IDs currently held by agents registered in this environment."""
        return self._live_genome_id_set

    def _track_live_genome_id(self, genome_id: Optional[str]) -> None:
        """Record a genome ID as held by a currently registered agent."""
        if not genome_id:
            return
        genome_id = str(genome_id)
        self._live_genome_id_counts[genome_id] = self._live_genome_id_counts.get(genome_id, 0) + 1
        self._live_genome_id_set.add(genome_id)

    def _untrack_live_genome_id(self, genome_id: Optional[str]) -> None:
        """Drop one holder of a genome ID after its agent is unregistered."""
        if not genome_id:
            return
        genome_id = str(genome_id)
        remaining = self._live_genome_id_counts.get(genome_id, 0) - 1
        if remaining > 0:
            self._live_genome_id_counts[genome_id] = remaining
            return
        self._live_genome_id_counts.pop(genome_id, None)
        self._live_genome_id_set.discard(genome_id)

    def _remember_genome_id(self, genome_id: str) -> None:
        """Record a newly assigned genome ID in the cache and identity registry.

        Generated IDs already update ``Identity._genome_id_registry``. Preset
        IDs that match the generated format must do the same: after eviction,
        and when no database is attached, that registry is the uniqueness
        backstop, and its counters only increase.
        """
        genome_id = str(genome_id)
        self._genome_id_cache.add(genome_id)
        parsed = self._parse_generated_genome_id(genome_id)
        if parsed is None:
            return
        base_genome_id, counter = parsed
        current = self.identity._genome_id_registry.get(base_genome_id, 0)
        if counter > current:
            self.identity._genome_id_registry[base_genome_id] = counter

    @staticmethod
    def _parse_generated_genome_id(genome_id: str) -> Optional[Tuple[str, int]]:
        """Parse a generated genome ID into ``(base, counter)``.

        Matches ``Identity.genome_id`` formats:
        - ``::N`` (no parents)
        - ``{parent}:N`` (cloning)
        - ``{parent1}:{parent2}:N`` (two parents)
        """
        parts = str(genome_id).split(":")
        if len(parts) == 3 and parts[0] == "" and parts[1] == "" and parts[2].isdigit():
            return "::", int(parts[2])
        if len(parts) == 2 and parts[0] != "" and parts[1].isdigit():
            return f"{parts[0]}:", int(parts[1])
        if len(parts) == 3 and parts[0] != "" and parts[1] != "" and parts[2].isdigit():
            return f"{parts[0]}:{parts[1]}", int(parts[2])
        return None

    def _genome_id_known_to_identity_registry(self, genome_id: str) -> bool:
        """Return True if the identity registry has already issued this generated ID."""
        parsed = self._parse_generated_genome_id(genome_id)
        if parsed is None:
            return False
        base_genome_id, counter = parsed
        return counter <= self.identity._genome_id_registry.get(base_genome_id, 0)

    def _trim_genome_id_cache(self) -> None:
        """Evict dead agents' genome IDs when the cache exceeds its cap.

        Live agents' IDs stay in the cache so bulk creation keeps the in-memory
        fast path. Evicted IDs remain unique: the database retains every
        assigned ``genome_id`` for this simulation, and without a database
        ``Identity._genome_id_registry`` never decreases a lineage counter.

        Returns immediately when the cache is within the cap, before consulting
        live IDs. Live membership is tracked incrementally so add/remove does
        not rescan every agent once the cache is above the cap.
        """
        if len(self._genome_id_cache) <= self._genome_id_cache_cap:
            return

        live_ids = self._live_genome_ids()
        limit = max(self._genome_id_cache_cap, len(live_ids))
        if len(self._genome_id_cache) <= limit:
            return

        overflow = len(self._genome_id_cache) - limit
        # Collect only as many dead IDs as needed, then discard them. This
        # avoids copying the whole cache and does not mutate the set mid-loop.
        dead_ids = []
        for genome_id in self._genome_id_cache:
            if genome_id in live_ids:
                continue
            dead_ids.append(genome_id)
            if len(dead_ids) >= overflow:
                break
        for genome_id in dead_ids:
            self._genome_id_cache.discard(genome_id)
        evicted = len(dead_ids)

        if evicted:
            # The cache is no longer a complete historical set. Misses must
            # consult the database (or the identity registry when db is None).
            self._genome_id_cache_complete = False

    @property
    def alive_agent_objects(self) -> List[Any]:
        """Return a list of agent objects that are currently alive.

        Uses the incrementally-maintained ``_alive_agents`` set for membership
        checks while preserving deterministic iteration order from
        ``_agent_objects``.

        Iteration is performed over ``self._agent_objects.items()``, so only
        currently registered agent objects are returned. This also implicitly
        handles temporary out-of-sync cases where ``_alive_agents`` may still
        reference agent IDs that are no longer present in ``_agent_objects``.
        """
        return [
            agent
            for aid, agent in self._agent_objects.items()
            if aid in self._alive_agents and getattr(agent, "alive", True)
        ]

    def begin_agent_step(self) -> None:
        """Record the agents that are alive at the start of this step.

        A child born later in the step is not an agent-step for the current
        time, so a death before its first turn must not write an action row.
        """
        self._step_start_agent_ids = set(self._alive_agents)
        self._agent_step_open = True

    def end_agent_step(self) -> None:
        """Close the current step snapshot after the world advances."""
        self._agent_step_open = False
        self._step_start_agent_ids = None

    def agent_counts_as_step_start(self, agent_id: str) -> bool:
        """Return whether ``agent_id`` was alive when the current step began."""
        if not self._agent_step_open or self._step_start_agent_ids is None:
            return True
        return agent_id in self._step_start_agent_ids

    def mark_positions_dirty(self) -> None:
        """Public method for agents to mark positions as dirty when they move."""
        self.spatial_index.mark_positions_dirty()

    def process_batch_spatial_updates(self, force: bool = False) -> None:
        """
        Process any pending batch spatial updates.

        Parameters
        ----------
        force : bool
            Force processing even if batch is not full
        """
        if hasattr(self.spatial_index, "process_batch_updates"):
            self.spatial_index.process_batch_updates(force=force)

    def get_spatial_performance_stats(self) -> Dict[str, Any]:
        """Get performance statistics for spatial indexing and batch updates."""
        stats = {}

        # Get basic spatial index stats
        if hasattr(self.spatial_index, "get_stats"):
            stats.update(self.spatial_index.get_stats())

        # Get batch update stats if available
        if hasattr(self.spatial_index, "get_batch_update_stats"):
            batch_stats = self.spatial_index.get_batch_update_stats()
            stats["batch_updates"] = batch_stats

        # Get perception profile stats
        if hasattr(self, "get_perception_profile"):
            perception_stats = self.get_perception_profile()
            stats["perception"] = perception_stats

        return stats

    def enable_batch_spatial_updates(self, region_size: float = 50.0, max_batch_size: int = 100) -> None:
        """Enable batch spatial updates with the specified configuration."""
        if hasattr(self.spatial_index, "enable_batch_updates"):
            self.spatial_index.enable_batch_updates(region_size, max_batch_size)

    def disable_batch_spatial_updates(self) -> None:
        """Disable batch spatial updates and process any pending updates."""
        if hasattr(self.spatial_index, "disable_batch_updates"):
            self.spatial_index.disable_batch_updates()

    def get_nearby_agents(self, position: Tuple[float, float], radius: float) -> List[Any]:
        """Find all agents within radius of position.

        Parameters
        ----------
        position : tuple
            (x, y) coordinates to search around
        radius : float
            Search radius

        Returns
        -------
        list
            List of agents within radius
        """
        # Use generic method with "agents" index
        nearby = self.spatial_index.get_nearby(position, radius, ["agents"])
        return nearby.get("agents", [])

    def get_nearby_resources(self, position: Tuple[float, float], radius: float) -> List[Any]:
        """Find all resources within radius of position.

        Parameters
        ----------
        position : tuple
            (x, y) coordinates to search around
        radius : float
            Search radius

        Returns
        -------
        list
            List of resources within radius
        """
        # Use generic method with "resources" index
        nearby = self.spatial_index.get_nearby(position, radius, ["resources"])
        return nearby.get("resources", [])

    def get_nearest_resource(self, position: Tuple[float, float]) -> Optional[Any]:
        """Find nearest resource to position.

        Parameters
        ----------
        position : tuple
            (x, y) coordinates to search from

        Returns
        -------
        Resource or None
            Nearest resource if any exist
        """
        # Use generic method with "resources" index
        nearest = self.spatial_index.get_nearest(position, ["resources"])
        return nearest.get("resources")

    def enable_quadtree_indices(self) -> None:
        """Enable Quadtree indices alongside existing KD-tree indices.

        This creates additional Quadtree-based spatial indices for performance
        comparison and hierarchical spatial operations. The Quadtrees will be
        available alongside the existing KD-tree indices.
        """
        if self._quadtree_enabled:
            return  # Already enabled

        # Register Quadtree versions of the default indices
        self.spatial_index.register_index(
            name="agents_quadtree",
            data_getter=lambda: list(self._agent_objects.values()),
            position_getter=lambda a: a.position,
            filter_func=lambda a: getattr(a, "alive", True),
            index_type="quadtree",
        )

        self.spatial_index.register_index(
            name="resources_quadtree",
            data_reference=self.resources,
            position_getter=lambda r: r.position,
            filter_func=None,
            index_type="quadtree",
        )

        self._quadtree_enabled = True
        logger.info("Quadtree indices enabled for spatial queries")

    def enable_spatial_hash_indices(self, cell_size: Optional[float] = None) -> None:
        """Enable Spatial Hash Grid indices alongside existing KD-tree indices.

        Registers spatial-hash-based indices for agents and resources. Spatial hash
        indices provide near-constant-time neighborhood queries by inspecting only
        nearby buckets and support efficient dynamic updates.

        Parameters
        ----------
        cell_size : float, optional
            Size of each grid cell. If None, a heuristic based on environment
            size is used to choose a reasonable default.
        """
        if self._spatial_hash_enabled:
            return

        self.spatial_index.register_index(
            name="agents_hash",
            data_getter=lambda: list(self._agent_objects.values()),
            position_getter=lambda a: a.position,
            filter_func=lambda a: getattr(a, "alive", True),
            index_type="spatial_hash",
            cell_size=cell_size,
        )

        self.spatial_index.register_index(
            name="resources_hash",
            data_reference=self.resources,
            position_getter=lambda r: r.position,
            filter_func=None,
            index_type="spatial_hash",
            cell_size=cell_size,
        )

        self._spatial_hash_enabled = True
        logger.info("Spatial hash indices enabled for spatial queries (cell_size=%s)", cell_size)

    # Resource IDs are managed by ResourceManager

    def consume_resource(self, resource: Any, amount: float) -> float:
        """Consume resources from a specific resource node.

        Parameters
        ----------
        resource : Resource
            Resource to consume from
        amount : float
            Amount to consume

        Returns
        -------
        float
            Actual amount consumed
        """
        return self.resource_manager.consume_resource(resource, amount)

    def initialize_resources(self, distribution: Union[Dict[str, Any], Callable]) -> None:
        """Initialize resources in the environment using ResourceManager.

        Creates initial resource nodes based on the provided distribution
        configuration. Resources are placed according to the distribution
        parameters and assigned proper amounts.

        Parameters
        ----------
        distribution : dict or callable
            Resource distribution configuration specifying how resources
            should be placed in the environment. Can include parameters
            like density, clustering, amount ranges, etc.

        Notes
        -----
        This method delegates to ResourceManager for actual resource creation
        and then synchronizes the environment's resource list with the manager.
        The next_resource_id counter is also synchronized to ensure unique IDs.
        """
        # Use ResourceManager to initialize resources (passes through to original logic)
        resources = self.resource_manager.initialize_resources(distribution)

        # Update environment's resource list to match ResourceManager
        self.resources = self.resource_manager.resources

        # Update cached total resources after initialization
        self.cached_total_resources = sum(r.amount for r in self.resources)

        # Resource IDs are fully managed by ResourceManager

    def remove_agent(self, agent: Any) -> None:
        """Remove an agent from the environment.

        Handles complete agent removal including death recording, cleanup of
        internal data structures, and spatial index updates. This is typically
        called when an agent dies or is otherwise removed from the simulation.

        Parameters
        ----------
        agent : Agent
            The agent object to remove. Must have an agent_id attribute.

        Notes
        -----
        This method:
        - Records the death event for metrics tracking
        - Removes the agent from internal object mapping
        - Removes the agent from PettingZoo's agent list
        - Cleans up all PettingZoo state dictionaries
        - Refreshes spatial-index references from the current live agent map
        - Cleans up agent observation data
        """
        # Log agent removal before processing
        logger.debug(
            "agent_removed",
            agent_id=agent.agent_id,
            agent_type=agent.__class__.__name__,
            cause=getattr(agent, "death_cause", "unknown"),
            lifespan=self.time - getattr(agent, "birth_time", 0),
            final_resources=getattr(agent, "resource_level", 0),
            final_health=getattr(agent, "current_health", 0),
            generation=getattr(agent, "generation", 0),
            step=self.time,
            remaining_agents=len(self.agents) - 1,
        )

        agent_id = agent.agent_id
        death_time = self.time
        death_cause = getattr(agent, "death_cause", "unknown")

        self.record_death()

        # Update agent death in database
        if hasattr(self, "db") and self.db is not None:
            try:
                self.db.update_agent_death(agent_id=agent_id, death_time=death_time, cause=death_cause)
            except Exception as e:
                logger.warning(
                    "Failed to update agent death in database",
                    agent_id=agent_id,
                    death_time=death_time,
                    error=str(e),
                )

        was_registered = agent_id in self._agent_objects
        if was_registered:
            del self._agent_objects[agent_id]
            self._untrack_live_genome_id(getattr(agent, "genome_id", None))
        self._alive_agents.discard(agent_id)
        if agent_id in self.agents:
            self.agents.remove(agent_id)  # Remove from PettingZoo agents list

        # Check for population milestones after removal
        current_population = len(self.agents)
        milestones = [1, 10, 25, 50, 100, 250, 500, 1000, 5000, 10000]

        # Find the closest milestone (checking for decline)
        for milestone in milestones:
            if milestone not in self._logged_population_milestones:
                if current_population < milestone:
                    # Log this milestone
                    agent_type_counts = {}
                    for agent in self._agent_objects.values():
                        agent_type = agent.__class__.__name__
                        agent_type_counts[agent_type] = agent_type_counts.get(agent_type, 0) + 1

                    logger.info(
                        "population_milestone_reached",
                        milestone=milestone,
                        current_population=current_population,
                        step=self.time,
                        agent_types=agent_type_counts,
                        direction="decline",
                    )

                    self._logged_population_milestones.add(milestone)
                    break

        # Clean up PettingZoo state dictionaries to prevent stale references
        if agent_id in self._cumulative_rewards:
            del self._cumulative_rewards[agent_id]
        if agent_id in self.rewards:
            del self.rewards[agent_id]
        if agent_id in self.terminations:
            del self.terminations[agent_id]
        if agent_id in self.truncations:
            del self.truncations[agent_id]
        if agent_id in self.infos:
            del self.infos[agent_id]
        if agent_id in self.observations:
            del self.observations[agent_id]

        # Update agent_selection if necessary
        if self.agent_selection == agent_id or not self.agents:
            self._next_agent()

        # Refresh spatial-index references from the current live agent map, matching
        # add_agent(). mark_positions_dirty() alone leaves the removed agent in
        # SpatialIndex._agents until the next birth.
        self.spatial_index.mark_positions_dirty()
        self.spatial_index.set_references(list(self._agent_objects.values()), self.resources)
        if agent_id in self.agent_observations:
            del self.agent_observations[agent_id]

        # Dead genome IDs stay unique for the rest of the simulation, but they
        # do not need to remain in the bounded in-memory cache. Eviction only
        # happens above the cap; uniqueness is preserved by the DB or registry.
        self._trim_genome_id_cache()

    def update(self) -> None:
        """Update environment state for current time step.

        Performs a full environment update including resource regeneration,
        metrics calculation, spatial index updates, and time advancement.
        This method is called once per simulation step to advance the world state.

        The update process includes:
        - Resource regeneration and decay using ResourceManager
        - Metrics calculation and logging for current state
        - Spatial index updates for efficient proximity queries
        - Counter resets for step-specific tracking
        - Time step increment

        Raises
        ------
        Exception
            If any critical update operation fails, the exception is logged
            and re-raised to halt the simulation.

        Notes
        -----
        This method should be called after all agents have taken their actions
        for the current time step but before the next step begins.
        """
        try:
            # Update resources using ResourceManager
            resource_stats = self.resource_manager.update_resources(self.time)

            # Update cached total resources incrementally using per-step deltas,
            # then clamp to zero to prevent negative drift from float arithmetic.
            self.cached_total_resources = max(
                0.0,
                self.cached_total_resources
                + resource_stats["resources_regenerated"]
                - resource_stats["resources_consumed"],
            )

            # Log resource update statistics if needed
            if resource_stats["regeneration_events"] > 0:
                logger.debug(
                    "Resource update: %s resources regenerated",
                    resource_stats["regeneration_events"],
                )

            # Check resource levels periodically
            if self.time % 50 == 0:  # Check every 50 steps
                if self._initial_total_resources is None:
                    self._initial_total_resources = self.cached_total_resources

                if self._initial_total_resources > 0:
                    resource_ratio = self.cached_total_resources / self._initial_total_resources
                    active_resources = len([r for r in self.resources if r.amount > 0])

                    # Warn at different thresholds
                    if resource_ratio < 0.1 and not self._warned_10_percent:
                        logger.debug(
                            "resources_critically_low",
                            remaining_ratio=round(resource_ratio, 3),
                            remaining_total=round(self.cached_total_resources, 2),
                            active_nodes=active_resources,
                            total_nodes=len(self.resources),
                            step=self.time,
                            agents=len(self.agents),
                        )
                        self._warned_10_percent = True

                    elif resource_ratio < 0.25 and not self._warned_25_percent:
                        logger.debug(
                            "resources_running_low",
                            remaining_ratio=round(resource_ratio, 3),
                            remaining_total=round(self.cached_total_resources, 2),
                            active_nodes=active_resources,
                            step=self.time,
                        )
                        self._warned_25_percent = True

            # Calculate and log metrics
            metrics = self._calculate_metrics()
            self.metrics_tracker.update_metrics(
                metrics,
                db=self.db,
                time=self.time,
                agent_objects=self._agent_objects,
                resources=self.resources,
            )

            # Update spatial performance metrics
            spatial_stats = self.get_spatial_performance_stats()
            self.metrics_tracker.update_spatial_performance_metrics(spatial_stats)

            # Update spatial index (flushes any pending batch updates and rebuilds indices)
            self.spatial_index.update()

            # Decay temporal channel grids (DAMAGE_HEAT, TRAILS, ALLY_SIGNAL).
            # No-op when temporal grids are not in use or all channels have
            # gamma == 1.0.
            if hasattr(self, "temporal_grids") and self.temporal_grids is not None:
                try:
                    self.temporal_grids.apply_decay()
                except Exception as exc:
                    logger.warning(
                        "temporal_grid_decay_failed",
                        error_type=type(exc).__name__,
                        error_message=str(exc),
                    )

            # Reset counters for next step
            self.resources_shared_this_step = 0
            self.combat_encounters_this_step = 0
            self.successful_attacks_this_step = 0

            # Accumulate step-level perception stats into cumulative totals, then
            # reset the step-level accumulators so each step reflects only its own
            # perception activity.
            for key, value in self._perception_profile.items():
                self._perception_profile_cumulative[key] += value
            self._reset_perception_profile_step()

            # Log milestone every 100 steps
            if self.time % 100 == 0 and self.time > 0:
                # Single-pass aggregation for milestone metrics
                agents_alive = 0
                health_sum = 0.0
                resource_sum = 0.0
                agent_type_counts: Dict[str, int] = {}
                for agent in self._agent_objects.values():
                    agents_alive += 1
                    combat_comp = agent.get_component("combat")
                    health_sum += combat_comp.health if combat_comp else 0.0
                    resource_sum += agent.resource_level
                    agent_cls = agent.__class__.__name__
                    agent_type_counts[agent_cls] = agent_type_counts.get(agent_cls, 0) + 1
                avg_health = health_sum / agents_alive if agents_alive else 0.0
                avg_resources = resource_sum / agents_alive if agents_alive else 0.0

                logger.info(
                    "simulation_milestone",
                    step=self.time,
                    agents_alive=agents_alive,
                    total_resources=self.cached_total_resources,
                    resource_nodes=len([r for r in self.resources if r.amount > 0]),
                    avg_agent_health=round(avg_health, 2),
                    avg_agent_resources=round(avg_resources, 2),
                    agent_types=agent_type_counts,
                    combat_encounters=getattr(self, "combat_encounters_this_step", 0),
                    resources_shared=getattr(self, "resources_shared_this_step", 0),
                )

            # Increment time step
            self.time += 1

        except (RuntimeError, ValueError, AttributeError) as e:
            logger.error("environment_update_error", error=str(e), exc_info=True)
            raise

    def _calculate_metrics(self) -> Dict[str, Any]:
        """Calculate various metrics for the current simulation state.

        Computes comprehensive metrics about the current state of the simulation
        including agent statistics, resource distribution, population dynamics,
        and interaction patterns. These metrics are used for analysis and
        database logging.

        Returns
        -------
        dict
            Dictionary containing calculated metrics with keys like:
            - agent_count: Number of active agents
            - resource_count: Number of resource nodes
            - total_resources: Sum of all resource amounts
            - average_health: Mean agent health
            - population_density: Agents per unit area
            - And other simulation-specific metrics

        Notes
        -----
        This method delegates to MetricsTracker for actual calculations,
        passing the current agent objects, resources, time, and configuration.
        """
        return self.metrics_tracker.calculate_metrics(self._agent_objects, self.resources, self.time, self.config)

    def get_next_agent_id(self) -> str:
        """Generate a unique short ID for an agent using environment's seed.

        Returns
        -------
        str
            A unique short ID string
        """
        # Delegate to identity service (respects deterministic seed if set)
        return self.identity.agent_id()

    def state(self) -> EnvironmentState:
        """Get current environment state (PettingZoo AECEnv requirement).

        Creates an EnvironmentState object containing the current state of all
        agents, resources, and environment properties for serialization and
        analysis purposes.

        Returns
        -------
        EnvironmentState
            Immutable snapshot of the current environment state containing:
            - All agent states and positions
            - Resource locations and amounts
            - Environment dimensions and time
            - Spatial index state
        """
        return EnvironmentState.from_environment(self)

    def is_valid_position(self, position: Tuple[float, float]) -> bool:
        """Check if a position is valid within the environment bounds.

        Validates that the given coordinates are within the rectangular bounds
        of the environment grid, inclusive of the boundary values. This is used
        for boundary checking before agent movement and resource placement.

        Parameters
        ----------
        position : tuple of float
            (x, y) coordinates to check, where x is the horizontal position
            and y is the vertical position

        Returns
        -------
        bool
            True if position is within bounds [0, width] x [0, height] inclusive,
            False otherwise. Note that boundary values (0, width, height) are
            considered valid positions.
        """
        x, y = position
        return (0 <= x <= self.width) and (0 <= y <= self.height)

    def record_birth(self) -> None:
        """Record a birth event in the metrics tracker.

        Increments the birth counter in the metrics tracker to track population
        dynamics and reproduction statistics. This is called whenever a new
        agent is created through reproduction or initial spawning.
        """
        self.metrics_tracker.record_birth()

    def record_death(self) -> None:
        """Record a death event in the metrics tracker.

        Increments the death counter in the metrics tracker to track population
        dynamics and mortality statistics. This is called whenever an agent
        dies due to starvation, combat, or other causes.
        """
        self.metrics_tracker.record_death()

    def record_combat_encounter(self) -> None:
        """Record a combat encounter event.

        Increments the combat encounter counter to track the frequency of
        combat interactions between agents. Used for analyzing conflict
        patterns and agent behavior.
        """
        self.metrics_tracker.record_combat_encounter()

    def record_successful_attack(self) -> None:
        """Record a successful attack event.

        Increments the successful attack counter to track combat effectiveness
        and agent combat success rates. This helps analyze combat dynamics
        and evolutionary fitness.
        """
        self.metrics_tracker.record_successful_attack()

    def record_resources_shared(self, amount: float) -> None:
        """Record resources shared between agents.

        Tracks cooperative resource sharing behavior by recording the amount
        of resources transferred between agents. Updates both the metrics
        tracker and internal counters for step-level and total tracking.

        Parameters
        ----------
        amount : float
            The amount of resources that were shared between agents. Must be
            a positive value representing the resource transfer amount.

        Notes
        -----
        This method updates three tracking variables:
        - MetricsTracker for long-term statistics and database logging
        - self.resources_shared for total resources shared across simulation
        - self.resources_shared_this_step for per-step tracking and analysis
        """
        self.metrics_tracker.record_resources_shared(amount)
        self.resources_shared += amount
        self.resources_shared_this_step += amount

    def close(self) -> None:
        """Clean up environment resources and close database connections.

        Properly closes any open database connections to ensure data integrity
        and prevent resource leaks. This method should be called when the
        environment is no longer needed or when shutting down the simulation.

        Notes
        -----
        This method safely handles cases where the database connection may
        not exist or may already be closed, preventing exceptions during
        cleanup operations.
        """
        # Ensure memmap-backed files are flushed; delete based on config
        # (default: keep for reuse).
        memmap_cfg = getattr(self.config, "memmap", None) if self.config else None
        if memmap_cfg is not None:
            delete_memmap = bool(getattr(memmap_cfg, "delete_on_close", False))
        else:
            # Legacy fallback to ResourceConfig.memmap_delete_on_close.
            delete_memmap = bool(
                getattr(
                    getattr(self.config, "resources", ResourceConfig()),
                    "memmap_delete_on_close",
                    False,
                )
            )

        if hasattr(self, "resource_manager") and self.resource_manager is not None:
            try:
                self.resource_manager.cleanup_memmap(delete_file=delete_memmap)
            except Exception as e:
                logger.error(
                    "memmap_cleanup_failed",
                    error_type=type(e).__name__,
                    error_message=str(e),
                    exc_info=True,
                )

        # Tear down environmental and temporal grids independently from
        # resource-manager availability so partial-init/failure cases still
        # release memmap files and handles.
        for attr in ("environmental_grids", "temporal_grids"):
            grid_mgr = getattr(self, attr, None)
            if grid_mgr is not None:
                try:
                    grid_mgr.close(delete_files=delete_memmap)
                except Exception as exc:
                    logger.error(
                        "memmap_grid_cleanup_failed",
                        grid=attr,
                        error_type=type(exc).__name__,
                        error_message=str(exc),
                        exc_info=True,
                    )
        if hasattr(self, "db") and self.db is not None:
            self.db.close()

    def add_agent(self, agent: Any, flush_immediately: bool = False, defer_spatial_update: bool = False) -> None:
        """Add an agent to the environment with efficient database logging.

        Registers a new agent in the environment, adding it to internal tracking
        structures, the spatial index, and optionally logging its creation to
        the database. This method handles all necessary setup for a new agent.

        Parameters
        ----------
        agent : Agent
            The agent object to add. Must have attributes like agent_id, position,
            resource_level, etc. The agent should be properly initialized before
            being added to the environment.
        flush_immediately : bool, optional
            If True, immediately flush the agent buffer to the database to ensure
            the agent is committed before any actions are processed. This is useful
            for agents created during simulation (e.g., through reproduction) to
            prevent foreign key constraint violations. Default is False.
        defer_spatial_update : bool, optional
            If True, skip calling ``set_references`` on the spatial index for this
            individual addition.  The spatial index is still marked dirty so it
            will rebuild on the next query.  Pass ``True`` when adding many agents
            in a batch and call ``spatial_index.set_references`` once after the
            batch is complete to avoid O(N²) overhead. Marking positions dirty
            alone is not sufficient because references are unchanged until
            ``set_references`` is called. Default is False.

        Notes
        -----
        This method:
        - Extracts agent data for database logging
        - Adds agent to internal object mapping and PettingZoo agent list
        - Marks spatial index as dirty for next update
        - Batch logs agent data to database if available
        - Creates observation tracking for the agent
        - Optionally flushes agent buffer immediately if flush_immediately=True

        The agent data logged includes birth time, position, resources, health,
        genome information (if applicable), and action weights.
        """
        self._require_compatible_agent_observation_layout(agent)

        # If the agent supports dependency injection, supply services and config
        try:
            # Spatial service is required for agent act()/perception; ensure present
            if hasattr(agent, "spatial_service"):
                agent.spatial_service = self.spatial_service
            else:
                setattr(agent, "spatial_service", self.spatial_service)

            # Optional services: inject only when missing/None
            if hasattr(agent, "metrics_service") and agent.metrics_service is None:
                agent.metrics_service = self.metrics_service
            if hasattr(agent, "logging_service") and agent.logging_service is None:
                agent.logging_service = EnvironmentLoggingService(self)
            if hasattr(agent, "validation_service") and agent.validation_service is None:
                agent.validation_service = EnvironmentValidationService(self)
            if hasattr(agent, "time_service") and agent.time_service is None:
                agent.time_service = EnvironmentTimeService(self)
            if hasattr(agent, "lifecycle_service") and agent.lifecycle_service is None:
                agent.lifecycle_service = EnvironmentAgentLifecycleService(self)
            if hasattr(agent, "config") and getattr(agent, "config", None) is None:
                agent.config = self.config

            # Environment reference for action/observation space access
            if hasattr(agent, "environment"):
                agent.environment = self
            else:
                setattr(agent, "environment", self)

            # Validate required dependencies after injection
            if getattr(agent, "spatial_service", None) is None:
                raise ValueError("Agent %s missing spatial_service after injection" % getattr(agent, "agent_id", "?"))
        except (AttributeError, ValueError, TypeError) as e:
            logger.error(
                "service_injection_failed",
                agent_id=getattr(agent, "agent_id", "unknown"),
                error_type=type(e).__name__,
                error_message=str(e),
            )
            raise

        # Generate and set genome_id if not already set
        if not agent.genome_id or agent.genome_id == "":
            parent_ids = agent.state.parent_ids

            # Create uniqueness checker callback. The in-memory cache is the
            # fast path. While the cache is a complete historical set, a miss
            # means the ID is free. After eviction, uniqueness is guaranteed by:
            # - the database, which keeps every assigned genome_id for this
            #   simulation, including dead agents (fail closed on query errors);
            # - Identity._genome_id_registry when no database is attached.
            #   Registry counters only increase, so a dead generated ID cannot
            #   be issued again in this process.
            def check_genome_id_exists(genome_id: str) -> bool:
                """Check if a genome_id exists for this simulation."""
                # Fast path: in-memory cache avoids DB round-trips during bulk creation
                if genome_id in self._genome_id_cache:
                    return True
                # A complete, successfully loaded cache is authoritative: a miss
                # means the ID has never been assigned in this simulation.
                if self._genome_id_cache_loaded and self._genome_id_cache_complete:
                    return False
                # Incomplete cache (preload failed or dead IDs were evicted).
                if not hasattr(self, "db") or self.db is None:
                    return self._genome_id_known_to_identity_registry(genome_id)
                try:
                    from farm.database.models import AgentModel
                    result = self.db._execute_in_transaction(
                        lambda session: session.query(AgentModel)
                        .filter(
                            AgentModel.simulation_id == self.simulation_id,
                            AgentModel.genome_id == genome_id,
                        )
                        .first()
                        is not None
                    )
                    # Do not refill a bounded/incomplete cache with historical
                    # IDs: that would undo eviction. Live IDs stay cached, and
                    # newly assigned IDs are recorded by _remember_genome_id.
                    if result and self._genome_id_cache_complete:
                        self._genome_id_cache.add(genome_id)
                    # False results are not cached: Identity.genome_id() exits
                    # the checker loop on the first False, so the same absent ID
                    # is never queried twice within a single add_agent call.
                    return result
                except Exception as exc:
                    # Fail closed: a query error is not evidence that the ID is free.
                    logger.error(
                        "genome_id_existence_check_failed",
                        simulation_id=self.simulation_id,
                        genome_id=genome_id,
                        error_type=type(exc).__name__,
                        error_message=str(exc),
                    )
                    raise

            genome_id = self.identity.genome_id(
                parent_ids=parent_ids,
                existing_genome_checker=check_genome_id_exists,
            )
            # Update genome_id in agent state
            agent.state._state = agent.state._state.model_copy(update={"genome_id": str(genome_id)})
            # Update in-memory cache so subsequent agents don't need a DB query
            self._remember_genome_id(str(genome_id))
        else:
            # Agent already has a genome_id; register it so subsequent
            # generation cannot collide with it, including after cache eviction.
            self._remember_genome_id(agent.genome_id)

        agent_data = [
            {
                "simulation_id": self.simulation_id,
                "agent_id": agent.agent_id,
                "birth_time": self.time,
                "agent_type": getattr(agent, "agent_type", agent.__class__.__name__),
                "position": agent.position,
                "initial_resources": agent.resource_level,
                "starting_health": self._get_agent_starting_health(agent),
                "genome_id": agent.genome_id,
                "generation": getattr(agent, "generation", 0),
                "action_weights": self._get_agent_action_weights(agent),
            }
        ]

        # Add to environment
        self._agent_objects[agent.agent_id] = agent
        self._track_live_genome_id(agent.genome_id)
        # All agents must have `alive=True` when added; `Agent.__init__` guarantees this.
        # The getattr default (True) provides a safety fallback for test stubs that may
        # omit the attribute.
        if getattr(agent, "alive", True):
            self._alive_agents.add(agent.agent_id)
        self.agents.append(agent.agent_id)  # Add to PettingZoo agents list

        # Initialize PettingZoo state dictionaries for the new agent
        self.rewards[agent.agent_id] = 0
        self._cumulative_rewards[agent.agent_id] = 0
        self.terminations[agent.agent_id] = False
        self.truncations[agent.agent_id] = False
        self.infos[agent.agent_id] = {}
        # Initialize observation with zeros since agent_observations isn't set up yet
        self.observations[agent.agent_id] = np.zeros(self._observation_space.shape, dtype=self._observation_space.dtype)

        # Mark positions as dirty when new agent is added
        self.spatial_index.mark_positions_dirty()

        # Update spatial index references to include the new agent.
        # Skip when defer_spatial_update=True to allow callers to batch many
        # additions and call set_references once at the end.
        if not defer_spatial_update:
            self.spatial_index.set_references(list(self._agent_objects.values()), self.resources)

        # Batch log to database using SQLAlchemy
        if self.db is not None:
            self.db.logger.log_agents_batch(agent_data)

            # Optionally flush immediately to ensure agent is committed before actions
            if flush_immediately:
                self.db.logger.flush_all_buffers()

        # Bound the cache only after the new agent is registered and persisted,
        # so its genome ID is treated as live and remains queryable in the DB.
        self._trim_genome_id_cache()

        self.agent_observations[agent.agent_id] = AgentObservation(
            self.observation_config, self.channel_registry
        )

        # Record birth in metrics tracker (only for agents created during simulation, not initial population)
        if self.time > 0:  # Only record births for agents created after simulation starts
            self.record_birth()

        # Log agent addition
        logger.debug(
            "agent_added",
            agent_id=agent.agent_id,
            agent_type=agent.__class__.__name__,
            position=agent.position,
            initial_resources=agent.resource_level,
            # Avoid redundant lookups for combat component
            initial_health=(agent.get_component("combat").health if agent.get_component("combat") else 0.0),
            generation=getattr(agent, "generation", 0),
            genome_id=getattr(agent, "genome_id", None),
            step=self.time,
            total_agents=len(self.agents),
        )

        # Check for population milestones
        current_population = len(self.agents)
        milestones = [1, 10, 25, 50, 100, 250, 500, 1000, 5000, 10000]

        # Find the closest milestone
        for milestone in milestones:
            # Check if we just crossed this milestone (either direction)
            if milestone not in self._logged_population_milestones:
                if current_population >= milestone:
                    # Log this milestone
                    agent_type_counts = {}
                    for agent in self._agent_objects.values():
                        agent_type = agent.__class__.__name__
                        agent_type_counts[agent_type] = agent_type_counts.get(agent_type, 0) + 1

                    logger.info(
                        "population_milestone_reached",
                        milestone=milestone,
                        current_population=current_population,
                        step=self.time,
                        agent_types=agent_type_counts,
                        direction="growth",
                    )

                    self._logged_population_milestones.add(milestone)
                    break

    def rollback_partial_agent_add(self, agent_id: str) -> bool:
        """Best-effort rollback for an agent add that failed mid-flight.

        This compensates for failures that happen after internal structures,
        metrics, or database state may have been updated, but before the add
        operation is considered successful by the caller.
        """
        try:
            rolled_back_agent = self._agent_objects.get(agent_id)
            if rolled_back_agent is not None:
                del self._agent_objects[agent_id]
                self._untrack_live_genome_id(getattr(rolled_back_agent, "genome_id", None))
            self._alive_agents.discard(agent_id)
            if agent_id in self.agents:
                self.agents.remove(agent_id)

            for mapping_name in (
                "rewards",
                "_cumulative_rewards",
                "terminations",
                "truncations",
                "infos",
                "observations",
                "agent_observations",
            ):
                mapping = getattr(self, mapping_name, None)
                if hasattr(mapping, "pop"):
                    mapping.pop(agent_id, None)
        except Exception:
            logger.exception(
                "environment_partial_agent_add_cleanup_failed",
                agent_id=agent_id,
                step=self.time,
            )
            return False

        # Rebuild spatial references so removed agents are not query-visible.
        try:
            if hasattr(self, "spatial_index") and self.spatial_index is not None:
                self.spatial_index.set_references(list(self._agent_objects.values()), self.resources)
        except Exception:
            logger.exception(
                "environment_partial_agent_add_spatial_cleanup_failed",
                agent_id=agent_id,
                step=self.time,
            )
            return False

        # Undo birth metric increment when it was recorded in this step.
        try:
            if (
                self.time > 0
                and hasattr(self, "metrics_tracker")
                and self.metrics_tracker is not None
                and hasattr(self.metrics_tracker, "step_metrics")
                and getattr(self.metrics_tracker.step_metrics, "births", 0) > 0
            ):
                self.metrics_tracker.step_metrics.births -= 1
        except Exception:
            logger.exception(
                "environment_partial_agent_add_metric_rollback_failed",
                agent_id=agent_id,
                step=self.time,
            )

        # If a DB row for this agent was persisted, remove it as compensation.
        # This avoids polluting death analytics with rollback-only artifacts.
        try:
            if (
                hasattr(self, "db")
                and self.db is not None
            ):
                # Compensate pending logger buffers first so the rolled-back
                # agent cannot be inserted on a later flush.
                logger_obj = getattr(self.db, "logger", None)
                drop_pending = getattr(logger_obj, "discard_pending_agents", None)
                if callable(drop_pending):
                    drop_pending([agent_id])

            if (
                hasattr(self, "db")
                and self.db is not None
                and hasattr(self.db, "_execute_in_transaction")
            ):
                from farm.database.models import AgentModel

                def _delete_agent_row(session):
                    row = (
                        session.query(AgentModel)
                        .filter(
                            AgentModel.simulation_id == self.simulation_id,
                            AgentModel.agent_id == agent_id,
                        )
                        .first()
                    )
                    if row is None:
                        return False
                    session.delete(row)
                    return True

                self.db._execute_in_transaction(_delete_agent_row)
        except Exception:
            logger.exception(
                "environment_partial_agent_add_db_rollback_failed",
                agent_id=agent_id,
                step=self.time,
            )

        return agent_id not in self._agent_objects and agent_id not in self.agents

    def cleanup(self) -> None:
        """Clean up environment resources.

        Properly closes database connections and flushes any pending data
        to ensure no data loss. This method should be called when the
        simulation is finished or the environment is being destroyed.

        Notes
        -----
        This method:
        - Flushes all pending database buffers
        - Closes database connections gracefully
        - Handles errors during cleanup to prevent crashes

        Cleanup errors are logged but do not raise exceptions to allow
        for graceful shutdown even if some resources fail to close properly.
        """
        try:
            if hasattr(self, "db") and self.db is not None:
                # Use logger for buffer flushing. close() already clears
                # logger.db, so skip a second flush on an already-closed database.
                db_logger = getattr(self.db, "logger", None)
                if db_logger is not None and getattr(db_logger, "db", None) is not None:
                    db_logger.flush_all_buffers()
                self.db.close()
        except (OSError, AttributeError, ValueError) as e:
            logger.error(
                "environment_cleanup_error",
                error_type=type(e).__name__,
                error_message=str(e),
            )

    def __del__(self) -> None:
        """Ensure cleanup on deletion.

        Destructor that calls cleanup() to ensure proper resource cleanup
        when the Environment object is garbage collected. This provides
        a safety net in case cleanup() is not called explicitly.

        Notes
        -----
        While this provides a backup cleanup mechanism, it's better practice
        to call cleanup() explicitly rather than relying on the destructor,
        as the timing of garbage collection is not guaranteed in Python.
        This destructor ensures database connections are properly closed and
        any buffered data is flushed to prevent data loss.
        """
        self.cleanup()

    def action_space(self, agent: Optional[str] = None) -> spaces.Discrete:
        """Get the action space for an agent (PettingZoo API).

        Returns the action space defining all possible actions an agent can take.
        The action space is dynamically configured based on enabled actions and
        may change during curriculum learning or action pruning scenarios.

        Parameters
        ----------
        agent : str, optional
            Agent ID. If None, returns the general action space that applies
            to all agents. The action space is the same for all agents in
            this environment.

        Returns
        -------
        gymnasium.spaces.Discrete
            The action space containing all enabled actions. Each action is
            represented by an integer index from 0 to n_actions-1, where
            n_actions is the number of currently enabled actions.

        Notes
        -----
        - The mapping from indices → actions follows the current `_action_mapping`
          order, which can change at runtime via `update_action_space`.
        - RL agents should be resilient to dynamic action-space size changes or
          update policies that keep the space fixed during training.
        """
        return self._action_space

    def enabled_action_index(self, action_name: str) -> int:
        """Return the current ``step`` index for ``action_name``.

        Indices follow the enabled mapping and compact when
        ``enabled_actions`` or ``update_action_space`` restricts the space.
        """
        for index, mapped_name in enumerate(self._action_mapping.values()):
            if mapped_name == action_name:
                return index
        raise ValueError(
            f"Action {action_name!r} is not enabled in the current action space"
        )

    def observation_space(self, agent: Optional[str] = None) -> spaces.Box:
        """Get the observation space for an agent (PettingZoo API).

        Returns the observation space defining the shape and data type of
        observations provided to agents. The observation space is configured
        based on the observation configuration and includes multiple channels
        for different types of environmental information.

        Parameters
        ----------
        agent : str, optional
            Agent ID. If None, returns the general observation space that applies
            to all agents. All agents receive observations with the same shape
            and structure.

        Returns
        -------
        gymnasium.spaces.Box
            The observation space defining the shape and bounds of observations.
            Shape is (C, S, S) where C is the run's resolved channel count,
            S = 2*R + 1, and R is the observation radius. Values are
            normalized to [0, 1] range.

        Notes
        -----
        - The dtype reflects the configured torch dtype mapped to a numpy dtype
          for space definition (bfloat16 maps to float32 for numpy compatibility).
        - Channel layout is defined by the channel registry in `farm.core.channels`.
        """
        return self._observation_space

    def observe(self, agent: str) -> np.ndarray:
        """Returns the observation an agent currently can make.

        Required by PettingZoo API. Generates a multi-channel observation tensor
        containing the agent's local view of the environment, including nearby
        resources, agents, and the agent's own state.

        Parameters
        ----------
        agent : str
            Agent identifier for which to generate the observation

        Returns
        -------
        np.ndarray
            Observation tensor for the agent with shape (channels, height, width).
            If the agent is dead or doesn't exist, returns a zero tensor of
            the appropriate shape. Values are normalized to [0, 1] range.
        """
        return self._get_observation(agent)

    @staticmethod
    def _record_resolved_observation_channels(config: Any) -> List[str]:
        """Resolve ``observation.channels`` and persist the list on ``config``."""
        observation_config = resolve_observation_config(config)
        resolved = resolve_observation_channels(observation_config.channels)
        require_observation_channel_world_sources(resolved, observation_config, config)
        if getattr(config, "observation", None) is None:
            config.observation = ObservationConfig(channels=list(resolved))
        else:
            config.observation.channels = list(resolved)
        return resolved

    def _require_compatible_agent_observation_layout(self, agent: Any) -> None:
        """Reject agents whose perception layout disagrees with this run."""
        get_component = getattr(agent, "get_component", None)
        if not callable(get_component):
            return
        perception = get_component("perception")
        observation = getattr(perception, "agent_observation", None) if perception is not None else None
        registry = getattr(observation, "registry", None)
        if registry is None:
            return
        agent_channels = registered_channel_names(registry)
        expected = list(getattr(self, "resolved_observation_channels", []) or [])
        if expected and agent_channels != expected:
            raise ValueError(
                "Agent observation channels "
                f"{agent_channels} do not match this run's channels {expected}"
            )

    def _require_enabled_observation_channel(self, name: str) -> None:
        """Raise when ``name`` is a registered channel disabled for this run."""
        enabled = getattr(self, "resolved_observation_channels", None)
        if not enabled or name in enabled:
            return
        try:
            get_channel_registry().get_handler(name)
        except KeyError:
            return
        raise ValueError(
            f"Channel '{name}' is disabled for this run; enabled channels: {list(enabled)}"
        )

    def _setup_observation_space(self, config: Optional[Any]) -> None:
        """Setup the observation space based on configuration.

        Parameters
        ----------
        config : object, optional
            Configuration object containing observation settings.
        """
        observation_config = resolve_observation_config(config)
        resolved_channels = resolve_observation_channels(observation_config.channels)
        require_observation_channel_world_sources(
            resolved_channels,
            observation_config,
            config,
            self,
        )
        # ``enable_metrics`` only drives benchmarking instrumentation
        # (per-store ``.item()`` syncs and non-zero counts) that is never
        # consumed during a live simulation. It is a measurable cost on the hot
        # observation path, so force it off for the environment-owned config.
        # Benchmarks/tests that need these metrics construct ``AgentObservation``
        # directly with their own config and are unaffected.
        observation_updates = {"channels": list(resolved_channels)}
        if observation_config.enable_metrics:
            observation_updates["enable_metrics"] = False
        observation_config = observation_config.model_copy(update=observation_updates)
        self.observation_config = observation_config
        self.resolved_observation_channels = list(resolved_channels)
        self.channel_registry = build_channel_registry(resolved_channels)
        self.num_observation_channels = self.channel_registry.num_channels
        self._zero_observation_windows: Dict[tuple, torch.Tensor] = {}
        S = 2 * self.observation_config.R + 1
        # Robust numpy dtype mapping from torch dtype or string
        torch_dtype = (
            getattr(torch, self.observation_config.dtype)
            if isinstance(self.observation_config.dtype, str)
            else self.observation_config.dtype
        )
        if torch_dtype in (torch.float32, torch.float):
            np_dtype = np.float32
        elif torch_dtype in (torch.float64, torch.double):
            np_dtype = np.float64
        elif torch_dtype in (torch.float16, torch.half):
            np_dtype = np.float16
        elif torch_dtype == torch.bfloat16:
            # numpy has no bfloat16; use float32 for the observation space dtype
            np_dtype = np.float32
        else:
            np_dtype = np.float32
        self._observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.num_observation_channels, S, S), dtype=np_dtype
        )

    def _setup_action_space(self) -> None:
        """Setup the action space with all available actions."""
        # Use only the enabled actions from the mapping instead of full ActionType enum
        self._action_space = spaces.Discrete(len(self._action_mapping))

        # Create a list of enabled ActionType values for dynamic remapping
        # This ensures consistent ordering: action index 0 maps to first enabled action, etc.
        self._enabled_action_types = list(self._action_mapping.keys())

    def update_action_space(self, new_enabled_actions: Optional[List[str]] = None) -> None:
        """Update the action space when enabled actions configuration changes.

        This method should be called when the curriculum or configuration
        changes the set of enabled actions mid-simulation. It updates the
        action mapping, recreates the enabled action types list, and resizes
        the action space accordingly.

        Parameters
        ----------
        new_enabled_actions : list of str, optional
            New list of action names to enable. If None, restores full action space.
            Each action name should correspond to an action in the registry
            (e.g., ["move", "gather", "attack"]).

        Notes
        -----
        This method:
        - Updates self.config.enabled_actions if new_enabled_actions provided
        - Reinitializes the action mapping with the new configuration
        - Recreates the enabled action types list for dynamic remapping
        - Resizes the action space to match the new number of enabled actions
        - Logs the updated action space size and available actions

        Warning: This changes the action space size, which may affect RL agents
        that are not designed to handle dynamic action spaces.
        """
        # Update config if new enabled actions provided
        if new_enabled_actions is not None:
            if self.config is None:
                # Create a basic config object if none exists
                self.config = SimulationConfig()
            # Use setattr for dynamic attribute assignment (same pattern as original code)
            setattr(self.config, "enabled_actions", new_enabled_actions)
        else:
            # If None is passed, remove the enabled_actions attribute to restore full space
            if self.config and hasattr(self.config, "enabled_actions"):
                delattr(self.config, "enabled_actions")

        # Reinitialize action mapping with new configuration
        self._initialize_action_mapping()

        # Update action space and enabled action types list
        self._setup_action_space()

        # Log the update
        available_actions = list(self._action_mapping.values())
        logger.info(
            "action_space_updated",
            action_count=len(available_actions),
            available_actions=available_actions,
        )

    def get_initial_agent_count(self) -> int:
        """Calculate the number of initial agents (born at time 0) dynamically.

        Counts how many agents were present at the start of the simulation
        by checking their birth_time attribute. This is useful for analysis
        and metrics that need to distinguish between initial population and
        agents born during the simulation.

        Returns
        -------
        int
            Number of agents with birth_time == 0, representing the initial
            population that was present when the simulation started.

        Notes
        -----
        This count is calculated dynamically by iterating through all current
        agents, so it only includes agents that are still alive. Dead agents
        are not counted even if they were part of the initial population.
        """
        return len([agent for agent in self._agent_objects.values() if getattr(agent, "birth_time", 0) == 0])

    # _create_initial_agents removed: agents should be created outside the environment

    # ------------------------------------------------------------------
    # Public APIs for environmental and temporal world grids
    # ------------------------------------------------------------------

    def set_environmental_layer(self, name: str, grid: np.ndarray) -> None:
        """Replace the environmental world layer ``name`` with ``grid``.

        Provides a single, well-typed entry point for populating
        OBSTACLES, TERRAIN_COST, or VISIBILITY world layers regardless of
        whether they are memmap-backed. ``grid`` must match
        ``(height, width)``.
        """

        if not hasattr(self, "environmental_grids"):
            raise RuntimeError("Environmental grids are not initialized")
        self._require_enabled_observation_channel(name)
        self.environmental_grids.set(name, grid)

    def deposit_temporal_events(
        self,
        channel: str,
        events: Iterable[Tuple[int, int, float]],
        *,
        accumulate: bool = True,
        clip_max: Optional[float] = 1.0,
    ) -> None:
        """Deposit ``(world_y, world_x, intensity)`` events into a temporal grid.

        Events outside the world are silently discarded. When the temporal
        grid manager is unavailable this method is a no-op so callers do
        not need to special-case the disabled configuration.
        """

        if not hasattr(self, "temporal_grids") or self.temporal_grids is None:
            return
        if channel not in self.temporal_grids:
            return
        self._require_enabled_observation_channel(channel)
        self.temporal_grids.deposit(
            channel, events, accumulate=accumulate, clip_max=clip_max
        )

    # ------------------------------------------------------------------
    # Memmap-aware observation helpers
    # ------------------------------------------------------------------

    def _make_environmental_layer_tensor(
        self, layer_name: str, ay: int, ax: int, R: int
    ) -> torch.Tensor:
        """Return a torch tensor cropped from an environmental world layer.

        The window comes from :class:`EnvironmentalGridManager`, which is
        backed by ``numpy.memmap`` when ``MemmapConfig.use_for_environmental``
        is enabled and by a plain ndarray otherwise. The returned tensor
        is on the configured observation device and has the configured
        dtype.
        """

        S = 2 * R + 1
        if not hasattr(self, "environmental_grids") or layer_name not in self.environmental_grids:
            return self._shared_zero_observation_window(S)
        if getattr(self.environmental_grids, "is_untouched", None) and self.environmental_grids.is_untouched(
            layer_name
        ):
            return self._shared_zero_observation_window(S)
        window_np = self.environmental_grids.get_window(
            layer_name, ay - R, ay + R + 1, ax - R, ax + R + 1
        )
        return self._np_window_to_tensor(window_np)

    def _shared_zero_observation_window(self, size: int) -> torch.Tensor:
        """Return a cached all-zero local window for untouched environmental layers."""
        key = (
            int(size),
            str(self.observation_config.device),
            str(self.observation_config.torch_dtype),
        )
        cached = self._zero_observation_windows.get(key)
        if cached is None:
            cached = torch.zeros(
                (size, size),
                dtype=self.observation_config.torch_dtype,
                device=self.observation_config.device,
            )
            self._zero_observation_windows[key] = cached
        return cached

    def _np_window_to_tensor(self, window_np: np.ndarray) -> torch.Tensor:
        """Convert a fresh numpy window into the configured observation tensor.

        Avoids an extra copy when the destination device/dtype already match
        the numpy array (the common ``cpu``/``float32`` case).
        """

        if (
            self.observation_config.device == "cpu"
            and self.observation_config.torch_dtype == torch.float32
            and window_np.dtype == np.float32
        ):
            return torch.from_numpy(window_np)
        return torch.tensor(
            window_np,
            dtype=self.observation_config.torch_dtype,
            device=self.observation_config.device,
            copy=False,
        )

    def _make_temporal_layer_tensor(
        self, channel_name: str, ay: int, ax: int, R: int
    ) -> torch.Tensor:
        """Return a torch tensor cropped from a temporal channel world grid.

        Mirrors :meth:`_make_environmental_layer_tensor` but pulls from the
        temporal grid manager. The returned ``(2R+1, 2R+1)`` tensor is
        passed straight to :class:`TransientEventHandler` via
        ``world_layers[channel_name]``, which copies it into the channel
        without any sparse → dense conversion.
        """

        S = 2 * R + 1
        if (
            not hasattr(self, "temporal_grids")
            or self.temporal_grids is None
            or channel_name not in self.temporal_grids
        ):
            return torch.zeros(
                (S, S),
                dtype=self.observation_config.torch_dtype,
                device=self.observation_config.device,
            )
        window_np = self.temporal_grids.get_window(
            channel_name, ay - R, ay + R + 1, ax - R, ax + R + 1
        )
        return self._np_window_to_tensor(window_np)

    def _get_observation(self, agent_id: str) -> np.ndarray:
        """Generate an observation for a specific agent.

        Creates a multi-channel observation tensor containing information about
        the local environment around the agent, including resources, nearby agents,
        and the agent's own state. The observation follows the configured format
        and dimensions for reinforcement learning.

        Parameters
        ----------
        agent_id : str
            The ID of the agent to generate an observation for.

        Returns
        -------
        np.ndarray
            The observation tensor for the agent with shape (channels, height, width).
            Returns zero tensor if agent is None or not alive.

        Notes
        -----
        TODO: #! Deprecate. The observation will come from the spatial index.

        The observation includes:
        - Resource distribution in the agent's field of view
        - Positions and health of nearby allies and enemies
        - Agent's own health and position
        - Empty layers for obstacles and terrain cost (future features)

        The observation is generated using the AgentObservation class and
        follows the perception system defined in the observation configuration.
        """
        agent = self._agent_objects.get(agent_id)
        if agent is None or not agent.alive:
            return np.zeros(self._observation_space.shape, dtype=self._observation_space.dtype)

        # Assume width and height are integers for grid
        height, width = int(self.height), int(self.width)

        # Get discretization method from config
        # Resolve discretization/interpolation from nested environment config when available
        if self.config and getattr(self.config, "environment", None) is not None:
            discretization_method = getattr(self.config.environment, "position_discretization_method", "floor")
            use_bilinear = getattr(self.config.environment, "use_bilinear_interpolation", True)
        else:
            discretization_method = (
                getattr(self.config, "position_discretization_method", "floor") if self.config else "floor"
            )
            use_bilinear = getattr(self.config, "use_bilinear_interpolation", True) if self.config else True

        # Agent position as (y, x) using configured discretization method
        grid_size = (width, height)
        ax, ay = discretize_position_continuous(agent.position, grid_size, discretization_method)

        # Ensure spatial index is up to date before observation generation
        self.spatial_index.update()

        # Build local resource layer directly (avoid full-world grids)
        R = self.observation_config.R
        S = 2 * R + 1
        resource_local = torch.zeros(
            (S, S),
            dtype=self.observation_config.torch_dtype,
            device=self.observation_config.device,
        )
        # Max amount resolution prefers nested resources config when available
        if self.max_resource is not None:
            max_amount = self.max_resource
        else:
            from farm.utils.config_utils import get_nested_then_flat

            max_amount = get_nested_then_flat(
                config=self.config,
                nested_parent_attr="resources",
                nested_attr_name="max_resource_amount",
                flat_attr_name="max_resource_amount",
                default_value=10,
                expected_types=(int, float),
            )

        # Query nearby resources covering the square local window, including corners.
        # If ResourceManager has a memmap grid, slice directly for the window; else use spatial queries
        nearby_resources = []
        used_memmap = False
        try:
            if (
                hasattr(self, "resource_manager")
                and getattr(self.resource_manager, "has_memmap", False)
                and self.resource_manager.has_memmap
            ):
                used_memmap = True
                # Compute world-space window bounds (y,x) centered at (ay, ax)
                y0 = ay - R
                y1 = ay + R + 1
                x0 = ax - R
                x1 = ax + R + 1
                window_np = self.resource_manager.get_resource_window(y0, y1, x0, x1, normalize=True)
                # Convert to torch tensor of correct dtype/device with minimal copies
                if (
                    self.observation_config.device == "cpu"
                    and self.observation_config.torch_dtype == torch.float32
                    and window_np.dtype == np.float32
                ):
                    resource_local = torch.from_numpy(window_np)
                else:
                    resource_local = torch.tensor(
                        window_np,
                        dtype=self.observation_config.torch_dtype,
                        device=self.observation_config.device,
                        copy=False,
                    )
            else:
                _tq0 = _time.perf_counter()
                nearby = self.spatial_index.get_nearby(
                    agent.position,
                    observation_resource_query_radius(R, use_bilinear),
                    ["resources"],
                )
                nearby_resources = nearby.get("resources", [])
                _tq1 = _time.perf_counter()
                self._perception_profile["spatial_query_time_s"] += max(0.0, _tq1 - _tq0)
        except AttributeError as e:
            logger.warning(
                "spatial_resource_init_issue",
                error_type=type(e).__name__,
                error_message=str(e),
            )
            nearby_resources = []
        except (ValueError, TypeError) as e:
            logger.warning(
                "invalid_observation_parameters",
                error_type=type(e).__name__,
                error_message=str(e),
            )
            nearby_resources = []
        except Exception as e:
            logger.error(
                "resource_layer_build_error",
                error_type=type(e).__name__,
                error_message=str(e),
                exc_info=True,
            )
            nearby_resources = []

        if not used_memmap and use_bilinear:
            _tb0 = _time.perf_counter()
            for res in nearby_resources:
                # Convert world to local continuous coords where (R, R) is agent center
                lx = float(res.position[0]) - (ax - R)
                ly = float(res.position[1]) - (ay - R)
                bilinear_distribute_value(
                    (lx, ly),
                    float(res.amount) / float(max_amount),
                    resource_local,
                    (S, S),
                    clamp=False,
                )
                # 4 target points per bilinear distribution
                self._perception_profile["bilinear_points"] += 4
            _tb1 = _time.perf_counter()
            self._perception_profile["bilinear_time_s"] += max(0.0, _tb1 - _tb0)
        elif not used_memmap:
            _tn0 = _time.perf_counter()
            for res in nearby_resources:
                rx, ry = discretize_position_continuous(res.position, (width, height), discretization_method)
                lx = rx - (ax - R)
                ly = ry - (ay - R)
                if 0 <= lx < S and 0 <= ly < S:
                    resource_local[int(ly), int(lx)] += float(res.amount) / float(max_amount)
                    self._perception_profile["nearest_points"] += 1
            _tn1 = _time.perf_counter()
            self._perception_profile["nearest_time_s"] += max(0.0, _tn1 - _tn0)

        # Source OBSTACLES, TERRAIN_COST, and VISIBILITY layers from the
        # environmental grid manager (memmap-backed when enabled). Each
        # ``get_window`` call returns a freshly-allocated, zero-padded array
        # so we can safely wrap it in a torch tensor without copying again.
        obstacles_local = self._make_environmental_layer_tensor("OBSTACLES", ay, ax, R)
        terrain_cost_local = self._make_environmental_layer_tensor(
            "TERRAIN_COST", ay, ax, R
        )

        world_layers = {
            "RESOURCES": resource_local,
            "OBSTACLES": obstacles_local,
            "TERRAIN_COST": terrain_cost_local,
        }

        # Get health from combat component to ensure proper capping
        combat_comp = agent.get_component("combat")
        current_health = combat_comp.health if combat_comp else 0.0
        starting_health = combat_comp.config.starting_health if combat_comp else 100.0
        self_hp01 = current_health / starting_health

        # Inject temporal channel data as dense world layers when the
        # shared temporal-grid manager exists. This is dramatically faster
        # than the legacy dense → sparse → dense round-trip via
        # ``_collect_temporal_events``: ``TransientEventHandler.process``
        # detects the world-layer key and copies the windowed crop
        # straight into the channel, while ``AgentObservation`` marks
        # those channels as world-driven so per-agent decay is skipped
        # (the world grid is already decayed at world level by
        # ``Environment.update``).
        if hasattr(self, "temporal_grids") and self.temporal_grids is not None:
            for channel_name in self.temporal_grids.channel_names():
                # Skip channels that have never received an event. The
                # observation tensor is already zero for these slots and
                # the per-agent decay path is a no-op for empty channels,
                # so we save both the window slice and the dense store.
                if not self.temporal_grids.has_any_data(channel_name):
                    continue
                world_layers[channel_name] = self._make_temporal_layer_tensor(
                    channel_name, ay, ax, R
                )

        obs = self.agent_observations[agent_id]
        world_sources = (self.observation_config, self.config, self)
        obs.perceive_world(
            world_layers=world_layers,
            agent_world_pos=(ay, ax),
            self_hp01=self_hp01,
            allies=None,  # Let observation system use spatial index for efficiency
            enemies=None,  # Let observation system use spatial index for efficiency
            goal_world_pos=resolve_goal_world_pos(*world_sources),
            landmarks_world=resolve_landmarks_world(*world_sources),
            replace_landmarks_world=True,
            recent_damage_world=None,
            ally_signals_world=None,
            trails_world_points=None,
            spatial_index=self.spatial_index,
            agent_object=agent,
            agent_orientation=getattr(agent, "orientation", 0.0),
            world_shape=(height, width),
        )

        tensor = obs.tensor().cpu().numpy()
        return tensor

    def _process_action(self, agent_id: str, action: Optional[int]) -> None:
        """Process an action for a specific agent.

        Executes the specified action for the given agent by calling the
        appropriate action function. Actions are dynamically remapped from
        the enabled action space to their corresponding ActionType values.

        Parameters
        ----------
        agent_id : str
            The ID of the agent performing the action.
        action : int
            The action index within the enabled action space (0 to len(enabled_actions)-1).
            Indices follow ``action_registry`` order, matching the live policy.

        Notes
        -----
        This method:
        - Validates that the agent exists and is alive
        - Dynamically remaps action indices to enabled ActionType values
        - Maps actions to their implementation functions
        - Executes the action with the agent as parameter
        - Logs warnings for invalid actions
        - Returns silently if agent is dead or doesn't exist

        Action implementations are imported from the farm.actions module and
        handle the specific logic for each action type including validation,
        effects, and side effects like resource transfer or combat.

        PettingZoo Compliance
        ---------------------
        Database logging of actions (when enabled) does not alter the AEC step
        semantics. Reward is calculated later in `step`, after action execution.
        """
        agent = self._agent_objects.get(agent_id)
        if agent is None or not agent.alive or action is None:
            return

        # Validate action is within enabled action space bounds
        if action < 0 or action >= len(self._enabled_action_types):
            logger.debug(
                "action_out_of_bounds",
                action=action,
                action_space_size=len(self._enabled_action_types),
            )
            return

        # Dynamically remap action index to corresponding ActionType
        action_type = self._enabled_action_types[action]

        # Get action name from dynamic mapping
        action_name = self._action_mapping.get(action_type)
        if action_name:
            action_obj = action_registry.get(action_name)
            if action_obj:
                # Capture resource level before action
                resources_before = agent.resource_level if agent else None

                # Execute the action. Mark the turn in flight so a death during
                # ``execute`` does not also write the unacted-death ``pass`` row.
                agent._action_in_flight = True
                try:
                    action_result = action_obj.execute(agent)
                finally:
                    agent._action_in_flight = False

                # Log the action to the database
                # Note: This is necessary because _process_action directly calls action_obj.execute()
                # which bypasses agent._execute_action() where logging would normally occur
                if (
                    self.db
                    and hasattr(self.db, "logger")
                    and self.db.logger
                    and action_result
                    and isinstance(action_result, dict)
                ):
                    try:
                        # Extract target_id from action result if available
                        action_target_id = None
                        if "details" in action_result:
                            details = action_result["details"]
                            if isinstance(details, dict):
                                # For gather actions, use resource_id as target_id
                                if action_name == "gather" and "resource_id" in details:
                                    action_target_id = details["resource_id"]
                                # For other actions, use target_id if available
                                elif "target_id" in details:
                                    action_target_id = details["target_id"]

                        # Log the agent action
                        self.db.logger.log_agent_action(
                            step_number=self.time,
                            agent_id=agent_id,
                            action_type=action_name,
                            action_target_id=action_target_id,
                            reward=None,  # Reward is not available at this point; it will be calculated elsewhere in the learning system. None indicates the value is not yet available.
                            details=action_result.get("details", {}),
                        )
                        agent.mark_action_logged(self.time)
                    except Exception as e:
                        # Log warning but don't crash on database logging failure
                        logger.warning(f"Failed to log agent action {action_name} for agent {agent_id}: {e}")
            else:
                logger.warning("action_not_found_in_action_registry", action_name=action_name)
        else:
            logger.debug(
                "Action %s (mapped to %s) not available in current simulation configuration",
                action,
                action_type,
            )

    def _get_agent_reward(self, agent_id: str, pre_action_state: Optional[Dict[str, Any]] = None) -> float:
        """
        Get reward from agent's reward system.

        Args:
            agent_id: ID of the agent to get reward for
            pre_action_state: Unused, kept for backward compatibility

        Returns:
            Calculated reward value from agent's reward component
        """
        agent = self._agent_objects.get(agent_id)
        if agent is None:
            return -10.0

        # Use agent's public reward API with safe attribute access
        return getattr(agent, "step_reward", 0.0)

    def _next_agent(self) -> None:
        """Select the next agent to act in the environment.

        Implements the Agent-Environment-Cycle (AEC) pattern by selecting the
        next agent in round-robin order. Skips agents that are terminated or
        truncated, ensuring only active agents are selected for actions.

        Notes
        -----
        This method:
        - Finds the current agent's position in the agent list
        - Cycles through agents in order starting from the next position
        - Skips agents marked as terminated or truncated
        - Sets agent_selection to None if no active agents remain
        - Detects when a complete cycle of all agents has occurred

        The round-robin scheduling ensures fair time allocation among all
        active agents. Dead or removed agents are automatically skipped.
        """
        if not self.agents:
            self.agent_selection = None
            return

        # Store previous agent for cycle detection
        previous_agent = self.agent_selection

        try:
            current_idx = self.agents.index(self.agent_selection)
        except ValueError:
            current_idx = -1

        for i in range(1, len(self.agents) + 1):
            next_idx = (current_idx + i) % len(self.agents)
            next_agent = self.agents[next_idx]
            if not (self.terminations.get(next_agent, False) or self.truncations.get(next_agent, False)):
                self.agent_selection = next_agent

                # Detect if we've completed a full cycle
                # This happens when we wrap around to the first agent
                if previous_agent is not None and next_idx < current_idx:
                    self._cycle_complete = True
                else:
                    self._cycle_complete = False

                return
        self.agent_selection = None

    def _update_agent_state(
        self,
        agent_id: str,
        agent: Optional[Any],
        observation: np.ndarray,
        reward: float,
        terminated: bool,
        truncated: bool,
    ) -> Tuple[np.ndarray, float, bool, bool]:
        """Update the agent's state in the PettingZoo environment.

        Handles updating all internal state dictionaries required for the AECEnv API,
        including observations, terminations, truncations, infos, and cumulative rewards.
        Also advances to the next agent in the cycle.

        Parameters
        ----------
        agent_id : str
            The ID of the agent to update
        agent : Optional[Any]
            The agent object (can be None for dead agents)
        observation : np.ndarray
            The observation for the current agent
        reward : float
            The reward received by the agent
        terminated : bool
            Whether the episode has terminated
        truncated : bool
            Whether the episode was truncated

        Returns
        -------
        Tuple[np.ndarray, float, bool, bool]
            Updated observation, reward, terminated, and truncated values

        PettingZoo Compliance
        ---------------------
        - `self.rewards[agent_id]` stores cumulative rewards as required by AECEnv.
        - `self._cumulative_rewards[agent_id]` is the internal running sum used
          to keep PettingZoo-compatible behavior across steps.
        """
        # Handle case where agent_id is None (no active agents)
        if agent_id is None:
            return observation, reward, terminated, truncated

        # Update internal PettingZoo state dictionaries (required for AECEnv API)
        self.observations[agent_id] = observation
        self.terminations[agent_id] = terminated
        self.truncations[agent_id] = truncated
        self.infos[agent_id] = {}

        # Handle cumulative rewards - PettingZoo expects cumulative rewards in rewards dict
        self._cumulative_rewards[agent_id] += reward
        # Update rewards dict with cumulative reward for PettingZoo compatibility
        self.rewards[agent_id] = self._cumulative_rewards[agent_id]

        # Advance to next agent in the cycle (required for AECEnv API)
        self._next_agent()

        return observation, reward, terminated, truncated

    def _reset_agent_perception_observation(self, agent: Any) -> None:
        """Clear an agent's live perception buffer, including ``KNOWN_EMPTY`` pose."""
        perception = agent.get_component("perception") if hasattr(agent, "get_component") else None
        reset_episode = (
            getattr(perception, "reset_episode_state", None) if perception is not None else None
        )
        if callable(reset_episode):
            reset_episode()
        else:
            agent_observation = (
                getattr(perception, "agent_observation", None) if perception is not None else None
            )
            reset_observation = getattr(agent_observation, "reset", None)
            if callable(reset_observation):
                reset_observation()
        invalidate_obs_cache = getattr(agent, "_invalidate_obs_cache", None)
        if callable(invalidate_obs_cache):
            invalidate_obs_cache()

    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        # TODO: Reduce code duplication.
        """Reset the environment to its initial state.

        Parameters
        ----------
        seed : int, optional
            Random seed to set for deterministic behavior. If None, uses existing seed.
        options : dict, optional
            Additional options for reset (currently unused).

        Returns
        -------
        tuple
            A 2-tuple containing:
            - observation (np.ndarray): The initial observation for the first agent
            - info (dict): Additional information about the reset

        Notes
        -----
        - Rebuilds PettingZoo bookkeeping dictionaries and sets `agent_selection`
          to the first alive agent ID (if any).
        - If `options['agents']` is provided, the current population is replaced
          with those agents prior to rebuilding the PettingZoo state.
        """
        if seed is not None:
            self.seed_value = seed
            random.seed(seed)
            np.random.seed(seed)
            try:
                torch.manual_seed(seed)
            except RuntimeError:
                pass

        self.time = 0
        # Reset metrics tracker
        self.metrics_tracker.reset()

        # Clear transient temporal-channel grids so a new episode starts
        # without stale damage/trail/signal residue from the previous one.
        # This also resets channel activity hints used to skip empty channels.
        if hasattr(self, "temporal_grids") and self.temporal_grids is not None:
            self.temporal_grids.clear_all()

        self.resources = []
        self.initialize_resources(self.resource_distribution)

        # Optionally replace agents if provided via options
        if options and isinstance(options, dict) and options.get("agents") is not None:
            # Clear existing agents and re-add provided ones
            self._agent_objects = {}
            self._alive_agents = set()
            self._live_genome_id_set.clear()
            self._live_genome_id_counts.clear()
            self.agents = []
            self.agent_observations = {}
            for agent in options.get("agents", []):
                self.add_agent(agent)
                # Reused agent objects keep their PerceptionComponent buffer.
                # add_agent only rebuilds the environment-level observation.
                self._reset_agent_perception_observation(agent)
        else:
            # Preserve existing agents and refresh observations
            self.agent_observations = {}
            for agent in self._agent_objects.values():
                self.agent_observations[agent.agent_id] = AgentObservation(
                    self.observation_config, self.channel_registry
                )
                self._reset_agent_perception_observation(agent)

        self.spatial_index.set_references(list(self._agent_objects.values()), self.resources)
        self.spatial_index.update()

        # Reset cycle tracking for proper timestep semantics
        self._agents_acted_this_cycle = 0
        self._cycle_complete = False
        self.end_agent_step()

        # Rebuild PettingZoo agent lists and alive-agents set from current alive agents
        self._alive_agents = {a.agent_id for a in self._agent_objects.values() if a.alive}
        self.agents = [a.agent_id for a in self._agent_objects.values() if a.agent_id in self._alive_agents]
        self.agent_selection = self.agents[0] if self.agents else None
        self.rewards = {a: 0 for a in self.agents}
        self._cumulative_rewards = {a: 0 for a in self.agents}
        self.terminations = {a: False for a in self.agents}
        self.truncations = {a: False for a in self.agents}
        self.infos = {a: {} for a in self.agents}
        self.observations = {a: self._get_observation(a) for a in self.agents}

        if self.agent_selection is None:
            dummy_obs = np.zeros(self._observation_space.shape, dtype=self._observation_space.dtype)
            return dummy_obs, {}

        return self.observations[self.agent_selection], self.infos[self.agent_selection]

    def step(self, action: Optional[int] = None) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one step in the environment for the currently selected agent.

        Parameters
        ----------
        action : int, optional
            The action to take. Must be one of the valid actions defined in Action enum.
            If None, no action is taken. #! Change to ActionIntent

        Returns
        -------
        tuple
            A 5-tuple containing:
            - observation (np.ndarray): The observation for the current agent
            - reward (float): The reward received by the agent
            - terminated (bool): Whether the episode has terminated
            - truncated (bool): Whether the episode was truncated (e.g., max steps reached)
            - info (dict): Additional information about the step

        AEC Semantics
        -------------
        - The environment's global update (regeneration, metrics, time advance) occurs
          once per full cycle, when `_cycle_complete` is detected.
        - `terminated` may be triggered when all agents are gone or resources reach zero
          (after a cycle completes); `truncated` is based on `max_steps`.
        """
        agent_id = self.agent_selection
        agent = self._agent_objects.get(agent_id)

        if not self._agent_step_open:
            self.begin_agent_step()

        # Process the action
        self._process_action(agent_id, action)

        # Initialize terminated to False (will be updated when cycle completes)
        terminated = False

        # Check for immediate termination conditions (no alive agents)
        if len(self.agents) == 0:
            terminated = True

        # Only update environment state when all agents have acted (cycle complete)
        # This ensures proper timestep semantics in AECEnv
        if self._cycle_complete and not terminated:
            self.update()

            # Check termination conditions only after all agents have acted
            # This prevents premature termination if resources hit zero mid-cycle
            terminated = terminated or self.cached_total_resources == 0

            self._cycle_complete = False  # Reset for next cycle
            self.end_agent_step()
        elif self._cycle_complete:
            self._cycle_complete = False
            self.end_agent_step()

        # Check truncation after potential environment update
        truncated = self.time >= self.max_steps

        # Calculate reward using agent's reward component if available, otherwise fallback
        reward = self._get_agent_reward(agent_id)

        # Get observation for current agent
        observation = (
            self._get_observation(agent_id)
            if agent
            else np.zeros(self._observation_space.shape, dtype=self._observation_space.dtype)
        )

        # Update agent state and advance to next agent
        observation, reward, terminated, truncated = self._update_agent_state(
            agent_id, agent, observation, reward, terminated, truncated
        )

        return observation, reward, terminated, truncated, {}

    def _get_agent_starting_health(self, agent: Any) -> float:
        """Get starting health from an AgentCore component-based agent.

        Args:
            agent: AgentCore instance to get starting health from

        Returns:
            Starting health value, or 100.0 as default
        """
        try:
            combat_component = agent.get_component("combat")
            if (
                combat_component
                and hasattr(combat_component, "config")
                and hasattr(combat_component.config, "starting_health")
            ):
                return combat_component.config.starting_health
            return 100.0
        except (AttributeError, TypeError, ValueError) as e:
            logger.debug(
                "failed_to_get_starting_health",
                agent_id=getattr(agent, "agent_id", "unknown"),
                error_type=type(e).__name__,
                error_message=str(e),
            )
            return 100.0

    def _get_agent_starvation_counter(self, agent: Any) -> int:
        """Get starvation counter from an AgentCore component-based agent.

        Args:
            agent: AgentCore instance to get starvation counter from

        Returns:
            Starvation counter value, or 0 as default
        """
        try:
            resource_component = agent.get_component("resource")
            if resource_component and hasattr(resource_component, "starvation_counter"):
                return resource_component.starvation_counter
            return 0
        except (AttributeError, TypeError, ValueError) as e:
            logger.debug(
                "failed_to_get_starvation_counter",
                agent_id=getattr(agent, "agent_id", "unknown"),
                error_type=type(e).__name__,
                error_message=str(e),
            )
            return 0

    def _get_agent_action_weights(self, agent: Any) -> Dict[str, Any]:
        """Get action weights from an AgentCore component-based agent.

        Args:
            agent: AgentCore instance to get action weights from

        Returns:
            Dict containing action weights, or empty dict if not available
        """
        try:
            if hasattr(agent, "get_action_weights") and callable(agent.get_action_weights):
                return agent.get_action_weights()
            else:
                return {}
        except (AttributeError, TypeError, ValueError) as e:
            logger.debug(
                "failed_to_get_action_weights",
                agent_id=getattr(agent, "agent_id", "unknown"),
                error_type=type(e).__name__,
                error_message=str(e),
            )
            return {}

    def _reset_perception_profile_step(self) -> None:
        """Reset step-level perception profiler accumulators to zero."""
        self._perception_profile = dict(self._perception_profile_zeros)

    def reset_perception_profile(self) -> None:
        """Reset step-level perception profiler accumulators to zero.

        This is a public convenience wrapper around the internal reset used by
        ``update()``. It is useful when callers (e.g. benchmarks) need to
        discard any profiling data that accumulated before their measurement
        window starts.
        """
        self._reset_perception_profile_step()

    def get_perception_profile(self, reset: bool = False) -> Dict[str, float]:
        """Return step-level perception profiling stats.

        These values represent activity that occurred in the **current step**
        only.  They are reset automatically at the end of every ``update()``
        call so that each step's numbers are independent.

        Args:
            reset: If True, reset the step-level accumulators after returning
                   the current values.  This is occasionally useful for
                   benchmarking within a single step.

        Returns:
            A copy of the step-level perception profile dict.
        """
        prof = dict(self._perception_profile)
        if reset:
            self._reset_perception_profile_step()
        return prof

    def get_cumulative_perception_profile(self) -> Dict[str, float]:
        """Return cumulative perception profiling stats for the full simulation.

        Unlike :meth:`get_perception_profile`, these values accumulate across
        **all** steps and are never automatically reset during normal operation.
        They are useful for long-horizon analysis such as computing average
        perception cost per step when divided by ``self.time``.

        Returns:
            A copy of the cumulative perception profile dict.
        """
        return dict(self._perception_profile_cumulative)

    def render(self, mode: str = "human") -> None:
        """Render the current state of the environment.

        Provides a simple text-based rendering of the current simulation state
        for monitoring and debugging purposes. Currently only supports human-
        readable console output with basic statistics.

        Parameters
        ----------
        mode : str, default="human"
            The rendering mode. Currently only supports "human" for console output.
            Future implementations may support graphical rendering modes.

        Notes
        -----
        Current implementation prints:
        - Current simulation time step
        - Number of active agents
        - Total cached resources in the environment

        TODO: Implement proper graphical visualization for better analysis
        and debugging capabilities.
        """
        if mode == "human":
            print(f"Time: {self.time}")
            print(f"Active agents: {len(self.agents)}")
            print(f"Total resources: {self.cached_total_resources}")
        # TODO: Implement proper visualization if needed
