"""
Perception component.

Handles agent perception, spatial awareness, and observation generation for decision-making.
Consolidates all perception logic from the environment into a single component.
"""

import math
import time as _time
from typing import Dict, List, Optional

import numpy as np
import torch

from farm.core.agent.config.component_configs import PerceptionConfig
from farm.core.agent.services import AgentServices
from farm.core.channels import ChannelRegistry, resolve_goal_world_pos, resolve_landmarks_world
from farm.core.environment_grids import EnvironmentalGridManager
from farm.core.geometry import discretize_position_continuous
from farm.core.observations import AgentObservation, ObservationConfig
from farm.core.perception import PerceptionData
from farm.core.temporal_grids import TemporalGridManager
from farm.utils.logging import get_logger

# Import bilinear_distribute_value from spatial utilities
from farm.utils.spatial import bilinear_distribute_value, observation_resource_query_radius

from .base import AgentComponent

logger = get_logger(__name__)


class PerceptionComponent(AgentComponent):
    """
    Manages agent perception and observation using the full multi-channel observation system.

    Responsibilities:
    - Query spatial service for nearby entities
    - Generate multi-channel observation tensors
    - Build world layers for observation system
    - Handle egocentric perception with agent orientation
    - Integrate with AgentObservation for full perception capabilities
    """

    def __init__(self, services: AgentServices, config: PerceptionConfig):
        """
        Initialize perception component.

        Args:
            services: Agent services
            config: Perception configuration
        """
        super().__init__(services, "PerceptionComponent")
        self.config = config
        self.last_perception = None
        self.agent_observation = None
        self._perception_profile = {
            "spatial_query_time_s": 0.0,
            "bilinear_time_s": 0.0,
            "nearest_time_s": 0.0,
            "bilinear_points": 0,
            "nearest_points": 0,
        }
        # Cache for spatial queries to avoid redundant calls
        self._spatial_cache = {
            "resources": None,
            "agents": None,
            "last_position": None,
            "last_radius": None,
        }
        # Reused local world-layer buffers. Handlers copy these planes into the
        # observation, so the same storage can be rewritten every tick.
        self._layer_buffer_key: Optional[tuple] = None
        self._resource_np: Optional[np.ndarray] = None
        self._resource_layer: Optional[torch.Tensor] = None
        self._obstacles_layer: Optional[torch.Tensor] = None
        self._terrain_layer: Optional[torch.Tensor] = None
        self._temporal_layers: Dict[str, torch.Tensor] = {}

    def attach(self, core) -> None:
        """Attach to core and initialize observation system."""
        super().attach(core)

        # Initialize AgentObservation using the environment's observation config
        if (
            hasattr(core, "environment")
            and core.environment
            and hasattr(core.environment, "observation_config")
            and core.environment.observation_config
        ):
            channel_registry = getattr(core.environment, "channel_registry", None)
            if not isinstance(channel_registry, ChannelRegistry):
                channel_registry = None
            self.agent_observation = AgentObservation(
                core.environment.observation_config,
                channel_registry,
            )
        else:
            logger.warning("Environment has no observation_config - observation system not initialized")
            self.agent_observation = None

    @property
    def observation_radius(self) -> int:
        """Radius of the egocentric window that world layers are built for.

        The attached observation system defines the window; ``perception_radius`` only
        applies when no observation system consumes the layers.
        """
        if self.agent_observation is not None:
            return self.agent_observation.config.R
        return self.config.perception_radius

    def reset_episode_state(self) -> None:
        """Clear spatial-query caches and the live observation buffer for a new episode."""
        self._spatial_cache = {
            "resources": None,
            "agents": None,
            "last_position": None,
            "last_radius": None,
        }
        self.last_perception = None
        if self.agent_observation is not None:
            self.agent_observation.reset()

    def on_step_start(self) -> None:
        """Called at start of step."""
        # Invalidate spatial cache at the start of each step to ensure fresh data
        self._spatial_cache = {
            "resources": None,
            "agents": None,
            "last_position": None,
            "last_radius": None,
        }

    def on_step_end(self) -> None:
        """Called at end of step."""
        pass

    def on_terminate(self) -> None:
        """Called when agent dies."""
        pass

    def _get_cached_spatial_query(self, radius: float, index_names: List[str]) -> Dict[str, List]:
        """
        Get spatial query results with caching to avoid redundant calls.

        Args:
            radius: Query radius
            index_names: List of index names to query

        Returns:
            Dictionary mapping index names to lists of entities
        """
        if not self.core or not self.spatial_service:
            return {name: [] for name in index_names}

        current_position = self.core.position
        current_radius = radius

        position_and_radius_match = (
            self._spatial_cache["last_position"] == current_position
            and self._spatial_cache["last_radius"] == current_radius
        )

        if position_and_radius_match:
            missing_names = [name for name in index_names if self._spatial_cache.get(name) is None]
            if not missing_names:
                return {name: self._spatial_cache[name] for name in index_names}
            query_names = missing_names
        else:
            query_names = index_names

        # Perform new spatial query
        try:
            nearby = self.spatial_service.get_nearby(current_position, current_radius, query_names)

            # Update cache; clear stale entries when position or radius changes
            if not position_and_radius_match:
                self._spatial_cache = {
                    "resources": None,
                    "agents": None,
                    "last_position": current_position,
                    "last_radius": current_radius,
                }
            for name in query_names:
                self._spatial_cache[name] = nearby.get(name) or []

            return {name: self._spatial_cache[name] for name in index_names}
        except Exception as e:
            logger.warning(f"Failed to query nearby entities: {e}")
            return {
                name: (
                    self._spatial_cache[name]
                    if position_and_radius_match and self._spatial_cache.get(name) is not None
                    else []
                )
                for name in index_names
            }

    def get_perception(self) -> PerceptionData:
        """
        Get agent's current perception of surrounding environment.

        Creates a grid representation of nearby entities:
        - 0: Empty space
        - 1: Resource
        - 2: Other agent
        - 3: Boundary/obstacle

        Returns:
            PerceptionData: Structured perception grid
        """
        if not self.core:
            return PerceptionData(
                np.zeros((2 * self.config.perception_radius + 1, 2 * self.config.perception_radius + 1), dtype=np.int8)
            )

        radius = self.config.perception_radius
        size = 2 * radius + 1
        perception = np.zeros((size, size), dtype=np.int8)

        # Get nearby entities using cached spatial query
        nearby = self._get_cached_spatial_query(radius, ["resources", "agents"])
        nearby_resources = nearby.get("resources", [])
        nearby_agents = nearby.get("agents", [])

        # Helper to convert world coords to grid
        def world_to_grid(wx: float, wy: float) -> tuple[int, int]:
            if self.config.position_discretization_method == "round":
                gx = int(round(wx - self.core.position[0] + radius))
                gy = int(round(wy - self.core.position[1] + radius))
            elif self.config.position_discretization_method == "ceil":
                gx = int(math.ceil(wx - self.core.position[0] + radius))
                gy = int(math.ceil(wy - self.core.position[1] + radius))
            else:  # "floor" (default)
                gx = int(math.floor(wx - self.core.position[0] + radius))
                gy = int(math.floor(wy - self.core.position[1] + radius))
            return gx, gy

        # Add resources
        for resource in nearby_resources:
            try:
                gx, gy = world_to_grid(resource.position[0], resource.position[1])
                if 0 <= gx < size and 0 <= gy < size:
                    perception[gy, gx] = 1
            except Exception as e:
                logger.warning(f"Failed to add resource to perception: {e}")

        # Add other agents
        for agent in nearby_agents:
            try:
                if agent.agent_id != self.core.agent_id:
                    gx, gy = world_to_grid(agent.position[0], agent.position[1])
                    if 0 <= gx < size and 0 <= gy < size:
                        perception[gy, gx] = 2
            except Exception as e:
                logger.warning(f"Failed to add agent to perception: {e}")

        # Mark boundaries
        x_min = self.core.position[0] - radius
        y_min = self.core.position[1] - radius

        for i in range(size):
            for j in range(size):
                world_x = x_min + j
                world_y = y_min + i
                try:
                    if self.validation_service and not self.validation_service.is_valid_position((world_x, world_y)):
                        perception[i, j] = 3
                except Exception:
                    perception[i, j] = 3

        self.last_perception = PerceptionData(perception)
        return self.last_perception

    def _ensure_world_layer_buffers(self, size: int, device: str) -> None:
        """Allocate or reuse the per-agent local layer buffers for ``size``."""
        key = (int(size), str(device))
        if self._layer_buffer_key == key and self._resource_layer is not None:
            return
        self._layer_buffer_key = key
        self._resource_np = np.zeros((size, size), dtype=np.float32)
        self._resource_layer = torch.zeros((size, size), dtype=torch.float32, device=device)
        self._obstacles_layer = torch.zeros((size, size), dtype=torch.float32, device=device)
        self._terrain_layer = torch.zeros((size, size), dtype=torch.float32, device=device)
        self._temporal_layers = {
            "DAMAGE_HEAT": torch.zeros((size, size), dtype=torch.float32, device=device),
            "TRAILS": torch.zeros((size, size), dtype=torch.float32, device=device),
            "ALLY_SIGNAL": torch.zeros((size, size), dtype=torch.float32, device=device),
        }

    def _observation_channel_enabled(self, env, name: str) -> bool:
        """Return True when ``name`` is in this run's resolved observation channel set."""
        enabled = getattr(env, "resolved_observation_channels", None)
        if isinstance(enabled, (list, tuple)) and enabled:
            return name in enabled
        observation = self.agent_observation
        registry = getattr(observation, "registry", None) if observation is not None else None
        if registry is None:
            return True
        try:
            registry.get_index(name)
        except KeyError:
            return False
        return True

    @staticmethod
    def _copy_window_into(dest: torch.Tensor, src: torch.Tensor) -> None:
        """Copy a local window into a reusable per-agent buffer without mutating ``src``."""
        if src.device != dest.device or src.dtype != dest.dtype:
            src = src.to(device=dest.device, dtype=dest.dtype)
        dest.copy_(src)

    def _fill_environmental_layer(
        self,
        env,
        layer_name: str,
        dest: torch.Tensor,
        ay: int,
        ax: int,
        radius: int,
    ) -> torch.Tensor:
        """Fill ``dest`` from ``env.environmental_grids``, matching ``Environment._get_observation()``.

        Untouched RAM layers reuse the environment's cached zero window. Touched
        windows are copied into ``dest`` so the shared cache is never mutated.
        """
        dest.zero_()
        grids = getattr(env, "environmental_grids", None)
        if not isinstance(grids, EnvironmentalGridManager) or layer_name not in grids:
            return dest

        maker = getattr(env, "_make_environmental_layer_tensor", None)
        if callable(maker):
            self._copy_window_into(dest, maker(layer_name, ay, ax, radius))
            return dest

        is_untouched = getattr(grids, "is_untouched", None)
        if callable(is_untouched) and is_untouched(layer_name):
            return dest
        window_np = grids.get_window(
            layer_name, ay - radius, ay + radius + 1, ax - radius, ax + radius + 1
        )
        self._copy_window_into(
            dest,
            torch.as_tensor(np.asarray(window_np), dtype=dest.dtype, device=dest.device),
        )
        return dest

    def _fill_temporal_layer(
        self,
        env,
        channel_name: str,
        dest: torch.Tensor,
        ay: int,
        ax: int,
        radius: int,
    ) -> torch.Tensor:
        """Fill ``dest`` from ``env.temporal_grids`` for a channel that already has data."""
        dest.zero_()
        grids = getattr(env, "temporal_grids", None)
        if not isinstance(grids, TemporalGridManager) or channel_name not in grids:
            return dest

        maker = getattr(env, "_make_temporal_layer_tensor", None)
        if callable(maker):
            self._copy_window_into(dest, maker(channel_name, ay, ax, radius))
            return dest

        window_np = grids.get_window(
            channel_name, ay - radius, ay + radius + 1, ax - radius, ax + radius + 1
        )
        self._copy_window_into(
            dest,
            torch.as_tensor(np.asarray(window_np), dtype=dest.dtype, device=dest.device),
        )
        return dest

    def _create_world_layers(self, device: str = "cpu") -> Dict[str, torch.Tensor]:
        """
        Create world layers for the observation system.

        This method consolidates the resource layer creation logic from the environment
        and creates the world layers needed for AgentObservation.perceive_world().

        Args:
            device: Device to create tensors on

        Returns:
            Dictionary mapping layer names to tensors
        """
        # The layers must match the observation window exactly: the channel handlers
        # treat any other shape as a full world grid and crop it at world coordinates.
        R = self.observation_radius
        S = 2 * R + 1
        self._ensure_world_layer_buffers(S, device)

        if not self.core or not hasattr(self.core, "environment") or not self.core.environment:
            # Return empty layers if no environment
            self._resource_layer.zero_()
            self._obstacles_layer.zero_()
            self._terrain_layer.zero_()
            return {
                "RESOURCES": self._resource_layer,
                "OBSTACLES": self._obstacles_layer,
                "TERRAIN_COST": self._terrain_layer,
            }

        env = self.core.environment

        # Get discretization method from config
        if env.config and getattr(env.config, "environment", None) is not None:
            discretization_method = getattr(env.config.environment, "position_discretization_method", "floor")
            use_bilinear = getattr(env.config.environment, "use_bilinear_interpolation", True)
        else:
            discretization_method = (
                getattr(env.config, "position_discretization_method", "floor") if env.config else "floor"
            )
            use_bilinear = getattr(env.config, "use_bilinear_interpolation", True) if env.config else True

        # Agent position as (y, x) using configured discretization method
        height, width = int(env.height), int(env.width)
        grid_size = (width, height)
        ax, ay = discretize_position_continuous(self.core.position, grid_size, discretization_method)

        # NOTE: We intentionally do not force ``env.spatial_index.update()`` here.
        # Every spatial query performed during this observation already forces an
        # update internally (``get_nearby`` calls ``update()``), and the memmap
        # resource path does not touch the spatial index at all. The explicit call
        # was therefore redundant and added a fast-path ``update()`` invocation to
        # every per-agent observation.

        # The local resource layer is accumulated below. For the memmap path it
        # is produced directly as a torch tensor; for the spatial-query paths it
        # is accumulated in a NumPy float32 buffer (much faster scalar indexing
        # than per-element torch writes) and converted to a torch tensor once.
        resource_local: Optional[torch.Tensor] = None

        # Get max resource amount
        if hasattr(env, "max_resource") and env.max_resource is not None:
            max_amount = env.max_resource
        else:
            from farm.utils.config_utils import get_nested_then_flat

            max_amount = get_nested_then_flat(
                config=env.config,
                nested_parent_attr="resources",
                nested_attr_name="max_resource_amount",
                flat_attr_name="max_resource_amount",
                default_value=10,
                expected_types=(int, float),
            )

        # Query nearby resources using cached spatial query
        nearby_resources = []
        used_memmap = False

        try:
            if (
                hasattr(env, "resource_manager")
                and getattr(env.resource_manager, "has_memmap", False)
                and env.resource_manager.has_memmap
            ):
                used_memmap = True
                # Compute world-space window bounds (y,x) centered at (ay, ax)
                y0 = ay - R
                y1 = ay + R + 1
                x0 = ax - R
                x1 = ax + R + 1
                window_np = env.resource_manager.get_resource_window(y0, y1, x0, x1, normalize=True)
                # Convert to torch tensor of correct dtype/device with minimal copies
                if window_np.dtype == np.float32:
                    window_tensor = torch.from_numpy(window_np).to(device=device)
                else:
                    window_tensor = torch.tensor(
                        window_np,
                        dtype=torch.float32,
                        device=device,
                        copy=False,
                    )
                self._resource_layer.copy_(window_tensor)
                resource_local = self._resource_layer
            else:
                # Cover the square Chebyshev window from the continuous agent
                # pose, including resources inside corner cells. Bilinear
                # deposits also need a halo past the window edge.
                query_radius = observation_resource_query_radius(R, use_bilinear)
                nearby = self._get_cached_spatial_query(query_radius, ["resources"])
                nearby_resources = nearby.get("resources", [])
        except Exception as e:
            logger.warning(f"Failed to query nearby resources: {e}")
            nearby_resources = []

        # Distribute resources to local grid. Accumulation happens in a NumPy
        # float32 buffer using the exact same arithmetic (and the same
        # ``bilinear_distribute_value`` helper, which duck-types over NumPy
        # arrays) so results are bit-identical to the previous torch-backed
        # accumulation, while avoiding slow per-element torch index writes.
        if not used_memmap and use_bilinear:
            resource_np = self._resource_np
            resource_np.fill(0.0)
            _tb0 = _time.perf_counter()
            for res in nearby_resources:
                # Convert world to local continuous coords where (R, R) is agent center
                lx = float(res.position[0]) - (ax - R)
                ly = float(res.position[1]) - (ay - R)
                bilinear_distribute_value(
                    (lx, ly),
                    float(res.amount) / float(max_amount),
                    resource_np,
                    (S, S),
                    clamp=False,
                )
                # 4 target points per bilinear distribution
                self._perception_profile["bilinear_points"] += 4
            _tb1 = _time.perf_counter()
            self._perception_profile["bilinear_time_s"] += max(0.0, _tb1 - _tb0)
            self._resource_layer.copy_(torch.from_numpy(resource_np).to(device=device))
            resource_local = self._resource_layer
        elif not used_memmap:
            resource_np = self._resource_np
            resource_np.fill(0.0)
            _tn0 = _time.perf_counter()
            for res in nearby_resources:
                rx, ry = discretize_position_continuous(res.position, (width, height), discretization_method)
                lx = rx - (ax - R)
                ly = ry - (ay - R)
                if 0 <= lx < S and 0 <= ly < S:
                    resource_np[int(ly), int(lx)] += float(res.amount) / float(max_amount)
                    self._perception_profile["nearest_points"] += 1
            _tn1 = _time.perf_counter()
            self._perception_profile["nearest_time_s"] += max(0.0, _tn1 - _tn0)
            self._resource_layer.copy_(torch.from_numpy(resource_np).to(device=device))
            resource_local = self._resource_layer

        # Guaranteed fallback: the memmap branch can raise (leaving
        # ``used_memmap`` set but ``resource_local`` unassigned), in which case
        # an all-zero resource layer matches the previous behavior.
        if resource_local is None:
            self._resource_layer.zero_()
            resource_local = self._resource_layer

        world_layers: Dict[str, torch.Tensor] = {"RESOURCES": resource_local}

        # Mirror Environment._get_observation(): read enabled environmental
        # layers through the environment helpers so untouched RAM grids reuse
        # the cached zero window and never allocate a per-step crop.
        if self._observation_channel_enabled(env, "OBSTACLES"):
            world_layers["OBSTACLES"] = self._fill_environmental_layer(
                env, "OBSTACLES", self._obstacles_layer, ay, ax, R
            )
        if self._observation_channel_enabled(env, "TERRAIN_COST"):
            world_layers["TERRAIN_COST"] = self._fill_environmental_layer(
                env, "TERRAIN_COST", self._terrain_layer, ay, ax, R
            )

        # Temporal channels are world-driven only after the first deposit,
        # matching Environment._get_observation() so default empty runs keep
        # the per-agent decay path and skip window allocation.
        temporal_grids = getattr(env, "temporal_grids", None)
        if isinstance(temporal_grids, TemporalGridManager):
            for channel_name in temporal_grids.channel_names():
                if not self._observation_channel_enabled(env, channel_name):
                    continue
                if not temporal_grids.has_any_data(channel_name):
                    continue
                dest = self._temporal_layers.get(channel_name)
                if dest is None:
                    dest = torch.zeros((S, S), dtype=torch.float32, device=device)
                    self._temporal_layers[channel_name] = dest
                world_layers[channel_name] = self._fill_temporal_layer(
                    env, channel_name, dest, ay, ax, R
                )

        return world_layers

    def get_observation_tensor(self, device: torch.device = None) -> torch.Tensor:
        """
        Get full multi-channel observation tensor for decision-making.

        This method uses the complete AgentObservation system to generate
        a multi-channel observation tensor with all available perception data.

        Args:
            device: Torch device to place tensor on

        Returns:
            Multi-channel observation tensor
        """
        if not self.core:
            return torch.zeros((1, 11, 11), dtype=torch.float32)

        # Determine target device early to ensure consistency throughout the pipeline
        if device is None:
            device = getattr(self.core, "device", torch.device("cpu"))

        # Convert device to string for consistency with ObservationConfig
        # Use device.type for consistent format ('cuda' or 'cpu')
        device_str = device.type if hasattr(device, 'type') else str(device)

        # Use the full observation system if available
        if self.agent_observation and hasattr(self.core, "environment") and self.core.environment:
            try:
                # Create world layers with correct device
                world_layers = self._create_world_layers(device_str)

                # Get agent health
                self_hp01 = self.core.current_health / self.core.starting_health

                # Get agent position in world coordinates
                env = self.core.environment
                height, width = int(env.height), int(env.width)
                grid_size = (width, height)

                # Get discretization method from PerceptionConfig
                discretization_method = self.config.position_discretization_method

                ax, ay = discretize_position_continuous(self.core.position, grid_size, discretization_method)

                # Update observation with full perception data
                world_sources = (
                    getattr(env, "observation_config", None),
                    getattr(env, "config", None),
                    env,
                )
                self.agent_observation.perceive_world(
                    world_layers=world_layers,
                    agent_world_pos=(ay, ax),
                    self_hp01=self_hp01,
                    allies=None,  # Let observation system use spatial index for efficiency
                    enemies=None,  # Let observation system use spatial index for efficiency
                    goal_world_pos=resolve_goal_world_pos(*world_sources),
                    landmarks_world=resolve_landmarks_world(*world_sources),
                    replace_landmarks_world=True,
                    recent_damage_world=[],  # TODO: Implement if needed
                    ally_signals_world=[],  # TODO: Implement if needed
                    trails_world_points=[],  # TODO: Implement if needed
                    spatial_index=env.spatial_index if hasattr(env, "spatial_index") else None,
                    agent_object=self.core,
                    agent_orientation=getattr(self.core, "orientation", 0.0),
                    world_shape=(height, width),
                )

                # Get the observation tensor - it should already be on the correct device
                tensor = self.agent_observation.tensor()
                return tensor.to(device=device)

            except Exception as e:
                logger.warning(f"Failed to generate full observation: {e}")
                # Fall back to simple perception grid
                pass

        # Fallback to simple perception grid
        perception = self.get_perception()
        grid = perception.grid.astype(np.float32)
        tensor = torch.from_numpy(grid).unsqueeze(0).to(device=device)
        return tensor
