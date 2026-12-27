"""PettingZoo AEC adapter around :class:`~farm.core.environment.Environment`.

``Environment`` implements a Gymnasium-style ``step`` that returns a 5-tuple and
removes dead agents immediately. PettingZoo's AEC contract requires ``step`` and
``reset`` to return ``None``, keeps terminated agents in ``agents`` until their
final ``step(None)``, and reports rewards accumulated since each agent last
acted. This adapter presents that contract without changing ``Environment``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Optional

import numpy as np
from gymnasium import spaces
from pettingzoo import AECEnv

from farm.config import SimulationConfig
from farm.core.agent import AgentComponentConfig, AgentFactory, AgentServices
from farm.core.environment import Environment
from farm.core.services.implementations import (
    EnvironmentAgentLifecycleService,
    EnvironmentLoggingService,
    EnvironmentMetricsService,
    EnvironmentTimeService,
    EnvironmentValidationService,
)

AgentBuilder = Callable[[Environment], None]
EnvFactory = Callable[[Optional[int]], Environment]


def services_from_environment(environment: Environment) -> AgentServices:
    """Build agent services bound to ``environment``."""
    return AgentServices(
        spatial_service=environment.spatial_service,
        time_service=EnvironmentTimeService(environment),
        metrics_service=EnvironmentMetricsService(environment),
        logging_service=EnvironmentLoggingService(environment),
        validation_service=EnvironmentValidationService(environment),
        lifecycle_service=EnvironmentAgentLifecycleService(environment),
    )


def add_default_agents(
    environment: Environment,
    count: int,
    *,
    initial_resources: float = 10.0,
    positions: Optional[list[tuple[float, float]]] = None,
) -> None:
    """Add ``count`` default agents with stable ``agent_<n>`` IDs if missing."""
    factory = AgentFactory(services_from_environment(environment))
    agent_config = None
    if environment.config is not None:
        agent_config = AgentComponentConfig.from_simulation_config(environment.config)

    default_positions = positions or [
        (5.0, 5.0),
        (8.0, 8.0),
        (12.0, 6.0),
        (4.0, 10.0),
        (10.0, 4.0),
        (15.0, 15.0),
    ]
    for index in range(count):
        agent_id = f"agent_{index}"
        if agent_id in environment._agent_objects:
            continue
        position = default_positions[index % len(default_positions)]
        agent = factory.create_default_agent(
            agent_id=agent_id,
            position=position,
            initial_resources=initial_resources,
            config=agent_config,
            environment=environment,
        )
        environment.add_agent(agent)


def make_small_simulation_config(
    *,
    seed: int = 42,
    max_steps: int = 50,
    width: int = 20,
    height: int = 20,
    environment_name: str = "development",
) -> SimulationConfig:
    """Return a small, fast config suitable for API tests."""
    config = SimulationConfig.from_centralized_config(environment=environment_name)
    config.environment.width = width
    config.environment.height = height
    config.population.system_agents = 0
    config.population.independent_agents = 0
    config.population.control_agents = 0
    config.max_steps = max_steps
    config.seed = seed
    if getattr(config, "database", None) is not None:
        config.database.use_in_memory_db = True
    return config


def create_environment_from_config(
    config: SimulationConfig,
    *,
    seed: Optional[int] = None,
    resource_amount: int = 10,
) -> Environment:
    """Construct an in-memory ``Environment`` from a simulation config."""
    resolved_seed = seed if seed is not None else getattr(config, "seed", None)
    return Environment(
        width=int(config.environment.width),
        height=int(config.environment.height),
        resource_distribution={"amount": resource_amount},
        config=config,
        db_path=":memory:",
        seed=resolved_seed,
    )


class PettingZooAECAdapter(AECEnv):
    """AEC-compliant wrapper around a live :class:`Environment` instance.

    The wrapped environment continues to own simulation state. This adapter
    owns PettingZoo bookkeeping: remapped agent IDs, per-agent done flags,
    reward accumulation, and dead-agent retirement via ``_was_dead_step``.
    """

    metadata = {
        "name": "agentfarm_aec_v0",
        "render_modes": ["human"],
        "is_parallelizable": False,
    }

    def __init__(
        self,
        env: Optional[Environment] = None,
        config: Optional[SimulationConfig] = None,
        *,
        seed: Optional[int] = None,
        num_agents: int = 3,
        agent_builder: Optional[AgentBuilder] = None,
        env_factory: Optional[EnvFactory] = None,
        owns_env: bool = False,
    ) -> None:
        super().__init__()
        if env is None and config is None and env_factory is None:
            raise ValueError("PettingZooAECAdapter requires an Environment, config, or env_factory")

        self._seed = seed
        self._num_agents = num_agents
        self._owns_env = owns_env or env is None
        self._agent_builder = agent_builder
        self._env_factory = env_factory
        self._config = config

        if env_factory is not None:
            self.env = env_factory(seed)
        elif env is not None:
            self.env = env
        else:
            assert config is not None
            self.env = create_environment_from_config(config, seed=seed)
            if self._agent_builder is None:
                self._agent_builder = lambda environment: add_default_agents(environment, num_agents)

        self.possible_agents: list[str] = []
        self.agents: list[str] = []
        self.agent_selection: Optional[str] = None
        self.rewards = {}
        self._cumulative_rewards = {}
        self.terminations = {}
        self.truncations = {}
        self.infos = {}
        self.observation_spaces: dict[str, spaces.Space] = {}
        self.action_spaces: dict[str, spaces.Space] = {}
        self._observation_space: Optional[spaces.Space] = None
        self._action_space: Optional[spaces.Space] = None
        self._aec_to_env: dict[str, str] = {}
        self._env_to_aec: dict[str, str] = {}
        self._known_agent_objects: dict[str, Any] = {}
        self._credited_terminal_rewards: set[str] = set()
        self._next_agent_index = 0
        self._skip_agent_selection: Optional[str] = None
        self._refresh_spaces()

    @classmethod
    def from_config(
        cls,
        config: Optional[SimulationConfig] = None,
        *,
        seed: int = 42,
        num_agents: int = 3,
        max_steps: int = 50,
    ) -> "PettingZooAECAdapter":
        """Build an adapter that recreates a small populated environment on reset."""
        resolved = config or make_small_simulation_config(seed=seed, max_steps=max_steps)

        def env_factory(factory_seed: Optional[int]) -> Environment:
            environment = create_environment_from_config(resolved, seed=factory_seed if factory_seed is not None else seed)
            add_default_agents(environment, num_agents)
            return environment

        adapter = cls(
            config=resolved,
            seed=seed,
            num_agents=num_agents,
            env_factory=env_factory,
            owns_env=True,
        )
        return adapter

    def _refresh_spaces(self) -> None:
        self._observation_space = self.env.observation_space()
        self._action_space = self.env.action_space()

    def _cached_observation_space(self) -> spaces.Space:
        current = self.env.observation_space()
        if self._observation_space is not current:
            self._observation_space = current
            self.observation_spaces = {agent: current for agent in self.possible_agents}
        assert self._observation_space is not None
        return self._observation_space

    def _cached_action_space(self) -> spaces.Space:
        current = self.env.action_space()
        if self._action_space is not current:
            self._action_space = current
            self.action_spaces = {agent: current for agent in self.possible_agents}
        assert self._action_space is not None
        return self._action_space

    def observation_space(self, agent: str) -> spaces.Space:
        space = self._cached_observation_space()
        self.observation_spaces[agent] = space
        return space

    def action_space(self, agent: str) -> spaces.Space:
        space = self._cached_action_space()
        self.action_spaces[agent] = space
        return space

    def _register_agent(self, env_agent_id: str) -> str:
        existing = self._env_to_aec.get(env_agent_id)
        if existing is not None:
            return existing
        aec_id = f"agent_{self._next_agent_index}"
        self._next_agent_index += 1
        self._env_to_aec[env_agent_id] = aec_id
        self._aec_to_env[aec_id] = env_agent_id
        if aec_id not in self.possible_agents:
            self.possible_agents.append(aec_id)
        if aec_id not in self.agents:
            self.agents.append(aec_id)
        self.rewards[aec_id] = 0.0
        self._cumulative_rewards[aec_id] = 0.0
        self.terminations[aec_id] = False
        self.truncations[aec_id] = False
        self.infos[aec_id] = {}
        space_obs = self._cached_observation_space()
        space_act = self._cached_action_space()
        self.observation_spaces[aec_id] = space_obs
        self.action_spaces[aec_id] = space_act
        agent_obj = self.env._agent_objects.get(env_agent_id)
        if agent_obj is not None:
            self._known_agent_objects[env_agent_id] = agent_obj
        return aec_id

    def _remember_live_agents(self) -> None:
        self._known_agent_objects.update(self.env._agent_objects)

    def _credit_terminal_rewards(self, *, accumulate: bool) -> None:
        """Credit death rewards for agents that died since they last acted.

        ``Environment.step`` returns only the acting agent's reward and removes
        dead agents immediately. Off-turn deaths still record a terminal
        ``step_reward`` on the agent object, which this adapter must surface
        through ``rewards`` / ``last()``.
        """
        for env_id, agent_obj in self._known_agent_objects.items():
            if getattr(agent_obj, "alive", True):
                continue
            aec_id = self._env_to_aec.get(env_id)
            if aec_id is None or aec_id not in self.rewards:
                continue
            if aec_id in self._credited_terminal_rewards:
                continue
            terminal_reward = float(getattr(agent_obj, "step_reward", 0.0))
            self.rewards[aec_id] = terminal_reward
            if accumulate:
                self._cumulative_rewards[aec_id] = (
                    float(self._cumulative_rewards.get(aec_id, 0.0)) + terminal_reward
                )
            self._credited_terminal_rewards.add(aec_id)

    def _live_env_ids(self) -> list[str]:
        live = []
        for env_id, agent in self.env._agent_objects.items():
            if env_id in self.env._alive_agents and getattr(agent, "alive", True):
                live.append(env_id)
        return live

    def _sync_population(self) -> None:
        live_ids = set(self._live_env_ids())
        for env_id in list(self.env._agent_objects.keys()):
            if env_id not in self._env_to_aec:
                self._register_agent(env_id)

        for aec_id in list(self.agents):
            env_id = self._aec_to_env[aec_id]
            if env_id not in live_ids and not (self.terminations[aec_id] or self.truncations[aec_id]):
                self.terminations[aec_id] = True

    def _mark_episode_done(self, *, terminated: bool, truncated: bool) -> None:
        if not terminated and not truncated:
            return
        for aec_id in self.agents:
            if self.terminations[aec_id] or self.truncations[aec_id]:
                continue
            if truncated:
                self.truncations[aec_id] = True
            else:
                self.terminations[aec_id] = True

    def _agent_is_done(self, agent: str) -> bool:
        return bool(self.terminations.get(agent, False) or self.truncations.get(agent, False))

    def _next_live_agent_after(self, current: Optional[str]) -> Optional[str]:
        """Return the next live agent in round-robin order after ``current``."""
        if not self.agents:
            return None
        if current in self.agents:
            index = self.agents.index(current)
            ordered = self.agents[index + 1 :] + self.agents[:index]
        else:
            ordered = list(self.agents)
        for candidate in ordered:
            if not self._agent_is_done(candidate):
                return candidate
        return None

    def _advance_agent_selection(self, current: Optional[str]) -> None:
        if not self.agents:
            self.agent_selection = None
            return
        if current in self.agents:
            index = self.agents.index(current)
            self.agent_selection = self.agents[(index + 1) % len(self.agents)]
            return
        self.agent_selection = self.agents[0]

    def _resume_after_dead_step(self, removed_index: int) -> None:
        """Keep ``agent_selection`` on a remaining agent after a dead ``step(None)``.

        PettingZoo's ``_was_dead_step`` restores ``_skip_agent_selection`` only
        when that field was set. If it was left unset, or saved as the agent
        being removed, selection can still name a retired ID. Fall back to the
        next remaining agent in round-robin order from the removed index.
        """
        if not self.agents:
            self.agent_selection = None
            self._skip_agent_selection = None
            return
        if self.agent_selection in self.agents:
            return
        start = removed_index % len(self.agents)
        for offset in range(len(self.agents)):
            candidate = self.agents[(start + offset) % len(self.agents)]
            if not self._agent_is_done(candidate):
                self.agent_selection = candidate
                self._skip_agent_selection = None
                return
        self.agent_selection = self.agents[start]
        self._skip_agent_selection = None

    def _rebuild_from_environment(self) -> None:
        self.possible_agents = []
        self.agents = []
        self.rewards = {}
        self._cumulative_rewards = {}
        self.terminations = {}
        self.truncations = {}
        self.infos = {}
        self.observation_spaces = {}
        self.action_spaces = {}
        self._aec_to_env = {}
        self._env_to_aec = {}
        self._known_agent_objects = {}
        self._credited_terminal_rewards = set()
        self._next_agent_index = 0
        self._refresh_spaces()

        ordered_ids = [agent_id for agent_id in self.env.agents if agent_id in self.env._agent_objects]
        if not ordered_ids:
            ordered_ids = self._live_env_ids()
        for env_id in ordered_ids:
            self._register_agent(env_id)
        self._remember_live_agents()
        self.agent_selection = self.agents[0] if self.agents else None
        self._skip_agent_selection = None

    def _restore_population(self, seed: Optional[int], options: Optional[dict[str, Any]]) -> None:
        if self._env_factory is not None:
            if self.env is not None:
                self.env.close()
            self.env = self._env_factory(seed if seed is not None else self._seed)
            self.env.reset(seed=seed, options=options)
            return

        self.env.reset(seed=seed, options=options)
        if self._agent_builder is not None:
            self._agent_builder(self.env)
            self.env.reset(seed=seed, options=options)

    def reset(self, seed: Optional[int] = None, options: Optional[dict[str, Any]] = None) -> None:
        if seed is not None:
            self._seed = seed
        self._restore_population(seed, options)
        self._rebuild_from_environment()

    def observe(self, agent: str) -> np.ndarray:
        self._sync_population()
        env_id = self._aec_to_env.get(agent)
        if env_id is None:
            space = self._cached_observation_space()
            return np.zeros(space.shape, dtype=space.dtype)
        observation = self.env.observe(env_id)
        return np.asarray(observation)

    def last(self, observe: bool = True) -> tuple[Optional[np.ndarray], float, bool, bool, dict[str, Any]]:
        self._remember_live_agents()
        self._credit_terminal_rewards(accumulate=True)
        self._sync_population()
        return super().last(observe=observe)

    def step(self, action: Any) -> None:
        if self.agent_selection is None:
            return

        self._sync_population()
        agent = self.agent_selection
        if agent not in self.agents:
            self._advance_agent_selection(agent)
            return
        if self._agent_is_done(agent):
            # _was_dead_step only resumes a live agent through _skip_agent_selection.
            # Seed that field with the next live agent so a single death, or a drain
            # of several simultaneous deaths, cannot leave selection on a removed ID.
            if self._skip_agent_selection is None:
                self._skip_agent_selection = self._next_live_agent_after(agent)
            removed_index = self.agents.index(agent)
            self._was_dead_step(action)
            self._resume_after_dead_step(removed_index)
            return

        env_id = self._aec_to_env.get(agent)
        if env_id is None:
            self._advance_agent_selection(agent)
            return
        self.env.agent_selection = env_id
        env_action = None if action is None else int(action)

        self._cumulative_rewards[agent] = 0.0
        self._clear_rewards()
        self._remember_live_agents()

        _observation, reward, terminated, truncated, info = self.env.step(env_action)
        self.rewards[agent] = float(reward)
        if isinstance(info, dict):
            self.infos[agent] = info
        else:
            self.infos[agent] = {}

        self._remember_live_agents()
        self._credit_terminal_rewards(accumulate=False)
        self._sync_population()
        episode_truncated = bool(truncated) or self.env.time >= self.env.max_steps
        episode_terminated = bool(terminated) and not episode_truncated
        if not self._live_env_ids():
            episode_terminated = True
        self._mark_episode_done(terminated=episode_terminated, truncated=episode_truncated)
        self._accumulate_rewards()
        self._advance_agent_selection(agent)

    def render(self, mode: str = "human") -> None:
        return self.env.render(mode=mode)

    def close(self) -> None:
        if self.env is not None:
            self.env.close()

    def state(self) -> Any:
        return self.env.state()


def make_pettingzoo_environment(
    config: Optional[SimulationConfig] = None,
    *,
    seed: int = 42,
    num_agents: int = 3,
    max_steps: int = 50,
) -> PettingZooAECAdapter:
    """Create a reset-stable AEC adapter for tests and external RL callers."""
    return PettingZooAECAdapter.from_config(
        config,
        seed=seed,
        num_agents=num_agents,
        max_steps=max_steps,
    )
