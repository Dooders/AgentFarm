"""Engine-level regression tests for movement, perception, and remaining review findings.

The passing tests cover findings that are already fixed on ``dev``: movement,
the RESOURCES channel, square observation windows, KNOWN_EMPTY persistence,
terminal transitions, YAML action parameters
(#1058), one ``agent_actions`` row per agent-step (#1060), and recorded
``total_reward`` matching the training reward (#1062).
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable

import pytest
import torch
from sqlalchemy import func, select

from farm.config import SimulationConfig
from farm.config.config import MemmapConfig
from farm.core.action import action_registry, move_action, registry_action_index
from farm.core.agent import AgentComponentConfig, AgentFactory, AgentServices
from farm.core.channels import Channel
from farm.core.environment import Environment
from farm.core.hyperparameter_chromosome import default_reward_weights
from farm.core.observations import AgentObservation, ObservationConfig, StorageMode
from farm.core.resources import Resource
from farm.core.services.implementations import EnvironmentTimeService, EnvironmentValidationService
from farm.core.simulation import run_simulation
from farm.database.models import ActionModel, AgentStateModel


@pytest.fixture
def moving_environment():
    config = SimulationConfig()
    config.agent_behavior.max_movement = 3
    environment = Environment(
        width=30,
        height=30,
        resource_distribution={"amount": 0},
        config=config,
        db_path=None,
    )
    services = AgentServices(spatial_service=environment.spatial_service)
    agent = AgentFactory(services).create_default_agent(
        "moving",
        (10.0, 10.0),
        config=AgentComponentConfig.from_simulation_config(config),
        environment=environment,
    )
    environment.add_agent(agent)
    try:
        yield environment, agent
    finally:
        environment.cleanup()


def test_agents_move(moving_environment, monkeypatch):
    environment, agent = moving_environment
    monkeypatch.setattr("farm.core.action.random.choice", lambda _: (1, 0))
    old_position = agent.position
    assert agent.config.movement.max_movement == 3
    assert isinstance(agent.services.validation_service, EnvironmentValidationService)
    assert agent.get_component("movement").validation_service is agent.validation_service

    environment.reset()
    environment.step(registry_action_index("move"))

    assert agent.position == (old_position[0] + agent.config.movement.max_movement, old_position[1])
    assert agent.get_component("movement").position == agent.position
    assert agent in environment.get_nearby_agents(agent.position, 0.1)
    assert agent not in environment.get_nearby_agents(old_position, 0.1)


def test_move_rejects_out_of_bounds_target(moving_environment, monkeypatch):
    _, agent = moving_environment
    agent.position = (0.0, 0.0)
    monkeypatch.setattr("farm.core.action.random.choice", lambda _: (-1, 0))

    result = move_action(agent)

    assert not result["success"]
    assert result["details"]["validation_service_available"]
    assert agent.position == agent.get_component("movement").position == (0.0, 0.0)


def test_add_agent_preserves_explicit_validation(moving_environment):
    environment, _ = moving_environment
    validation = EnvironmentValidationService(environment)
    services = AgentServices(
        spatial_service=environment.spatial_service,
        validation_service=validation,
    )
    agent = AgentFactory(services).create_default_agent("explicit", (5.0, 5.0), environment=environment)

    environment.add_agent(agent)

    assert agent.validation_service is validation
    assert agent.get_component("movement").validation_service is validation


@pytest.mark.parametrize("agent_position", [(8.0, 9.0), (25.0, 20.0)])
@pytest.mark.parametrize("observation_radius", [6, 4])
@pytest.mark.parametrize("use_simulation_config", [True, False])
def test_resources_channel_sees_nearby_resources(agent_position, observation_radius, use_simulation_config):
    """Every resource in range shows up at its own cell of the RESOURCES channel.

    Covers agents built from the simulation config and agents built with the default
    component config, whose ``perception_radius`` differs from the observation window.
    """
    config = SimulationConfig()
    config.observation = ObservationConfig(R=observation_radius)
    # (dx, dy) from the agent, including the outermost row and column of the window
    offsets = [
        (2, 0),
        (0, -2),
        (-2, 2),
        (-observation_radius, 0),
        (0, observation_radius),
        (observation_radius, observation_radius),
        (-observation_radius, -observation_radius),
    ]
    environment = Environment(
        width=40,
        height=40,
        resource_distribution={"amount": 0},
        config=config,
        db_path=None,
        max_resource=10.0,
    )
    try:
        environment.resources = [
            Resource(
                resource_id=index,
                position=(agent_position[0] + dx, agent_position[1] + dy),
                amount=5.0,
                regeneration_rate=0.0,
            )
            for index, (dx, dy) in enumerate(offsets)
        ]
        services = AgentServices(spatial_service=environment.spatial_service)
        agent = AgentFactory(services).create_default_agent(
            "probe",
            agent_position,
            config=AgentComponentConfig.from_simulation_config(config) if use_simulation_config else None,
            environment=environment,
        )
        environment.add_agent(agent)
        environment.spatial_index.set_references(list(environment._agent_objects.values()), environment.resources)
        environment.spatial_index.update()

        resources_layer = agent._create_observation()[Channel.RESOURCES]

        size = 2 * observation_radius + 1
        expected = torch.zeros((size, size))
        for dx, dy in offsets:
            expected[observation_radius + dy, observation_radius + dx] = 0.5
        assert resources_layer.shape == (size, size)
        assert torch.allclose(resources_layer, expected)

        env_obs = environment.observe("probe")
        env_resources = torch.as_tensor(env_obs[Channel.RESOURCES])
        assert torch.allclose(env_resources, expected)
    finally:
        environment.cleanup()


@pytest.mark.parametrize("observation_radius", [6, 4])
@pytest.mark.parametrize("use_bilinear", [True, False])
def test_resource_just_outside_square_window_does_not_fill_the_edge(observation_radius, use_bilinear):
    """A resource at Chebyshev R+1 must not leak onto the observation edge."""
    config = SimulationConfig()
    config.observation = ObservationConfig(R=observation_radius)
    config.environment.use_bilinear_interpolation = use_bilinear
    agent_position = (20.0, 20.0)
    environment = Environment(
        width=40,
        height=40,
        resource_distribution={"amount": 0},
        config=config,
        db_path=None,
        max_resource=10.0,
    )
    try:
        environment.resources = [
            Resource(
                resource_id=0,
                position=(agent_position[0] + observation_radius + 1, agent_position[1]),
                amount=5.0,
                regeneration_rate=0.0,
            )
        ]
        services = AgentServices(spatial_service=environment.spatial_service)
        agent = AgentFactory(services).create_default_agent(
            "probe",
            agent_position,
            config=AgentComponentConfig.from_simulation_config(config),
            environment=environment,
        )
        environment.add_agent(agent)
        environment.spatial_index.set_references(list(environment._agent_objects.values()), environment.resources)
        environment.spatial_index.update()

        resources_layer = agent._create_observation()[Channel.RESOURCES]
        assert torch.count_nonzero(resources_layer) == 0
        env_resources = torch.as_tensor(environment.observe("probe")[Channel.RESOURCES])
        assert torch.count_nonzero(env_resources) == 0
    finally:
        environment.cleanup()


def test_default_and_memmap_resources_windows_match_on_square_corners():
    """Non-memmap RESOURCES now fills the same square corners as the memmap crop."""
    observation_radius = 6
    agent_position = (20.0, 20.0)
    offsets = [
        (observation_radius, observation_radius),
        (-observation_radius, observation_radius),
        (observation_radius, -observation_radius),
        (-observation_radius, -observation_radius),
        (observation_radius, 0),
    ]

    def resources_layer(use_memmap: bool) -> torch.Tensor:
        config = SimulationConfig()
        config.observation = ObservationConfig(R=observation_radius)
        config.resources.max_resource_amount = 10
        if use_memmap:
            config.memmap = MemmapConfig(use_for_resources=True)
        environment = Environment(
            width=40,
            height=40,
            resource_distribution={"amount": 0},
            config=config,
            db_path=None,
            max_resource=10.0,
        )
        try:
            environment.resources = [
                Resource(
                    resource_id=index,
                    position=(agent_position[0] + dx, agent_position[1] + dy),
                    amount=5.0,
                    regeneration_rate=0.0,
                )
                for index, (dx, dy) in enumerate(offsets)
            ]
            environment.resource_manager.resources = environment.resources
            if use_memmap:
                environment.resource_manager._rebuild_memmap_from_resources()
            services = AgentServices(spatial_service=environment.spatial_service)
            agent = AgentFactory(services).create_default_agent(
                "probe",
                agent_position,
                config=AgentComponentConfig.from_simulation_config(config),
                environment=environment,
            )
            environment.add_agent(agent)
            environment.spatial_index.set_references(
                list(environment._agent_objects.values()), environment.resources
            )
            environment.spatial_index.update()
            return agent._create_observation()[Channel.RESOURCES].clone()
        finally:
            environment.cleanup()

    default_layer = resources_layer(False)
    memmap_layer = resources_layer(True)
    size = 2 * observation_radius + 1
    expected = torch.zeros((size, size))
    for dx, dy in offsets:
        expected[observation_radius + dy, observation_radius + dx] = 0.5
    assert torch.allclose(default_layer, expected)
    assert torch.allclose(memmap_layer, expected)


@pytest.mark.parametrize("use_bilinear", [True, False])
def test_continuous_resource_inside_corner_cell_reaches_resources(use_bilinear):
    """A resource inside a square-window corner cell is visible from a continuous pose."""
    observation_radius = 6
    agent_position = (20.0, 20.0)
    resource_position = (20.0 + observation_radius + 0.5, 20.0 + observation_radius + 0.5)
    config = SimulationConfig()
    config.observation = ObservationConfig(R=observation_radius)
    config.environment.use_bilinear_interpolation = use_bilinear
    environment = Environment(
        width=40,
        height=40,
        resource_distribution={"amount": 0},
        config=config,
        db_path=None,
        max_resource=10.0,
    )
    try:
        environment.resources = [
            Resource(
                resource_id=0,
                position=resource_position,
                amount=5.0,
                regeneration_rate=0.0,
            )
        ]
        services = AgentServices(spatial_service=environment.spatial_service)
        agent = AgentFactory(services).create_default_agent(
            "probe",
            agent_position,
            config=AgentComponentConfig.from_simulation_config(config),
            environment=environment,
        )
        environment.add_agent(agent)
        environment.spatial_index.set_references(list(environment._agent_objects.values()), environment.resources)
        environment.spatial_index.update()

        resources_layer = agent._create_observation()[Channel.RESOURCES]
        size = 2 * observation_radius + 1
        if use_bilinear:
            # Half-cell offset splits mass; the out-of-window share is dropped.
            assert resources_layer[size - 1, size - 1] == pytest.approx(0.125)
        else:
            assert resources_layer[size - 1, size - 1] == pytest.approx(0.5)
        env_resources = torch.as_tensor(environment.observe("probe")[Channel.RESOURCES])
        assert torch.allclose(env_resources, resources_layer)
    finally:
        environment.cleanup()


def test_bilinear_halo_reaches_corner_when_agent_is_offset_in_its_cell():
    """A sample just outside the opposite corner still contributes after an in-cell offset."""
    observation_radius = 6
    agent_position = (20.9, 20.9)
    # Window origin is (14, 14). Local (-0.1, -0.1) still deposits onto cell (0, 0).
    resource_position = (13.9, 13.9)
    config = SimulationConfig()
    config.observation = ObservationConfig(R=observation_radius)
    config.environment.use_bilinear_interpolation = True
    environment = Environment(
        width=40,
        height=40,
        resource_distribution={"amount": 0},
        config=config,
        db_path=None,
        max_resource=10.0,
    )
    try:
        environment.resources = [
            Resource(
                resource_id=0,
                position=resource_position,
                amount=5.0,
                regeneration_rate=0.0,
            )
        ]
        services = AgentServices(spatial_service=environment.spatial_service)
        agent = AgentFactory(services).create_default_agent(
            "probe",
            agent_position,
            config=AgentComponentConfig.from_simulation_config(config),
            environment=environment,
        )
        environment.add_agent(agent)
        environment.spatial_index.set_references(list(environment._agent_objects.values()), environment.resources)
        environment.spatial_index.update()

        resources_layer = agent._create_observation()[Channel.RESOURCES]
        assert resources_layer[0, 0] == pytest.approx(0.405)
        env_resources = torch.as_tensor(environment.observe("probe")[Channel.RESOURCES])
        assert torch.allclose(env_resources, resources_layer)
    finally:
        environment.cleanup()


def test_nearest_corner_cell_reaches_resources_when_agent_is_offset_in_its_cell():
    """Nearest deposits keep a corner-cell resource even when the agent is offset."""
    observation_radius = 6
    agent_position = (20.9, 20.9)
    resource_position = (14.0, 14.0)
    config = SimulationConfig()
    config.observation = ObservationConfig(R=observation_radius)
    config.environment.use_bilinear_interpolation = False
    environment = Environment(
        width=40,
        height=40,
        resource_distribution={"amount": 0},
        config=config,
        db_path=None,
        max_resource=10.0,
    )
    try:
        environment.resources = [
            Resource(
                resource_id=0,
                position=resource_position,
                amount=5.0,
                regeneration_rate=0.0,
            )
        ]
        services = AgentServices(spatial_service=environment.spatial_service)
        agent = AgentFactory(services).create_default_agent(
            "probe",
            agent_position,
            config=AgentComponentConfig.from_simulation_config(config),
            environment=environment,
        )
        environment.add_agent(agent)
        environment.spatial_index.set_references(list(environment._agent_objects.values()), environment.resources)
        environment.spatial_index.update()

        resources_layer = agent._create_observation()[Channel.RESOURCES]
        assert resources_layer[0, 0] == pytest.approx(0.5)
        env_resources = torch.as_tensor(environment.observe("probe")[Channel.RESOURCES])
        assert torch.allclose(env_resources, resources_layer)
    finally:
        environment.cleanup()


@pytest.mark.parametrize("storage_mode_name", ["hybrid", "dense"])
def test_known_empty_survives_default_hybrid_rebuild(storage_mode_name):
    """KNOWN_EMPTY written on one perceive_world tick is still present after the next rebuild."""
    storage_mode = StorageMode.HYBRID if storage_mode_name == "hybrid" else StorageMode.DENSE
    config = ObservationConfig(R=4, storage_mode=storage_mode)
    observation = AgentObservation(config)
    empty_world = {
        "RESOURCES": torch.zeros(20, 20),
        "OBSTACLES": torch.zeros(20, 20),
    }
    observation.perceive_world(
        world_layers=empty_world,
        agent_world_pos=(10, 10),
        self_hp01=1.0,
        allies=[],
        enemies=[],
    )
    assert observation.tensor()[Channel.KNOWN_EMPTY, 4, 4] == pytest.approx(1.0)

    occupied_world = {
        "RESOURCES": torch.zeros(20, 20),
        "OBSTACLES": torch.zeros(20, 20),
    }
    occupied_world["RESOURCES"][10, 10] = 1.0
    observation.perceive_world(
        world_layers=occupied_world,
        agent_world_pos=(10, 10),
        self_hp01=1.0,
        allies=[],
        enemies=[],
    )
    assert observation.tensor()[Channel.KNOWN_EMPTY, 4, 4] == pytest.approx(config.gamma_known)


def _agent_transitions(agent) -> list[dict]:
    algorithm = getattr(getattr(agent.behavior, "decision_module", None), "algorithm", None)
    if algorithm is None:
        return []
    buffer = getattr(algorithm, "replay_buffer", None)
    if buffer is not None and hasattr(buffer, "buffer"):
        return list(buffer.buffer)
    memory = getattr(algorithm, "memory", None)
    if memory is None:
        return []
    return [
        {"reward": item[2], "done": item[4]}
        for item in memory
    ]


def test_every_death_stores_a_terminal_transition():
    """Every death stores exactly one ``done=True`` transition with the death penalty."""
    config = SimulationConfig.from_centralized_config(environment="development")
    config.database.use_in_memory_db = True
    config.database.persist_db_on_completion = False
    config.resources.initial_resources = 0
    known = {}

    def remember(environment):
        for agent in environment._agent_objects.values():
            known[agent.agent_id] = agent

    environment = run_simulation(
        num_steps=45,
        config=config,
        path=None,
        save_config=False,
        seed=22,
        disable_console_logging=True,
        on_environment_ready=remember,
        on_step_end=lambda env, _step: remember(env),
    )
    try:
        dead = [agent for agent in known.values() if not agent.alive]
        assert dead, "expected starvation deaths in a zero-resource run"
        death_penalty = default_reward_weights()["reward_death_penalty"]
        terminal_count = 0
        for agent in known.values():
            terminals = [transition for transition in _agent_transitions(agent) if transition["done"]]
            if agent.alive:
                assert terminals == []
            else:
                assert len(terminals) == 1
                assert terminals[0]["reward"] <= -death_penalty
                terminal_count += 1
        assert terminal_count == len(dead)
    finally:
        environment.cleanup()


def _small_config(seed: int = 11, agents_per_type: int = 4, max_population: int = 12) -> SimulationConfig:
    cfg = SimulationConfig.from_centralized_config(environment="development")
    cfg.seed = seed
    cfg.population.system_agents = agents_per_type
    cfg.population.independent_agents = agents_per_type
    cfg.population.control_agents = agents_per_type
    cfg.population.max_population = max_population
    cfg.database.use_in_memory_db = True
    cfg.database.persist_db_on_completion = False
    cfg.database.enable_validation = False
    # Keep the learning stack (transitions are still stored) but skip gradient updates so the
    # tests measure engine semantics, not DQN training time.
    cfg.performance.max_learning_updates_per_step = -1
    return cfg


def _run(cfg: SimulationConfig, steps: int, **hooks: Callable) -> Environment:
    return run_simulation(
        num_steps=steps,
        config=cfg,
        path=None,
        save_config=False,
        seed=cfg.seed,
        disable_console_logging=True,
        **hooks,
    )


def _single_agent_env(
    cfg: SimulationConfig, position: tuple[int, int], resources: list[Resource]
) -> tuple[Environment, object]:
    env = Environment(
        width=50,
        height=50,
        resource_distribution={"amount": 0},
        config=cfg,
        db_path=":memory:",
    )
    env.resources = resources
    services = AgentServices(
        spatial_service=env.spatial_service,
        time_service=getattr(env, "time_service", None),
        metrics_service=getattr(env, "metrics_service", None),
        logging_service=getattr(env, "logging_service", None),
        validation_service=getattr(env, "validation_service", None),
        lifecycle_service=getattr(env, "lifecycle_service", None),
    )
    agent = AgentFactory(services).create_learning_agent(
        agent_id="probe",
        position=position,
        initial_resources=0.0,
        config=AgentComponentConfig.from_simulation_config(cfg),
        environment=env,
    )
    env.add_agent(agent)
    env.spatial_index.set_references(list(env._agent_objects.values()), env.resources)
    env.spatial_index.update()
    return env, agent


def _force_action(agent, name: str) -> None:
    """Make the agent's decision module always pick ``name`` from the enabled action list."""
    full_idx = next(i for i, a in enumerate(agent.actions) if a.name == name)

    def decide(state, enabled_actions=None, action_weights=None):
        if enabled_actions:
            for rel, idx in enumerate(enabled_actions):
                if idx == full_idx:
                    return rel
            return 0
        return full_idx

    agent.behavior.decision_module.decide_action = decide


def test_gathering_range_from_config_is_respected():
    cfg = _small_config()
    cfg.agent_behavior.gathering_range = 1
    far_resource = Resource(resource_id=1, position=(35, 25), amount=10.0, max_amount=10.0, regeneration_rate=0.0)
    _env, agent = _single_agent_env(cfg, (25, 25), [far_resource])
    _force_action(agent, "gather")

    before = far_resource.amount
    agent.act()

    assert far_resource.amount == before, (
        f"agent 10 cells away gathered {before - far_resource.amount} with gathering_range=1"
    )


def _wrap_training_rewards(agent, sums: dict[str, float]) -> None:
    """Accumulate every reward passed to ``behavior.update`` for ``agent``."""
    behavior = agent.behavior
    if getattr(behavior, "_reward_wrapped", False):
        return
    original = behavior.update

    def update(*args, **kwargs):
        reward = kwargs.get("reward", args[2] if len(args) > 2 else 0.0)
        sums[agent.agent_id] = sums.get(agent.agent_id, 0.0) + float(reward)
        return original(*args, **kwargs)

    behavior.update = update
    behavior._reward_wrapped = True


def _assert_recorded_reward_matches_training(agent, training_sum: float) -> None:
    reward_comp = agent.get_component("reward")
    assert agent.total_reward == pytest.approx(training_sum)
    assert agent.state.total_reward == pytest.approx(training_sum)
    if reward_comp is not None:
        assert reward_comp.cumulative_reward == pytest.approx(training_sum)


def test_recorded_total_reward_matches_training_reward():
    """Every agent's recorded total equals the sum of rewards passed to ``behavior.update``."""
    cfg = _small_config()
    steps = 20
    sums: dict[str, float] = {}
    persisted: dict[str, float] = {}

    def wrap_agents(env: Environment) -> None:
        for agent in env._agent_objects.values():
            _wrap_training_rewards(agent, sums)

    def check_last_step(env: Environment, step: int) -> None:
        wrap_agents(env)
        if step != steps - 1:
            return
        env.db.logger.flush_all_buffers()
        session = env.db.Session()
        try:
            rows = (
                session.query(AgentStateModel)
                .filter(AgentStateModel.step_number == env.time)
                .all()
            )
            # Metrics persist the state after the step; ``env.time`` is the completed step.
            if not rows:
                latest = session.query(AgentStateModel.step_number).order_by(AgentStateModel.step_number.desc()).first()
                if latest is not None:
                    rows = session.query(AgentStateModel).filter(AgentStateModel.step_number == latest[0]).all()
            for row in rows:
                persisted[row.agent_id] = float(row.total_reward)
        finally:
            session.close()

        agents = list(env._agent_objects.values())
        assert agents, "no agents remained to compare"
        for agent in agents:
            training_sum = sums.get(agent.agent_id, 0.0)
            _assert_recorded_reward_matches_training(agent, training_sum)
            if agent.agent_id in persisted:
                assert persisted[agent.agent_id] == pytest.approx(training_sum)

        assert persisted, "no agent_states rows were persisted"
        compared = [agent_id for agent_id in persisted if agent_id in sums or agent_id in env._agent_objects]
        assert compared, "persisted totals did not overlap live agents"

    _run(cfg, steps=steps, on_environment_ready=wrap_agents, on_step_end=check_last_step)


def test_gather_probe_unifies_reward_stores():
    """One gather step records the same training reward on every store."""
    cfg = _small_config()
    resource = Resource(resource_id=1, position=(10, 10), amount=10.0, max_amount=10.0, regeneration_rate=0.0)
    env, agent = _single_agent_env(cfg, (10, 10), [resource])
    agent.resource_level = 5.0
    env.max_resource = 10.0
    _force_action(agent, "gather")
    captured: list[float] = []
    original = agent.behavior.update

    def update(*args, **kwargs):
        captured.append(float(kwargs.get("reward", args[2] if len(args) > 2 else 0.0)))
        return original(*args, **kwargs)

    agent.behavior.update = update
    try:
        agent.act()
        assert captured, "gather step did not pass a training reward"
        training_sum = sum(captured)
        _assert_recorded_reward_matches_training(agent, training_sum)
        assert training_sum != 0.0
    finally:
        env.cleanup()


def test_one_action_row_per_agent_step():
    cfg = _small_config()
    steps = 40
    counts: dict[str, int] = {}
    population = {"alive": 0}

    def remember_population(env: Environment) -> None:
        population["alive"] = len(env.alive_agent_objects)

    def count_rows_on_last_step(env: Environment, step: int) -> None:
        # Count the agents that were alive at the start of the step: those are the
        # agent-steps that should each have written one action row. Agents that die
        # during the step still acted.
        counts["agent_steps"] = counts.get("agent_steps", 0) + population["alive"]
        population["alive"] = len(env.alive_agent_objects)
        # run_simulation closes the in-memory DB on exit, so the rows must be counted in-run.
        if step != steps - 1:
            return
        env.db.logger.flush_all_buffers()
        session = env.db.Session()
        try:
            counts["total"] = session.execute(select(func.count()).select_from(ActionModel)).scalar_one()
            counts["distinct"] = session.execute(
                select(func.count()).select_from(
                    select(ActionModel.step_number, ActionModel.agent_id).distinct().subquery()
                )
            ).scalar_one()
        finally:
            session.close()

    _run(cfg, steps=steps, on_environment_ready=remember_population, on_step_end=count_rows_on_last_step)

    assert counts.get("total", 0) > 0, "no actions were logged"
    assert counts["distinct"] == counts["agent_steps"], (
        f"{counts['distinct']} distinct (step, agent) pairs for {counts['agent_steps']} agent-steps"
    )
    assert counts["total"] == counts["distinct"], (
        f"{counts['total']} agent_actions rows for {counts['distinct']} distinct (step, agent) pairs"
    )


def _action_rows(env: Environment, agent_id: str):
    env.db.logger.flush_all_buffers()
    session = env.db.Session()
    try:
        return session.execute(
            select(ActionModel.step_number, ActionModel.action_type).where(ActionModel.agent_id == agent_id)
        ).all()
    finally:
        session.close()


def test_starvation_death_writes_one_action_row():
    """A starvation death still counts as an agent-step and writes one row."""
    cfg = _small_config()
    env, agent = _single_agent_env(cfg, (10, 10), [])
    try:
        agent.services.time_service = EnvironmentTimeService(env)
        resource = agent.get_component("resource")
        resource.level = 0.0
        agent.state.update_resource_level(0.0)
        death_step = None
        acted_steps = []
        for _ in range(resource.config.starvation_threshold + 2):
            if not agent.alive:
                break
            step = env.time
            agent.step()
            if not agent.alive:
                death_step = step
                break
            acted_steps.append(step)
            env.update()
        assert death_step is not None, "agent did not starve"
        rows = _action_rows(env, agent.agent_id)
        death_rows = [row for row in rows if row.step_number == death_step]
        assert len(death_rows) == 1, f"expected one death-step row, got {death_rows}"
        assert death_rows[0].action_type == "pass"
        logged_steps = [row.step_number for row in rows]
        assert logged_steps == acted_steps + [death_step]
        assert len(logged_steps) == len(set(logged_steps))
    finally:
        env.cleanup()


def test_off_turn_death_writes_one_action_row():
    """A death before the agent's turn still writes one row for that step."""
    cfg = _small_config()
    env, agent = _single_agent_env(cfg, (10, 10), [])
    try:
        agent.resource_level = 5.0
        agent.get_component("resource").level = 5.0
        death_step = env.time
        agent.take_damage(1000.0)
        assert not agent.alive
        agent.step()
        rows = _action_rows(env, agent.agent_id)
        death_rows = [row for row in rows if row.step_number == death_step]
        assert len(death_rows) == 1, f"expected one off-turn death row, got {death_rows}"
        assert death_rows[0].action_type == "pass"
    finally:
        env.cleanup()


def test_death_after_action_keeps_the_executed_action_row():
    """A death after the agent already acted must not add a second row."""
    cfg = _small_config()
    env, agent = _single_agent_env(cfg, (10, 10), [])
    try:
        agent.resource_level = 5.0
        agent.get_component("resource").level = 5.0
        _force_action(agent, "move")
        step = env.time
        agent.step()
        assert agent.alive
        agent.take_damage(1000.0)
        assert not agent.alive
        rows = _action_rows(env, agent.agent_id)
        step_rows = [row for row in rows if row.step_number == step]
        assert len(step_rows) == 1, f"expected one row after a post-action death, got {step_rows}"
        assert step_rows[0].action_type == "move"
    finally:
        env.cleanup()


def test_aec_death_after_action_keeps_one_row():
    """``Environment.step`` logs the action, so a later death must not add ``pass``."""
    cfg = _small_config()
    env, agent = _single_agent_env(cfg, (10, 10), [])
    try:
        agent.services.time_service = EnvironmentTimeService(env)
        agent.resource_level = 5.0
        agent.get_component("resource").level = 5.0
        env.reset()
        step = env.time
        env.step(registry_action_index("pass"))
        assert agent.alive
        agent.take_damage(1000.0)
        rows = _action_rows(env, agent.agent_id)
        step_rows = [row for row in rows if row.step_number == step]
        assert len(step_rows) == 1, f"expected one AEC action row, got {rows}"
        assert step_rows[0].action_type == "pass"
        assert len(rows) == 1, f"expected no extra death row after the AEC cycle, got {rows}"
    finally:
        env.cleanup()


def test_aec_death_during_action_keeps_one_row():
    """A death while ``Environment.step`` is executing still logs only that action."""
    cfg = _small_config()
    env, agent = _single_agent_env(cfg, (10, 10), [])
    pass_action = action_registry.get("pass")
    assert pass_action is not None
    original_execute = pass_action.execute

    def execute_and_die(acting_agent, *args, **kwargs):
        acting_agent.take_damage(1000.0)
        return original_execute(acting_agent, *args, **kwargs)

    try:
        agent.services.time_service = EnvironmentTimeService(env)
        agent.resource_level = 5.0
        agent.get_component("resource").level = 5.0
        env.reset()
        step = env.time
        pass_action.execute = execute_and_die
        env.step(registry_action_index("pass"))
        assert not agent.alive
        rows = _action_rows(env, agent.agent_id)
        step_rows = [row for row in rows if row.step_number == step]
        assert len(step_rows) == 1, f"expected one AEC action row after a death during execute, got {rows}"
        assert step_rows[0].action_type == "pass"
    finally:
        pass_action.execute = original_execute
        env.cleanup()


def test_newborn_death_before_first_turn_writes_no_action_row():
    """A child born during the step is not an agent-step for that step."""
    cfg = _small_config()
    env, parent = _single_agent_env(cfg, (10, 10), [])
    try:
        parent.services.time_service = EnvironmentTimeService(env)
        env.time = 4
        env.begin_agent_step()
        child = AgentFactory(parent.services).create_learning_agent(
            agent_id="child",
            position=(11, 10),
            initial_resources=5.0,
            config=AgentComponentConfig.from_simulation_config(cfg),
            environment=env,
        )
        env.add_agent(child)
        child.take_damage(1000.0)
        assert not child.alive
        assert _action_rows(env, child.agent_id) == []
    finally:
        env.cleanup()


def _state_digest(env: Environment) -> str:
    digest = hashlib.sha256()
    for agent in env.alive_agent_objects:
        digest.update(
            f"{agent.agent_id}|{agent.position}|{agent.resource_level:.6f}|{agent.current_health:.6f}".encode()
        )
    for resource in env.resources:
        digest.update(f"{resource.position}|{resource.amount:.6f}".encode())
    return digest.hexdigest()[:16]


def _digests_for(seed: int, steps: int) -> list[str]:
    cfg = _small_config(seed=seed)
    digests: list[str] = []
    _run(cfg, steps=steps, on_step_end=lambda env, step: digests.append(_state_digest(env)))
    return digests


@pytest.mark.determinism
def test_same_seed_is_deterministic():
    first = _digests_for(seed=123, steps=40)
    second = _digests_for(seed=123, steps=40)
    other = _digests_for(seed=124, steps=40)

    assert len(first) == 40
    assert first == second, "identical seeds diverged: first differing step " + str(
        next(i for i, (a, b) in enumerate(zip(first, second)) if a != b)
    )
    assert first != other, "different seeds produced identical trajectories"
