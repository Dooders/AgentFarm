"""Replay and learning logs store the live policy's registry action index."""

from __future__ import annotations

import numpy as np
from sqlalchemy import select

from farm.config import SimulationConfig
from farm.core.action import ActionType, registry_action_index
from farm.core.agent import AgentComponentConfig, AgentFactory, AgentServices
from farm.core.decision.training.collector import ExperienceCollector
from farm.core.environment import Environment
from farm.core.simulation import init_random_seeds
from farm.database.models import ActionModel


def _learning_world(*, seed: int = 11):
    init_random_seeds(seed)
    config = SimulationConfig.from_centralized_config(environment="testing")
    config.database.use_in_memory_db = True
    config.seed = seed
    environment = Environment(
        width=20,
        height=20,
        resource_distribution={"amount": 0},
        config=config,
        db_path=":memory:",
    )
    services = AgentServices(
        spatial_service=environment.spatial_service,
        time_service=getattr(environment, "time_service", None),
        metrics_service=getattr(environment, "metrics_service", None),
        logging_service=getattr(environment, "logging_service", None),
        validation_service=getattr(environment, "validation_service", None),
        lifecycle_service=getattr(environment, "lifecycle_service", None),
    )
    factory = AgentFactory(services)
    agent = factory.create_learning_agent(
        "learner",
        (5.0, 5.0),
        initial_resources=20.0,
        config=AgentComponentConfig.from_simulation_config(config),
        environment=environment,
    )
    environment.add_agent(agent)
    return environment, agent


def _transitions(agent) -> list[dict]:
    buffer = agent.behavior.decision_module.algorithm.replay_buffer
    return list(buffer.buffer)


def test_move_is_stored_and_logged_under_the_registry_index():
    environment, agent = _learning_world()
    try:
        move = next(action for action in agent.actions if action.name == "move")
        expected_index = registry_action_index("move", agent.actions)
        assert expected_index == 1
        assert expected_index != ActionType.MOVE.value

        agent.behavior.decide_action = lambda *_args, **_kwargs: move
        agent.step()

        stored = _transitions(agent)
        assert stored, "expected the learning update to store a transition"
        assert stored[-1]["action"] == expected_index

        environment.db.logger.flush_all_buffers()
        session = environment.db.Session()
        try:
            rows = session.execute(
                select(ActionModel.action_type, ActionModel.module_type, ActionModel.details).where(
                    ActionModel.agent_id == agent.agent_id
                )
            ).all()
        finally:
            session.close()

        assert len(rows) == 1, f"expected one agent_actions row, got {len(rows)}"
        assert rows[0].module_type, "expected learning metadata on the executed-action row"
        assert rows[0].action_type == "move"
    finally:
        environment.cleanup()


def test_environment_step_uses_registry_order_for_move(monkeypatch):
    environment, agent = _learning_world()
    try:
        environment.reset()
        names = list(environment._action_mapping.values())
        move_index = registry_action_index("move")
        assert names[move_index] == "move"
        assert names[0] == "attack"
        monkeypatch.setattr("farm.core.action.random.choice", lambda _: (1, 0))
        start = agent.position
        environment.step(move_index)
        assert agent.position != start
    finally:
        environment.cleanup()


def test_collector_uses_compacted_environment_index_for_move():
    environment, agent = _learning_world()
    try:
        environment.update_action_space(["move", "gather"])
        assert list(environment._action_mapping.values()) == ["move", "gather"]
        assert environment.enabled_action_index("move") == 0
        assert registry_action_index("move", agent.actions) == 1

        move = next(action for action in agent.actions if action.name == "move")
        agent.decide_action = lambda *_args, **_kwargs: move
        collector = ExperienceCollector()
        collector.feature_engineer.extract_features = lambda *_args, **_kwargs: np.zeros(9)

        data = collector.collect_episode(agent, environment, max_steps=1)

        assert data[0][1] == 0
        environment.db.logger.flush_all_buffers()
        session = environment.db.Session()
        try:
            rows = session.execute(
                select(ActionModel.action_type).where(ActionModel.agent_id == agent.agent_id)
            ).all()
        finally:
            session.close()
        assert rows, "expected the compacted step to execute and log an action"
        assert rows[-1].action_type == "move"
    finally:
        environment.cleanup()
