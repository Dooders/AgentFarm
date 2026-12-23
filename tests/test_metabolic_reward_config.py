"""Training reward includes or excludes metabolism from an explicit RewardConfig flag."""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import Mock

import pytest
import torch

from farm.config import SimulationConfig
from farm.core.action import action_registry
from farm.core.agent import AgentComponentConfig, AgentFactory, AgentServices
from farm.core.agent.config.component_configs import RewardConfig
from farm.core.environment import Environment
from farm.core.resources import Resource


METABOLIC_COST = 0.15
START_RESOURCES = 5.0
GATHER_AMOUNT = 10.0
RESOURCE_WEIGHT = 0.1
SURVIVAL = 0.1
ACTION_BONUS = 0.05


def _expected_reward(*, include_metabolic_cost: bool, action_name: str, gathered: float) -> float:
    resource_after = START_RESOURCES - METABOLIC_COST + gathered
    baseline = START_RESOURCES if include_metabolic_cost else START_RESOURCES - METABOLIC_COST
    reward = (resource_after - baseline) * RESOURCE_WEIGHT + SURVIVAL
    if action_name != "pass":
        reward += ACTION_BONUS
    return reward


def _make_world(*, include_metabolic_cost: bool = True, with_resource: bool = False):
    config = SimulationConfig.from_centralized_config(environment="testing")
    config.database.use_in_memory_db = True
    environment = Environment(
        width=20,
        height=20,
        resource_distribution={"amount": 0},
        config=config,
        db_path=None,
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
    agent_config = AgentComponentConfig.from_simulation_config(config)
    agent_config.reward = replace(agent_config.reward, include_metabolic_cost=include_metabolic_cost)
    agent = factory.create_default_agent(
        "metabolizer",
        (5.0, 5.0),
        initial_resources=START_RESOURCES,
        config=agent_config,
        environment=environment,
    )
    environment.add_agent(agent)
    if with_resource:
        environment.resources = [
            Resource(
                resource_id=0,
                position=(5.0, 5.0),
                amount=GATHER_AMOUNT,
                max_amount=GATHER_AMOUNT,
                regeneration_rate=0.0,
            )
        ]
        environment.spatial_index.set_references(list(environment._agent_objects.values()), environment.resources)
        environment.spatial_index.update()
    captured: dict[str, float] = {}
    original_update = agent.behavior.update

    def capturing_update(*args, **kwargs):
        captured["reward"] = kwargs["reward"] if "reward" in kwargs else args[2]
        return original_update(*args, **kwargs)

    agent.behavior.update = capturing_update
    return environment, agent, captured


def _run_action(agent, action_name: str) -> None:
    action = action_registry.get(action_name)
    agent.behavior.decide_action = Mock(return_value=action)
    agent.step()


@pytest.mark.parametrize("include_metabolic_cost", [True, False])
@pytest.mark.parametrize(
    ("action_name", "with_resource", "gathered"),
    [
        ("pass", False, 0.0),
        ("gather", False, 0.0),
        ("gather", True, GATHER_AMOUNT),
    ],
)
def test_exact_training_rewards_for_metabolic_flag(include_metabolic_cost, action_name, with_resource, gathered):
    environment, agent, captured = _make_world(
        include_metabolic_cost=include_metabolic_cost,
        with_resource=with_resource,
    )
    try:
        _run_action(agent, action_name)
        expected = _expected_reward(
            include_metabolic_cost=include_metabolic_cost,
            action_name=action_name,
            gathered=gathered,
        )
        assert captured["reward"] == pytest.approx(expected)
        assert agent.get_component("resource").config.base_consumption_rate == pytest.approx(METABOLIC_COST)
        assert agent.get_component("resource").level == pytest.approx(START_RESOURCES - METABOLIC_COST + gathered)
    finally:
        environment.cleanup()


def test_default_reward_config_includes_metabolic_cost():
    assert RewardConfig().include_metabolic_cost is True
    config = SimulationConfig.from_centralized_config(environment="testing")
    projected = AgentComponentConfig.from_simulation_config(config)
    assert projected.reward.include_metabolic_cost is True


def test_state_sync_after_metabolism_cannot_drop_default_metabolic_cost():
    """Syncing ``self.state`` after ``on_step_start`` must not hide the -0.15 cost."""
    environment, agent, captured = _make_world(include_metabolic_cost=True)
    try:
        resource = agent.get_component("resource")
        original_on_step_start = resource.on_step_start

        def consume_then_sync():
            original_on_step_start()
            agent._update_state_snapshot()

        resource.on_step_start = consume_then_sync
        _run_action(agent, "pass")
        assert captured["reward"] == pytest.approx(0.085)
        assert agent.state.resource_level == pytest.approx(START_RESOURCES - METABOLIC_COST)
    finally:
        environment.cleanup()


def _learning_world(*, include_metabolic_cost: bool, initial_resources: float, starvation_threshold: int):
    config = SimulationConfig.from_centralized_config(environment="testing")
    config.database.use_in_memory_db = True
    config.agent_behavior.starvation_threshold = starvation_threshold
    environment = Environment(
        width=20,
        height=20,
        resource_distribution={"amount": 0},
        config=config,
        db_path=None,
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
    agent_config = AgentComponentConfig.from_simulation_config(config)
    agent_config.reward = replace(agent_config.reward, include_metabolic_cost=include_metabolic_cost)
    agent = factory.create_learning_agent(
        "learner",
        (5.0, 5.0),
        initial_resources=initial_resources,
        config=agent_config,
        environment=environment,
    )
    environment.add_agent(agent)
    return environment, agent


def _terminal_rewards(agent) -> list[float]:
    algorithm = agent.behavior.decision_module.algorithm
    buffer = getattr(algorithm, "replay_buffer", None)
    if buffer is not None and hasattr(buffer, "buffer"):
        return [transition["reward"] for transition in buffer.buffer if transition["done"]]
    memory = getattr(algorithm, "memory", None)
    if memory is not None:
        return [item[2] for item in memory if item[4]]
    raise AssertionError("learning agent has no replay buffer")


@pytest.mark.parametrize(
    ("include_metabolic_cost", "expected_reward"),
    [
        (True, -10.01),
        (False, -10.0),
    ],
)
def test_depletion_terminal_reward_honors_metabolic_flag(include_metabolic_cost, expected_reward):
    """Starvation inside ``on_step_start`` must still honor ``include_metabolic_cost``."""
    environment, agent = _learning_world(
        include_metabolic_cost=include_metabolic_cost,
        initial_resources=0.1,
        starvation_threshold=1,
    )
    try:
        agent.step()
        assert not agent.alive
        rewards = _terminal_rewards(agent)
        assert len(rewards) == 1
        assert rewards[0] == pytest.approx(expected_reward)
    finally:
        environment.cleanup()


def test_execute_action_outside_step_falls_back_to_current_snapshot():
    environment, agent, captured = _make_world(include_metabolic_cost=True)
    try:
        observation = torch.zeros((1, 11, 11), dtype=torch.float32)
        agent._execute_action(action_registry.get("pass"), observation)
        # No metabolism ran, so the fallback snapshot sees a zero resource delta.
        assert captured["reward"] == pytest.approx(SURVIVAL)
        assert agent.get_component("resource").level == pytest.approx(START_RESOURCES)
    finally:
        environment.cleanup()
