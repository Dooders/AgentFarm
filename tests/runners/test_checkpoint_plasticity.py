"""Resuming a run must not change how much an agent explores or how fast it learns."""

from __future__ import annotations

import random
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import gymnasium
import pytest

from farm.config import SimulationConfig
from farm.core.decision.config import DecisionConfig
from farm.core.decision.decision import TIANSHOU_AVAILABLE, DecisionModule
from farm.core.hyperparameter_chromosome import chromosome_from_learning_config
from farm.runners.intrinsic_evolution_checkpoint import _serialize_agent, restore_environment_from_checkpoint
from farm.runners.intrinsic_evolution_experiment import IntrinsicEvolutionPolicy

EPSILON_START = 0.8
LEARNING_RATE = 0.01

requires_tianshou = pytest.mark.skipif(not TIANSHOU_AVAILABLE, reason="Tianshou required for live DQN modules")


def _agent():
    """Build a mock agent around a real DQN module, as the factory would at birth."""
    decision = DecisionConfig(algorithm_type="dqn", epsilon_start=EPSILON_START, learning_rate=LEARNING_RATE)
    agent = MagicMock(
        agent_id="agent-1",
        agent_type="AgentCore",
        position=(2, 2),
        resource_level=5.0,
        current_health=None,
        health=None,
        generation=1,
        genome_id=None,
        parent_ids=[],
        alive=True,
        environment=None,
    )
    agent.config = SimpleNamespace(decision=decision)
    agent.hyperparameter_chromosome = chromosome_from_learning_config(decision)
    agent.behavior = SimpleNamespace(
        decision_module=DecisionModule(
            agent=SimpleNamespace(agent_id="agent-1"),
            action_space=gymnasium.spaces.Discrete(4),
            observation_space=gymnasium.spaces.Box(low=-1, high=1, shape=(8,)),
            config=decision,
        )
    )
    return agent


def _resume(saved_agent: dict):
    """Restore ``saved_agent`` through the real checkpoint path and return its DQN."""
    resumed = _agent()
    environment = MagicMock(resources=[], db=None, spatial_index=None, agents=[], time=0)
    environment._agent_objects = {}
    environment.identity._agent_counter = 0
    environment.add_agent.side_effect = lambda agent, **_: environment._agent_objects.update({agent.agent_id: agent})
    with (
        patch("farm.core.environment.Environment", return_value=environment),
        patch("farm.core.agent.factory.AgentFactory") as factory_cls,
        patch("farm.core.simulation.create_services_from_environment"),
    ):
        factory_cls.return_value.create_learning_agent.return_value = resumed
        restore_environment_from_checkpoint(
            {"logical_step": 40, "environment_time": 40, "resources": [], "agents": [saved_agent], "rng": {}},
            config=SimulationConfig(),
            path=None,
            policy=IntrinsicEvolutionPolicy(),
            policy_rng=random.Random(0),
        )
    return resumed.behavior.decision_module.algorithm


@requires_tianshou
def test_resume_keeps_exploration_and_learning_rate():
    agent = _agent()
    # Decayed exploration and a damped learning rate, as in an experienced P2 child.
    agent.behavior.decision_module.algorithm.load_model_state(
        {"plasticity_state": {"epsilon": 0.05, "learning_rate": LEARNING_RATE * 0.5}}
    )

    algorithm = _resume(_serialize_agent(agent))

    assert algorithm.epsilon == pytest.approx(0.05)
    assert float(algorithm.policy.eps) == pytest.approx(0.05)
    assert list(algorithm._get_learning_rates().values()) == [pytest.approx(LEARNING_RATE * 0.5)]


@requires_tianshou
def test_checkpoints_saved_without_plasticity_still_resume():
    saved = _serialize_agent(_agent())
    del saved["model_state"]["plasticity_state"]

    algorithm = _resume(saved)

    assert algorithm.epsilon == pytest.approx(EPSILON_START)


def test_algorithms_with_the_basic_interface_still_save_their_weights():
    agent = SimpleNamespace(
        agent_id="agent-1",
        position=(2, 2),
        resource_level=5.0,
        behavior=SimpleNamespace(
            decision_module=SimpleNamespace(
                algorithm=SimpleNamespace(get_model_state=lambda: {"policy_state_dict": {"w": 1}})
            )
        ),
    )

    assert _serialize_agent(agent)["model_state"] == {"policy_state_dict": {"w": 1}}
