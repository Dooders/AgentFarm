"""Exploration that newborns start with, by inheritance mode (#1326).

Live DQN actions are epsilon-greedy, so inherited weights only affect the
decisions a child makes greedily. These tests pin what each mode gives a newborn
today and check that ``newborn_epsilon`` makes the modes match.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock, patch

import gymnasium
import numpy as np
import pytest

from farm.core.agent.config.component_configs import AgentComponentConfig
from farm.core.agent.core import AgentCore
from farm.core.decision.config import DecisionConfig
from farm.core.decision.decision import TIANSHOU_AVAILABLE, DecisionModule
from farm.core.hyperparameter_chromosome import chromosome_from_learning_config
from farm.core.inheritance_telemetry import InheritanceTelemetry
from farm.core.policy_inheritance import apply_newborn_epsilon
from farm.runners.intrinsic_evolution_experiment import IntrinsicEvolutionPolicy

MODES = ("baldwinian", "lamarckian", "p2", "p3", "p4")
STATE_DIM = 8
PARENT_EPSILON = 0.4

requires_tianshou = pytest.mark.skipif(not TIANSHOU_AVAILABLE, reason="Tianshou required for live DQN modules")


def _decision_module(config: DecisionConfig) -> DecisionModule:
    return DecisionModule(
        agent=SimpleNamespace(agent_id="agent"),
        action_space=gymnasium.spaces.Discrete(4),
        observation_space=gymnasium.spaces.Box(low=-1, high=1, shape=(STATE_DIM,)),
        config=config,
    )


def _reproduce(
    mode: str,
    *,
    epsilon_start: float = 1.0,
    epsilon_min: float | None = None,
    parent_resources: float = 100.0,
    **policy_kwargs,
):
    """Run one real birth and return the child's DQN and the run's telemetry.

    Parent and child own real networks. The parent has already decayed to
    ``PARENT_EPSILON``, as it would after some experience.
    """
    decision_kwargs: dict = {"algorithm_type": "dqn", "epsilon_start": epsilon_start}
    if epsilon_min is not None:
        decision_kwargs["epsilon_min"] = epsilon_min
    decision = DecisionConfig(**decision_kwargs)
    parent = object.__new__(AgentCore)
    parent.agent_id = "parent"
    parent.agent_type = "system"
    parent.generation = 0
    parent.services = Mock()
    parent.state = Mock(position=(0.0, 0.0))
    parent.config = AgentComponentConfig.default()
    parent.config.decision = decision
    parent.hyperparameter_chromosome = chromosome_from_learning_config(decision)
    reproduction = Mock(offspring_created=0)
    reproduction.config.offspring_cost = 5.0
    reproduction.config.offspring_initial_resources = 7.0
    parent._components = {"resource": Mock(level=parent_resources), "reproduction": reproduction}
    parent.behavior = SimpleNamespace(decision_module=_decision_module(decision))
    parent.behavior.decision_module.algorithm.set_epsilon(PARENT_EPSILON)
    parent.environment = Mock(
        intrinsic_evolution_policy=IntrinsicEvolutionPolicy(
            mutation_rate=0.0, mutation_scale=0.0, inheritance_mode=mode, **policy_kwargs
        ),
        intrinsic_evolution_rng=None,
        inheritance_telemetry=InheritanceTelemetry(),
        observation_config=None,
    )
    parent.environment.get_next_agent_id.return_value = "child"

    child = Mock(agent_id="child")

    def create_learning_agent(**kwargs):
        child.behavior = SimpleNamespace(decision_module=_decision_module(kwargs["config"].decision))
        return child

    with patch("farm.core.agent.factory.AgentFactory") as factory_cls:
        factory_cls.return_value.create_learning_agent.side_effect = create_learning_agent
        assert AgentCore.reproduce(parent) is True

    return child.behavior.decision_module.algorithm, parent.environment.inheritance_telemetry


@requires_tianshou
@pytest.mark.parametrize(
    ("mode", "expected"),
    [("baldwinian", 1.0), ("lamarckian", 1.0), ("p2", PARENT_EPSILON * 0.5), ("p3", 1.0), ("p4", 1.0)],
)
def test_default_newborn_exploration_differs_only_in_p2(mode, expected):
    algorithm, telemetry = _reproduce(mode)

    assert algorithm.epsilon == pytest.approx(expected)
    assert telemetry.warmstart_applied == (0 if mode == "baldwinian" else 1)
    assert telemetry.warmstart_skipped == 0


@requires_tianshou
@pytest.mark.parametrize("mode", [m for m in MODES if m != "p2"])
def test_default_newborn_exploration_follows_the_childs_gene(mode):
    algorithm, _ = _reproduce(mode, epsilon_start=0.6)

    assert algorithm.epsilon == pytest.approx(0.6)


@requires_tianshou
@pytest.mark.parametrize("epsilon", [0.0, 0.2, 1.0])
@pytest.mark.parametrize("mode", MODES)
def test_newborn_epsilon_matches_every_mode(mode, epsilon):
    algorithm, _ = _reproduce(mode, epsilon_start=0.6, newborn_epsilon=epsilon)

    assert algorithm.epsilon == pytest.approx(epsilon)
    assert float(algorithm.policy.eps) == pytest.approx(epsilon)


@requires_tianshou
def test_newborn_epsilon_applies_when_the_warm_start_is_skipped():
    algorithm, telemetry = _reproduce("p4", parent_resources=0.0, newborn_epsilon=0.2)

    assert telemetry.warmstart_skipped == 1
    assert algorithm.epsilon == pytest.approx(0.2)


@requires_tianshou
def test_newborn_epsilon_decays_from_the_configured_value():
    algorithm, _ = _reproduce("lamarckian", newborn_epsilon=0.2)
    algorithm.select_action(np.zeros(STATE_DIM, dtype=np.float32))

    assert algorithm.epsilon == pytest.approx(0.2 * DecisionConfig().epsilon_decay)


@requires_tianshou
def test_newborn_epsilon_below_epsilon_min_floors_after_the_first_decision():
    algorithm, _ = _reproduce("lamarckian", newborn_epsilon=0.0, epsilon_min=0.1)
    state = np.zeros(STATE_DIM, dtype=np.float32)

    assert algorithm.epsilon == pytest.approx(0.0)
    algorithm.select_action(state)
    assert algorithm.last_action_was_greedy is True
    assert algorithm.epsilon == pytest.approx(0.1)

    algorithm.select_action(state)
    assert algorithm.epsilon == pytest.approx(0.1)


@requires_tianshou
@pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan")])
def test_set_epsilon_rejects_values_outside_the_unit_interval(bad):
    algorithm = _decision_module(DecisionConfig(algorithm_type="dqn")).algorithm

    with pytest.raises(ValueError, match="between 0 and 1"):
        algorithm.set_epsilon(bad)
    assert algorithm.epsilon == pytest.approx(1.0)


@requires_tianshou
def test_wrapper_reports_whether_the_network_chose_the_action():
    algorithm = _decision_module(DecisionConfig(algorithm_type="dqn")).algorithm
    state = np.zeros(STATE_DIM, dtype=np.float32)
    assert algorithm.last_action_was_greedy is None

    algorithm.set_epsilon(1.0)
    algorithm.select_action(state)
    assert algorithm.last_action_was_greedy is False

    algorithm.set_epsilon(0.0)
    algorithm.select_action(state)
    assert algorithm.last_action_was_greedy is True

    algorithm.select_action_with_mask(state, np.zeros(4, dtype=bool))
    assert algorithm.last_action_was_greedy is None


def test_apply_newborn_epsilon_reports_algorithms_without_a_schedule():
    offspring = SimpleNamespace(
        agent_id="child",
        behavior=SimpleNamespace(decision_module=SimpleNamespace(algorithm=SimpleNamespace())),
    )

    assert apply_newborn_epsilon(offspring, 0.2) is False
    assert apply_newborn_epsilon(SimpleNamespace(agent_id="child", behavior=None), 0.2) is False


def _deciding_agent(*, generation: int, age: int, greedy) -> AgentCore:
    agent = object.__new__(AgentCore)
    agent.generation = generation
    agent._decisions_made = age
    agent.environment = SimpleNamespace(inheritance_telemetry=InheritanceTelemetry())
    agent.behavior = SimpleNamespace(
        decision_module=SimpleNamespace(algorithm=SimpleNamespace(last_action_was_greedy=greedy))
    )
    return agent


def test_offspring_decisions_are_counted_by_age():
    agent = _deciding_agent(generation=1, age=10, greedy=True)
    agent._record_newborn_decision()

    # Age 10 is the eleventh step, so it falls outside "the first 10 steps".
    telemetry = agent.environment.inheritance_telemetry
    assert telemetry.newborn_decisions == {25: 1, 50: 1, 100: 1}
    assert telemetry.newborn_greedy_decisions == {25: 1, 50: 1, 100: 1}


def test_step_counts_the_decision_it_makes():
    agent = _deciding_agent(generation=1, age=0, greedy=True)
    agent.agent_id = "child"
    agent.alive = True
    agent._components = {}
    agent.behavior.decide_action = Mock()
    agent._create_observation = Mock()
    agent._get_enabled_actions = Mock(return_value=None)
    agent._execute_action = Mock()
    for name in ("_capture_reward_baseline", "_capture_post_metabolism_reward_baseline", "_numeric_resource_level"):
        setattr(agent, name, Mock())

    AgentCore.step(agent)

    telemetry = agent.environment.inheritance_telemetry
    assert telemetry.decide_action_failures == 0
    assert telemetry.newborn_greedy_decisions[10] == 1
    agent._execute_action.assert_called_once()


@pytest.mark.parametrize(
    "overrides",
    [{"generation": 0}, {"age": 100}, {"greedy": None}],
    ids=["founder", "past-early-life", "not-epsilon-greedy"],
)
def test_other_decisions_are_not_counted(overrides):
    agent = _deciding_agent(**{"generation": 1, "age": 0, "greedy": True, **overrides})
    agent._record_newborn_decision()

    assert not agent.environment.inheritance_telemetry.newborn_decisions


def test_age_advances_with_each_decision():
    agent = _deciding_agent(generation=1, age=0, greedy=True)
    for _ in range(12):
        agent._record_newborn_decision()

    telemetry = agent.environment.inheritance_telemetry
    assert telemetry.newborn_decisions[10] == 10
    assert telemetry.newborn_decisions[25] == 12


def test_recording_is_skipped_without_telemetry():
    agent = _deciding_agent(generation=1, age=0, greedy=True)
    agent.environment = SimpleNamespace()

    agent._record_newborn_decision()
