"""Chromosome apply must push evolved memory_size / batch_size into Tianshou fields."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import gymnasium

from farm.config import SimulationConfig
from farm.core.agent.config.component_configs import AgentComponentConfig
from farm.core.agent.core import AgentCore
from farm.core.agent.factory import AgentFactory
from farm.core.agent.services import AgentServices
from farm.core.decision.config import DecisionConfig
from farm.core.decision.decision import TIANSHOU_AVAILABLE, DecisionModule
from farm.core.hyperparameter_chromosome import (
    apply_chromosome_to_learning_config,
    chromosome_from_learning_config,
    chromosome_from_values,
    compute_max_memory_size,
)
from farm.core.inheritance_telemetry import InheritanceTelemetry
from farm.core.initial_diversity import _apply_chromosome_to_agent
from farm.core.observations import ObservationConfig
from farm.runners.evolution_experiment import EvolutionExperiment, EvolutionExperimentConfig


class _FakeAgent:
    """Minimal stand-in accepted by :class:`DecisionModule`."""

    def __init__(self, agent_id: str = "test_agent") -> None:
        self.agent_id = agent_id


def _yaml_decision_config() -> DecisionConfig:
    cfg = SimulationConfig.from_centralized_config(environment="development")
    return AgentComponentConfig.from_simulation_config(cfg).decision


def _make_module(config: DecisionConfig) -> DecisionModule:
    return DecisionModule(
        agent=_FakeAgent(),
        action_space=gymnasium.spaces.Discrete(4),
        observation_space=gymnasium.spaces.Box(low=-1, high=1, shape=(8,)),
        config=config,
    )


def _build_parent_agent_for_reproduction(decision: DecisionConfig) -> AgentCore:
    agent = object.__new__(AgentCore)
    agent.agent_id = "parent_1"
    agent.agent_type = "system"
    agent.generation = 4
    agent.services = Mock()
    agent.environment = Mock()
    agent.environment.get_next_agent_id.return_value = "child_1"
    agent.environment.intrinsic_evolution_policy = None
    agent.environment.intrinsic_evolution_rng = None
    agent.environment.inheritance_telemetry = InheritanceTelemetry()
    agent.environment.observation_config = None
    agent.state = Mock()
    agent.state.position = (2.0, 3.0)
    agent.state._state = Mock()
    agent.state._state.model_copy.return_value = Mock()

    config = AgentComponentConfig.default()
    config.decision = decision
    agent.config = config

    resource_component = Mock()
    reproduction_component = Mock()
    reproduction_component.can_reproduce.return_value = True
    reproduction_component.config.offspring_cost = 5.0
    reproduction_component.config.offspring_initial_resources = 7.0
    reproduction_component.offspring_created = 0

    agent._components = {
        "resource": resource_component,
        "reproduction": reproduction_component,
    }
    agent.hyperparameter_chromosome = chromosome_from_learning_config(agent.config.decision)
    return agent


class TestApplyChromosomeMirrorsTianshouReplayFields(unittest.TestCase):
    def test_yaml_decision_config_updates_legacy_and_tianshou_fields(self):
        decision = _yaml_decision_config()
        self.assertEqual(decision.memory_size, 2000)
        self.assertEqual(decision.rl_buffer_size, 2000)
        self.assertEqual(decision.batch_size, 32)
        self.assertEqual(decision.rl_batch_size, 32)

        updated = apply_chromosome_to_learning_config(
            decision,
            chromosome_from_values(
                {
                    "memory_size": 5000.0,
                    "batch_size": 64.0,
                    "gamma": 0.97,
                    "dqn_hidden_size": 48.0,
                }
            ),
        )

        self.assertEqual(updated.memory_size, 5000)
        self.assertEqual(updated.batch_size, 64)
        self.assertEqual(updated.rl_buffer_size, 5000)
        self.assertEqual(updated.rl_batch_size, 64)
        self.assertEqual(updated.gamma, 0.97)
        self.assertEqual(updated.dqn_hidden_size, 48)
        self.assertEqual(decision.rl_buffer_size, 2000)
        self.assertEqual(decision.rl_batch_size, 32)

    def test_learning_config_without_rl_fields_still_updates_memory_and_batch(self):
        cfg = SimulationConfig.from_centralized_config(environment="development")
        updated_learning = apply_chromosome_to_learning_config(
            cfg.learning,
            chromosome_from_values({"memory_size": 5000.0, "batch_size": 64.0}),
        )
        self.assertEqual(updated_learning.memory_size, 5000)
        self.assertEqual(updated_learning.batch_size, 64)
        self.assertFalse(hasattr(updated_learning, "rl_buffer_size"))

        cfg.learning = updated_learning
        decision = AgentComponentConfig.from_simulation_config(cfg).decision
        self.assertEqual(decision.memory_size, 5000)
        self.assertEqual(decision.rl_buffer_size, 5000)
        self.assertEqual(decision.batch_size, 64)
        self.assertEqual(decision.rl_batch_size, 64)

    def test_evolution_experiment_projects_memory_and_batch_onto_learning_config(self):
        base = SimulationConfig.from_centralized_config(environment="development")
        experiment = EvolutionExperiment(base, EvolutionExperimentConfig())
        candidate = experiment._config_for_chromosome(
            chromosome_from_values({"memory_size": 5000.0, "batch_size": 64.0})
        )
        self.assertEqual(candidate.learning.memory_size, 5000)
        self.assertEqual(candidate.learning.batch_size, 64)
        decision = AgentComponentConfig.from_simulation_config(candidate).decision
        self.assertEqual(decision.rl_buffer_size, 5000)
        self.assertEqual(decision.rl_batch_size, 64)

    def test_apply_cannot_raise_rl_buffer_size_above_r_scaled_cap(self):
        decision = _yaml_decision_config()
        default_cap = compute_max_memory_size()
        updated = apply_chromosome_to_learning_config(
            decision,
            chromosome_from_values({"memory_size": float(default_cap)}),
        )
        self.assertEqual(updated.memory_size, default_cap)
        self.assertEqual(updated.rl_buffer_size, default_cap)
        self.assertLessEqual(updated.rl_buffer_size, default_cap)

        with self.assertRaises(ValueError):
            chromosome_from_values({"memory_size": float(default_cap + 1)})

        r12_cap = compute_max_memory_size(observation_radius=12)
        self.assertLess(r12_cap, default_cap)
        r12_updated = apply_chromosome_to_learning_config(
            decision,
            chromosome_from_values(
                {"memory_size": float(r12_cap)},
                observation_radius=12,
            ),
        )
        self.assertEqual(r12_updated.rl_buffer_size, r12_cap)
        self.assertLessEqual(r12_updated.rl_buffer_size, r12_cap)

        with self.assertRaises(ValueError):
            chromosome_from_values(
                {"memory_size": float(r12_cap + 1)},
                observation_radius=12,
            )

    def test_rl_batch_size_is_clamped_when_it_would_exceed_buffer(self):
        decision = _yaml_decision_config()
        updated = apply_chromosome_to_learning_config(
            decision,
            chromosome_from_values({"memory_size": 4.0, "batch_size": 8.0}),
        )
        self.assertEqual(updated.memory_size, 4)
        self.assertEqual(updated.batch_size, 8)
        self.assertEqual(updated.rl_buffer_size, 4)
        self.assertEqual(updated.rl_batch_size, 4)

    def test_learning_agent_clamps_live_batch_when_buffer_is_smaller(self):
        config = AgentComponentConfig.default()
        config.decision = DecisionConfig(
            algorithm_type="dqn",
            memory_size=4,
            rl_buffer_size=4,
            batch_size=8,
            rl_batch_size=8,
        )
        services = AgentServices(
            spatial_service=Mock(),
            time_service=Mock(current_time=Mock(return_value=0)),
            metrics_service=Mock(),
            logging_service=Mock(),
            validation_service=Mock(is_valid_position=Mock(return_value=True)),
            lifecycle_service=Mock(),
        )
        agent = AgentFactory(services).create_learning_agent(
            "founder",
            (0.0, 0.0),
            config=config,
        )
        self.assertEqual(agent.config.decision.rl_buffer_size, 4)
        self.assertEqual(agent.config.decision.rl_batch_size, 4)
        self.assertEqual(agent.config.decision.batch_size, 8)

    def test_learning_agent_clamps_batch_when_radius_cap_lowers_buffer(self):
        observation_radius = 60
        radius_cap = compute_max_memory_size(observation_radius=observation_radius)
        self.assertLess(radius_cap, 512)

        config = AgentComponentConfig.default()
        config.decision = DecisionConfig(
            algorithm_type="dqn",
            memory_size=2000,
            rl_buffer_size=2000,
            batch_size=512,
            rl_batch_size=512,
        )
        services = AgentServices(
            spatial_service=Mock(),
            time_service=Mock(current_time=Mock(return_value=0)),
            metrics_service=Mock(),
            logging_service=Mock(),
            validation_service=Mock(is_valid_position=Mock(return_value=True)),
            lifecycle_service=Mock(),
        )
        environment = SimpleNamespace(
            observation_config=ObservationConfig(R=observation_radius),
            config=None,
            db=None,
        )
        agent = AgentFactory(services).create_learning_agent(
            "founder",
            (0.0, 0.0),
            config=config,
            environment=environment,
        )
        self.assertEqual(agent.config.decision.rl_buffer_size, radius_cap)
        self.assertEqual(agent.config.decision.rl_batch_size, radius_cap)
        self.assertEqual(agent.config.decision.memory_size, radius_cap)
        self.assertEqual(agent.config.decision.batch_size, 512)


@unittest.skipUnless(TIANSHOU_AVAILABLE, "Tianshou required for live replay-buffer wiring tests")
class TestLiveDecisionModuleReplayWiring(unittest.TestCase):
    def test_reconstructed_module_uses_evolved_buffer_and_batch(self):
        decision = _yaml_decision_config()
        updated = apply_chromosome_to_learning_config(
            decision,
            chromosome_from_values({"memory_size": 5000.0, "batch_size": 64.0}),
        )
        module = _make_module(updated)
        self.assertEqual(module.algorithm.replay_buffer.max_size, 5000)
        self.assertEqual(module.algorithm.batch_size, 64)

    def test_initial_diversity_apply_updates_live_decision_module(self):
        decision = _yaml_decision_config()
        module = _make_module(decision)
        self.assertEqual(module.algorithm.replay_buffer.max_size, 2000)
        self.assertEqual(module.algorithm.batch_size, 32)

        agent = SimpleNamespace(
            config=SimpleNamespace(decision=decision),
            hyperparameter_chromosome=chromosome_from_learning_config(decision),
            behavior=SimpleNamespace(decision_module=module),
        )
        _apply_chromosome_to_agent(
            agent,
            chromosome_from_values({"memory_size": 5000.0, "batch_size": 64.0}),
        )

        self.assertEqual(agent.config.decision.rl_buffer_size, 5000)
        self.assertEqual(agent.config.decision.rl_batch_size, 64)
        self.assertEqual(module.algorithm.replay_buffer.max_size, 5000)
        self.assertEqual(module.algorithm.batch_size, 64)
        self.assertIs(module.config, agent.config.decision)

    def test_initial_diversity_apply_preserves_reward_genes(self):
        decision = _yaml_decision_config()
        agent = SimpleNamespace(
            config=SimpleNamespace(decision=decision),
            hyperparameter_chromosome=chromosome_from_learning_config(decision),
            behavior=SimpleNamespace(decision_module=None),
        )
        seeded = chromosome_from_values(
            {
                "memory_size": 5000.0,
                "batch_size": 64.0,
                "reward_resource_weight": 1.75,
                "reward_death_penalty": 22.0,
                "reward_gather_bonus": 0.8,
            }
        )

        _apply_chromosome_to_agent(agent, seeded)

        self.assertEqual(agent.config.decision.rl_buffer_size, 5000)
        self.assertEqual(
            agent.hyperparameter_chromosome.get_value("reward_resource_weight"),
            1.75,
        )
        self.assertEqual(
            agent.hyperparameter_chromosome.get_value("reward_death_penalty"),
            22.0,
        )
        self.assertEqual(
            agent.hyperparameter_chromosome.get_value("reward_gather_bonus"),
            0.8,
        )

    def test_reproduction_child_config_builds_module_with_evolved_replay_sizes(self):
        parent_decision = _yaml_decision_config()
        parent = _build_parent_agent_for_reproduction(parent_decision)
        parent.hyperparameter_chromosome = chromosome_from_values(
            {"memory_size": 5000.0, "batch_size": 64.0}
        )

        offspring = Mock()
        offspring.state = Mock()
        offspring.state._state = Mock()
        offspring.state._state.model_copy.return_value = Mock()

        with patch("farm.core.agent.factory.AgentFactory") as factory_cls:
            factory = factory_cls.return_value
            factory.create_learning_agent.return_value = offspring
            success = AgentCore.reproduce(parent)

        self.assertTrue(success)
        child_config = factory.create_learning_agent.call_args.kwargs["config"]
        self.assertEqual(child_config.decision.memory_size, 5000)
        self.assertEqual(child_config.decision.batch_size, 64)
        self.assertEqual(child_config.decision.rl_buffer_size, 5000)
        self.assertEqual(child_config.decision.rl_batch_size, 64)

        module = _make_module(child_config.decision)
        self.assertEqual(module.algorithm.replay_buffer.max_size, 5000)
        self.assertEqual(module.algorithm.batch_size, 64)

    def test_restore_apply_reclamps_saved_buffer_to_current_observation_cap(self):
        r12_cap = compute_max_memory_size(observation_radius=12)
        saved = chromosome_from_values(
            {
                "memory_size": 20000.0,
                "batch_size": 64.0,
                "reward_resource_weight": 1.5,
                "reward_health_weight": 0.25,
            }
        )
        decision = DecisionConfig(
            algorithm_type="dqn",
            memory_size=r12_cap,
            rl_buffer_size=r12_cap,
            batch_size=32,
            rl_batch_size=32,
        )
        module = _make_module(decision)
        agent = SimpleNamespace(
            environment=SimpleNamespace(observation_config=SimpleNamespace(R=12)),
            config=SimpleNamespace(decision=decision),
            hyperparameter_chromosome=saved,
            behavior=SimpleNamespace(decision_module=module),
        )

        _apply_chromosome_to_agent(agent, saved)

        self.assertEqual(agent.config.decision.memory_size, r12_cap)
        self.assertEqual(agent.config.decision.rl_buffer_size, r12_cap)
        self.assertEqual(module.algorithm.replay_buffer.max_size, r12_cap)
        memory_gene = agent.hyperparameter_chromosome.get_gene("memory_size")
        self.assertIsNotNone(memory_gene)
        self.assertEqual(memory_gene.max_value, float(r12_cap))
        self.assertEqual(agent.hyperparameter_chromosome.get_value("memory_size"), float(r12_cap))
        self.assertEqual(
            agent.hyperparameter_chromosome.get_value("reward_resource_weight"),
            1.5,
        )
        self.assertEqual(
            agent.hyperparameter_chromosome.get_value("reward_health_weight"),
            0.25,
        )


if __name__ == "__main__":
    unittest.main()
