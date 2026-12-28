"""
Unit tests for configuration classes in farm.config.

This module tests the core configuration dataclasses including:
- VisualizationConfig
- RedisMemoryConfig
- Basic config serialization/deserialization
"""

import unittest
from pathlib import Path

from farm.config import RedisMemoryConfig, SimulationConfig, VisualizationConfig
from farm.config.config import DeviceConfig, LearningConfig, PerformanceConfig
from farm.core.agent.config.component_configs import (
    AgentComponentConfig,
    dqn_config_conflicts,
    warn_if_dqn_defaults_disagree,
)
from farm.core.decision.config import DecisionConfig
from farm.core.hyperparameter_chromosome import default_hyperparameter_chromosome
from farm.core.observations import ObservationConfig


class TestVisualizationConfig(unittest.TestCase):
    """Test cases for VisualizationConfig class."""

    def test_default_initialization(self):
        """Test that VisualizationConfig initializes with correct defaults."""
        config = VisualizationConfig()

        self.assertEqual(config.canvas_size, (400, 400))
        self.assertEqual(config.padding, 20)
        self.assertEqual(config.background_color, "black")
        self.assertEqual(config.max_animation_frames, 5)
        self.assertEqual(config.animation_min_delay, 50)
        self.assertEqual(config.max_resource_amount, 30)
        self.assertEqual(config.resource_colors, {"glow_red": 50, "glow_green": 255, "glow_blue": 50})
        self.assertEqual(config.resource_size, 2)
        self.assertEqual(config.agent_radius_scale, 2)
        self.assertEqual(config.birth_radius_scale, 4)
        self.assertEqual(config.death_mark_scale, 1.5)
        self.assertEqual(config.agent_colors, {
            "SystemAgent": "blue",
            "IndependentAgent": "red",
            "ControlAgent": "#DAA520",
            "OrderAgent": "purple",
            "ChaosAgent": "orange",
        })
        self.assertEqual(config.min_font_size, 10)
        self.assertEqual(config.font_scale_factor, 40)
        self.assertEqual(config.font_family, "arial")
        self.assertEqual(config.death_mark_color, [255, 0, 0])
        self.assertEqual(config.birth_mark_color, [255, 255, 255])
        expected_metric_colors = {
            "total_agents": "#4a90e2",
            "system_agents": "#50c878",
            "independent_agents": "#e74c3c",
            "control_agents": "#DAA520",
            "order_agents": "#9932CC",
            "chaos_agents": "#FF8C00",
            "total_resources": "#f39c12",
            "average_agent_resources": "#9b59b6",
        }
        self.assertEqual(config.metric_colors, expected_metric_colors)

    def test_custom_initialization(self):
        """Test that VisualizationConfig can be initialized with custom values."""
        custom_colors = {"SystemAgent": "green", "IndependentAgent": "purple"}
        custom_metric_colors = {"total_agents": "#ff0000"}

        config = VisualizationConfig(
            canvas_size=(800, 600),
            padding=50,
            background_color="white",
            agent_colors=custom_colors,
            metric_colors=custom_metric_colors
        )

        self.assertEqual(config.canvas_size, (800, 600))
        self.assertEqual(config.padding, 50)
        self.assertEqual(config.background_color, "white")
        self.assertEqual(config.agent_colors, custom_colors)
        self.assertEqual(config.metric_colors, custom_metric_colors)

    def test_to_dict_conversion(self):
        """Test that to_dict converts config to proper dictionary format."""
        config = VisualizationConfig(
            canvas_size=(800, 600),
            death_mark_color=[255, 100, 100],
            birth_mark_color=[200, 200, 200]
        )

        config_dict = config.to_dict()

        # Check that tuples are converted to lists
        self.assertEqual(config_dict["canvas_size"], [800, 600])

        # Check that lists remain lists
        self.assertEqual(config_dict["death_mark_color"], [255, 100, 100])
        self.assertEqual(config_dict["birth_mark_color"], [200, 200, 200])

        # Check that nested dicts are preserved
        self.assertEqual(config_dict["agent_colors"], {
            "SystemAgent": "blue",
            "IndependentAgent": "red",
            "ControlAgent": "#DAA520",
            "OrderAgent": "purple",
            "ChaosAgent": "orange",
        })

        # Check basic types
        self.assertEqual(config_dict["padding"], 20)
        self.assertEqual(config_dict["background_color"], "black")

    def test_from_dict_creation(self):
        """Test that from_dict creates config from dictionary."""
        config_dict = {
            "canvas_size": [1024, 768],
            "padding": 30,
            "background_color": "gray",
            "max_animation_frames": 10,
            "agent_colors": {"SystemAgent": "cyan", "IndependentAgent": "magenta"},
            "death_mark_color": [128, 128, 128],
            "birth_mark_color": [255, 255, 0]
        }

        config = VisualizationConfig.from_dict(config_dict)

        # Check tuple conversion from list
        self.assertEqual(config.canvas_size, (1024, 768))

        # Check basic fields
        self.assertEqual(config.padding, 30)
        self.assertEqual(config.background_color, "gray")
        self.assertEqual(config.max_animation_frames, 10)

        # Check dict fields
        self.assertEqual(config.agent_colors, {"SystemAgent": "cyan", "IndependentAgent": "magenta"})

        # Check list fields
        self.assertEqual(config.death_mark_color, [128, 128, 128])
        self.assertEqual(config.birth_mark_color, [255, 255, 0])

    def test_round_trip_serialization(self):
        """Test that config can be serialized and deserialized without data loss."""
        original_config = VisualizationConfig(
            canvas_size=(1920, 1080),
            padding=40,
            background_color="navy",
            agent_colors={"SystemAgent": "yellow", "IndependentAgent": "orange"}
        )

        # Serialize to dict
        config_dict = original_config.to_dict()

        # Deserialize from dict
        restored_config = VisualizationConfig.from_dict(config_dict)

        # Check that all fields match
        self.assertEqual(original_config.canvas_size, restored_config.canvas_size)
        self.assertEqual(original_config.padding, restored_config.padding)
        self.assertEqual(original_config.background_color, restored_config.background_color)
        self.assertEqual(original_config.agent_colors, restored_config.agent_colors)
        self.assertEqual(original_config.death_mark_color, restored_config.death_mark_color)
        self.assertEqual(original_config.metric_colors, restored_config.metric_colors)


class TestRedisMemoryConfig(unittest.TestCase):
    """Test cases for RedisMemoryConfig class."""

    def test_default_initialization(self):
        """Test that RedisMemoryConfig initializes with correct defaults."""
        config = RedisMemoryConfig()

        self.assertEqual(config.host, "localhost")
        self.assertEqual(config.port, 6379)
        self.assertEqual(config.db, 0)
        self.assertEqual(config.password, None)
        self.assertEqual(config.decode_responses, True)
        self.assertEqual(config.environment, "default")

    def test_custom_initialization(self):
        """Test that RedisMemoryConfig can be initialized with custom values."""
        config = RedisMemoryConfig(
            host="redis.example.com",
            port=6380,
            db=1,
            password="secret",
            decode_responses=False,
            environment="production"
        )

        self.assertEqual(config.host, "redis.example.com")
        self.assertEqual(config.port, 6380)
        self.assertEqual(config.db, 1)
        self.assertEqual(config.password, "secret")
        self.assertEqual(config.decode_responses, False)
        self.assertEqual(config.environment, "production")

    def test_to_dict_conversion(self):
        """Test that to_dict converts Redis config to dictionary."""
        config = RedisMemoryConfig(
            host="custom.redis.host",
            port=6380,
            db=2,
            password="testpass",
            decode_responses=False,
            environment="staging"
        )

        config_dict = config.to_dict()

        expected_dict = {
            "host": "custom.redis.host",
            "port": 6380,
            "db": 2,
            "password": "testpass",
            "decode_responses": False,
            "environment": "staging"
        }

        self.assertEqual(config_dict, expected_dict)

    def test_to_dict_with_none_password(self):
        """Test that to_dict handles None password correctly."""
        config = RedisMemoryConfig(password=None)
        config_dict = config.to_dict()

        self.assertIsNone(config_dict["password"])


class TestAgentComponentConfig(unittest.TestCase):
    """Tests for simulation->agent component config projection."""

    def test_from_simulation_config_projects_learning_to_decision(self):
        simulation_config = SimulationConfig()
        simulation_config.agent_behavior.base_consumption_rate = 0.2
        simulation_config.agent_behavior.starvation_threshold = 8
        simulation_config.agent_behavior.offspring_cost = 4.0
        simulation_config.agent_behavior.min_reproduction_resources = 12.0
        simulation_config.agent_behavior.reproduction_chance = 0.75
        simulation_config.agent_behavior.offspring_initial_resources = 6.0
        simulation_config.agent_behavior.starting_health = 90.0
        simulation_config.agent_behavior.base_attack_strength = 3.0
        simulation_config.agent_behavior.base_defense_strength = 2.0
        simulation_config.learning.learning_rate = 0.02
        simulation_config.learning.gamma = 0.9
        simulation_config.learning.epsilon_start = 0.8
        simulation_config.learning.epsilon_min = 0.05
        simulation_config.learning.epsilon_decay = 0.98
        simulation_config.learning.memory_size = 1234
        simulation_config.learning.batch_size = 16
        simulation_config.learning.training_frequency = 3
        simulation_config.learning.dqn_hidden_size = 32
        simulation_config.learning.tau = 0.02

        component_config = AgentComponentConfig.from_simulation_config(simulation_config)
        self.assertEqual(component_config.decision.learning_rate, 0.02)
        self.assertEqual(component_config.decision.gamma, 0.9)
        self.assertEqual(component_config.decision.epsilon_start, 0.8)
        self.assertEqual(component_config.decision.epsilon_min, 0.05)
        self.assertEqual(component_config.decision.epsilon_decay, 0.98)
        self.assertEqual(component_config.decision.memory_size, 1234)
        self.assertEqual(component_config.decision.batch_size, 16)
        self.assertEqual(component_config.decision.rl_train_freq, 3)
        self.assertEqual(component_config.decision.dqn_hidden_size, 32)
        self.assertEqual(component_config.decision.tau, 0.02)
        self.assertEqual(component_config.reproduction.min_reproduction_resources, 12.0)
        self.assertEqual(component_config.reproduction.reproduction_chance, 0.75)

    def test_documented_dqn_defaults_agree_across_config_paths(self):
        """DecisionConfig, LearningConfig, and the YAML projection share one default set."""
        learning = LearningConfig()
        decision = DecisionConfig()
        projected = AgentComponentConfig.from_simulation_config(SimulationConfig()).decision
        factory_default = AgentComponentConfig.default().decision
        chromosome = default_hyperparameter_chromosome()

        self.assertEqual(learning.gamma, 0.95)
        self.assertEqual(learning.memory_size, 2000)
        self.assertEqual(learning.dqn_hidden_size, 24)
        self.assertIs(learning.dqn_spatial_avg_pool, False)
        for source in (learning, decision, projected, factory_default):
            self.assertEqual(source.prior_strength, 0.1)
            self.assertIs(source.explore_by_action_weight, True)
        self.assertEqual(decision.gamma, 0.95)
        self.assertEqual(decision.memory_size, 2000)
        self.assertEqual(decision.rl_buffer_size, 2000)
        self.assertEqual(decision.dqn_hidden_size, 24)
        self.assertIs(decision.dqn_spatial_avg_pool, False)
        self.assertEqual(projected.gamma, 0.95)
        self.assertEqual(projected.memory_size, 2000)
        self.assertEqual(projected.rl_buffer_size, 2000)
        self.assertEqual(projected.dqn_hidden_size, 24)
        self.assertIs(projected.dqn_spatial_avg_pool, False)
        self.assertEqual(factory_default.gamma, 0.95)
        self.assertEqual(factory_default.memory_size, 2000)
        self.assertEqual(factory_default.rl_buffer_size, 2000)
        self.assertEqual(factory_default.dqn_hidden_size, 24)
        self.assertEqual(chromosome.get_value("gamma"), 0.95)
        self.assertEqual(chromosome.get_value("memory_size"), 2000.0)
        self.assertEqual(chromosome.get_value("dqn_hidden_size"), 24.0)
        self.assertEqual(warn_if_dqn_defaults_disagree(), [])
        self.assertEqual(dqn_config_conflicts(learning, decision), [])

        conflicting = DecisionConfig(gamma=0.99, memory_size=10000, dqn_hidden_size=64, rl_buffer_size=10000)
        self.assertTrue(dqn_config_conflicts(learning, conflicting))

        guide = Path(__file__).resolve().parents[2] / "docs/reference/config/configuration_guide.md"
        guide_text = guide.read_text(encoding="utf-8")
        self.assertIn("gamma: 0.95", guide_text)
        self.assertIn("memory_size: 2000", guide_text)
        self.assertIn("dqn_hidden_size: 24", guide_text)
        self.assertIn("dqn_spatial_avg_pool: false", guide_text)
        self.assertIn("prior_strength: 0.1", guide_text)
        self.assertIn("explore_by_action_weight: true", guide_text)

    def test_from_simulation_config_derives_perception_radius_from_observation(self):
        simulation_config = SimulationConfig()
        simulation_config.observation = ObservationConfig(R=9)

        component_config = AgentComponentConfig.from_simulation_config(simulation_config)

        self.assertEqual(component_config.perception.perception_radius, 9)

    def test_from_simulation_config_uses_default_observation_radius_when_unset(self):
        """Without an observation section the environment falls back to ObservationConfig()."""
        component_config = AgentComponentConfig.from_simulation_config(SimulationConfig())

        self.assertEqual(component_config.perception.perception_radius, ObservationConfig().R)


class TestPerformanceConfig(unittest.TestCase):
    """Test cases for PerformanceConfig validation."""

    def test_max_learning_updates_per_step_defaults_to_non_negative(self):
        config = PerformanceConfig()
        self.assertGreaterEqual(config.max_learning_updates_per_step, 0)

    def test_max_learning_updates_per_step_rejects_negative_values(self):
        with self.assertRaises(ValueError):
            PerformanceConfig(max_learning_updates_per_step=-1)


class TestDeviceConfig(unittest.TestCase):
    """Test cases for DeviceConfig fail-fast validation."""

    def test_defaults_to_single_cpu_thread(self):
        config = DeviceConfig()
        self.assertEqual(config.cpu_threads, 1)

    def test_none_cpu_threads_allowed(self):
        config = DeviceConfig(cpu_threads=None)
        self.assertIsNone(config.cpu_threads)

    def test_rejects_zero_cpu_threads_at_load(self):
        with self.assertRaises(ValueError):
            DeviceConfig(cpu_threads=0)

    def test_rejects_negative_cpu_threads_at_load(self):
        with self.assertRaises(ValueError):
            DeviceConfig(cpu_threads=-2)

    def test_rejects_bool_cpu_threads_at_load(self):
        with self.assertRaises(ValueError):
            DeviceConfig(cpu_threads=True)


if __name__ == '__main__':
    unittest.main()
