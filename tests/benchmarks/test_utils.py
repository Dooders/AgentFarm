"""
Unit tests for the benchmarks.utils.config_helper module.

Tests utility functions in the config_helper submodule, including configuration helpers and recommendations.
"""

import unittest
from unittest.mock import patch

from benchmarks.utils.config_helper import (
    configure_for_performance_with_persistence,
    get_recommended_config,
    print_config_recommendations,
)
from farm.config import SimulationConfig

STRAY_FLAT_CONFIG_ATTRS = (
    "width",
    "height",
    "system_agents",
    "independent_agents",
    "control_agents",
    "initial_resources",
    "use_in_memory_db",
    "persist_db_on_completion",
)


def _assert_no_stray_flat_attrs(test_case, config: SimulationConfig) -> None:
    stray = [name for name in STRAY_FLAT_CONFIG_ATTRS if name in config.__dict__]
    test_case.assertEqual(stray, [], f"SimulationConfig grew unused flat attributes: {stray}")


class TestConfigHelper(unittest.TestCase):
    """Test config_helper utility functions."""

    def test_configure_for_performance_with_persistence_new_config(self):
        """Test configure_for_performance_with_persistence with new config."""
        result = configure_for_performance_with_persistence()

        self.assertIsInstance(result, SimulationConfig)
        self.assertTrue(result.database.use_in_memory_db)
        self.assertTrue(result.database.persist_db_on_completion)
        _assert_no_stray_flat_attrs(self, result)

    def test_configure_for_performance_with_persistence_existing_config(self):
        """Test configure_for_performance_with_persistence with existing config."""
        config = SimulationConfig()
        config.database.use_in_memory_db = False
        config.database.persist_db_on_completion = False

        result = configure_for_performance_with_persistence(config)

        self.assertTrue(config.database.use_in_memory_db)
        self.assertTrue(config.database.persist_db_on_completion)
        self.assertIs(result, config)
        _assert_no_stray_flat_attrs(self, config)

    def test_configure_for_performance_with_persistence_preserves_other_settings(self):
        """Test that configure_for_performance_with_persistence preserves other settings."""
        config = SimulationConfig()
        config.environment.width = 200
        config.environment.height = 200
        config.simulation_steps = 1000

        result = configure_for_performance_with_persistence(config)

        self.assertEqual(config.environment.width, 200)
        self.assertEqual(config.environment.height, 200)
        self.assertEqual(config.simulation_steps, 1000)
        self.assertTrue(config.database.use_in_memory_db)
        self.assertTrue(config.database.persist_db_on_completion)
        self.assertIs(result, config)

    def test_get_recommended_config_defaults(self):
        """Test get_recommended_config with default parameters."""
        result = get_recommended_config()

        self.assertEqual(result.environment.width, 100)
        self.assertEqual(result.environment.height, 100)
        self.assertEqual(result.population.system_agents, 10)  # 30 // 3
        self.assertEqual(result.population.independent_agents, 10)  # 30 // 3
        self.assertEqual(result.population.control_agents, 10)  # 30 - 2*(30//3)
        self.assertEqual(result.resources.initial_resources, 20)
        self.assertEqual(result.simulation_steps, 100)
        self.assertTrue(result.database.use_in_memory_db)
        self.assertTrue(result.database.persist_db_on_completion)
        _assert_no_stray_flat_attrs(self, result)

    def test_get_recommended_config_custom_parameters(self):
        """Test get_recommended_config with custom parameters."""
        result = get_recommended_config(num_agents=60, num_steps=200)

        self.assertEqual(result.population.system_agents, 20)  # 60 // 3
        self.assertEqual(result.population.independent_agents, 20)  # 60 // 3
        self.assertEqual(result.population.control_agents, 20)  # 60 - 2*(60//3)
        self.assertEqual(result.simulation_steps, 200)

    def test_get_recommended_config_uneven_agent_distribution(self):
        """Test get_recommended_config with uneven agent distribution."""
        result = get_recommended_config(num_agents=31)

        self.assertEqual(result.population.system_agents, 10)  # 31 // 3
        self.assertEqual(result.population.independent_agents, 10)  # 31 // 3
        self.assertEqual(result.population.control_agents, 11)  # 31 - 2*(31//3)

        total_agents = (
            result.population.system_agents
            + result.population.independent_agents
            + result.population.control_agents
        )
        self.assertEqual(total_agents, 31)

    def test_get_recommended_config_additional_params(self):
        """Test get_recommended_config with additional parameters."""
        additional_params = {
            "width": 150,
            "height": 150,
            "initial_resources": 50,
            "custom_setting": "test_value",
        }

        result = get_recommended_config(additional_params=additional_params)

        self.assertEqual(result.environment.width, 150)
        self.assertEqual(result.environment.height, 150)
        self.assertEqual(result.resources.initial_resources, 50)
        self.assertFalse(hasattr(result, "custom_setting"))
        _assert_no_stray_flat_attrs(self, result)

    def test_get_recommended_config_additional_params_override_defaults(self):
        """Test that additional parameters override defaults."""
        additional_params = {
            "width": 200,
            "height": 200,
            "simulation_steps": 500,
        }

        result = get_recommended_config(additional_params=additional_params)

        self.assertEqual(result.environment.width, 200)
        self.assertEqual(result.environment.height, 200)
        self.assertEqual(result.simulation_steps, 500)

    def test_get_recommended_config_calls_configure_for_performance(self):
        """Test that get_recommended_config calls configure_for_performance_with_persistence."""
        with patch(
            "benchmarks.utils.config_helper.configure_for_performance_with_persistence"
        ) as mock_configure:
            sentinel = SimulationConfig()
            mock_configure.return_value = sentinel

            result = get_recommended_config()

            mock_configure.assert_called_once()
            called_config = mock_configure.call_args[0][0]
            self.assertIsInstance(called_config, SimulationConfig)
            self.assertEqual(result, sentinel)

    @patch("sys.stdout")
    def test_print_config_recommendations(self, mock_stdout):
        """Test print_config_recommendations function."""
        print_config_recommendations()

        self.assertGreater(mock_stdout.write.call_count, 0)

        output = "".join(call[0][0] for call in mock_stdout.write.call_args_list)
        self.assertIn("RECOMMENDED CONFIGURATION", output)
        self.assertIn("config.database.use_in_memory_db = True", output)
        self.assertIn("config.database.persist_db_on_completion = True", output)
        self.assertNotIn("33.6% faster execution", output)
        self.assertIn("configure_for_performance_with_persistence", output)
        self.assertIn("memory_db_baseline.yaml", output)

    def test_configure_for_performance_with_persistence_none_config(self):
        """Test configure_for_performance_with_persistence with None config."""
        result = configure_for_performance_with_persistence(None)

        self.assertIsInstance(result, SimulationConfig)
        self.assertTrue(result.database.use_in_memory_db)
        self.assertTrue(result.database.persist_db_on_completion)
        _assert_no_stray_flat_attrs(self, result)

    def test_get_recommended_config_minimal_agents(self):
        """Test get_recommended_config with minimal number of agents."""
        result = get_recommended_config(num_agents=1)

        self.assertEqual(result.population.system_agents, 0)  # 1 // 3
        self.assertEqual(result.population.independent_agents, 0)  # 1 // 3
        self.assertEqual(result.population.control_agents, 1)  # 1 - 2*(1//3)

        total_agents = (
            result.population.system_agents
            + result.population.independent_agents
            + result.population.control_agents
        )
        self.assertEqual(total_agents, 1)

    def test_get_recommended_config_zero_agents(self):
        """Test get_recommended_config with zero agents."""
        result = get_recommended_config(num_agents=0)

        self.assertEqual(result.population.system_agents, 0)
        self.assertEqual(result.population.independent_agents, 0)
        self.assertEqual(result.population.control_agents, 0)

        total_agents = (
            result.population.system_agents
            + result.population.independent_agents
            + result.population.control_agents
        )
        self.assertEqual(total_agents, 0)


if __name__ == "__main__":
    unittest.main()
