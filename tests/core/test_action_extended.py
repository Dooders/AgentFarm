"""Extended tests for action system covering execution and validation."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from farm.core.action import (
    ActionType,
    calculate_euclidean_distance,
    check_resource_requirement,
    gather_action,
    reproduce_action,
    validate_action_result,
)
from farm.core.agent.config.component_configs import ActionConfig, AgentComponentConfig


class TestActionExtended(unittest.TestCase):
    """Extended tests for action system."""

    def test_calculate_euclidean_distance(self):
        """Test distance calculation."""
        pos1 = (0, 0)
        pos2 = (3, 4)

        distance = calculate_euclidean_distance(pos1, pos2)

        self.assertEqual(distance, 5.0)

    def test_check_resource_requirement(self):
        """Test resource requirement checking."""
        agent = Mock()
        agent.resource_level = 50.0  # Note: uses resource_level, not resources
        agent.agent_id = "test_agent"

        # Sufficient resources
        result = check_resource_requirement(agent, 30.0, "move")
        self.assertTrue(result)

        # Insufficient resources
        result = check_resource_requirement(agent, 100.0, "move")
        self.assertFalse(result)

    def test_validate_action_result(self):
        """Test action result validation."""
        agent = Mock()
        agent.agent_id = "test_agent"
        agent.position = (10.0, 20.0)

        result = {"success": True, "reward": 0.5, "details": {"new_position": (11.0, 21.0)}}
        validated = validate_action_result(agent, "move", result)

        self.assertIn("valid", validated)
        self.assertIn("issues", validated)

    def test_action_type_enum(self):
        """Test ActionType enum."""
        self.assertEqual(ActionType.MOVE, 4)
        self.assertEqual(ActionType.DEFEND, 0)
        self.assertIsInstance(ActionType.MOVE, int)

    def test_gather_action_uses_environment_consume_resource(self):
        """Gathering should use environment consume hook when available."""
        resource = Mock()
        resource.amount = 10.0
        resource.position = (2.0, 2.0)
        resource.is_depleted.return_value = False
        resource.consume.side_effect = AssertionError("Direct resource.consume should not be used")

        environment = Mock()
        environment.consume_resource.return_value = 4.0

        agent = Mock()
        agent.agent_id = "test_agent"
        agent.position = (0.0, 0.0)
        agent.resource_level = 1.0
        agent.total_reward = 0.0
        agent.environment = environment
        agent.config = AgentComponentConfig(
            action=ActionConfig(gathering_range=30, max_gather_amount=5.0),
        )
        agent.spatial_service.get_nearby.return_value = {"resources": [resource]}

        result = gather_action(agent)

        environment.consume_resource.assert_called_once_with(resource, 5.0)
        self.assertTrue(result["success"])
        self.assertEqual(agent.resource_level, 5.0)

    def test_reproduce_action_blocks_when_population_cap_reached(self):
        """Reproduction should be blocked once max_population is reached."""
        agent = Mock()
        agent.agent_id = "test_agent"
        agent.resource_level = 100.0
        agent.generation = 0
        agent.reproduce.return_value = True
        agent.config = SimpleNamespace(
            reproduction=SimpleNamespace(
                min_reproduction_resources=1.0,
                offspring_cost=1.0,
                reproduction_chance=1.0,
            )
        )
        agent.environment = SimpleNamespace(
            alive_agent_objects=[Mock(), Mock()],
            agents=["a", "b"],
            config=SimpleNamespace(
                population=SimpleNamespace(max_population=2),
            ),
        )

        result = reproduce_action(agent)

        self.assertFalse(result["success"])
        self.assertIn("Maximum population reached", result["error"])
        agent.reproduce.assert_not_called()

    def test_reproduce_action_blocks_when_population_cap_is_float(self):
        """A float max_population (e.g. from YAML) must still enforce the cap."""
        agent = Mock()
        agent.agent_id = "test_agent"
        agent.resource_level = 100.0
        agent.generation = 0
        agent.reproduce.return_value = True
        agent.config = SimpleNamespace(
            reproduction=SimpleNamespace(
                min_reproduction_resources=1.0,
                offspring_cost=1.0,
                reproduction_chance=1.0,
            )
        )
        agent.environment = SimpleNamespace(
            alive_agent_objects=[Mock(), Mock()],
            agents=["a", "b"],
            config=SimpleNamespace(
                population=SimpleNamespace(max_population=2.0),
            ),
        )

        result = reproduce_action(agent)

        self.assertFalse(result["success"])
        self.assertIn("Maximum population reached", result["error"])
        agent.reproduce.assert_not_called()

    def test_reproduce_action_uses_component_config_thresholds(self):
        """Reproduction resource checks should use component reproduction config."""
        agent = Mock()
        agent.agent_id = "test_agent"
        agent.resource_level = 11.0
        agent.reproduce.return_value = True
        agent.config = SimpleNamespace(
            reproduction=SimpleNamespace(
                min_reproduction_resources=10.0,
                offspring_cost=2.0,
                reproduction_chance=1.0,
            )
        )
        agent.environment = SimpleNamespace(
            alive_agent_objects=[],
            agents=[],
            config=SimpleNamespace(
                population=SimpleNamespace(max_population=99),
            ),
        )

        result = reproduce_action(agent)

        self.assertFalse(result["success"])
        self.assertIn("Insufficient resources", result["error"])
        self.assertEqual(result["details"]["min_resources"], 10.0)
        self.assertEqual(result["details"]["offspring_cost"], 2.0)
        self.assertEqual(result["details"]["total_required"], 12.0)
        agent.reproduce.assert_not_called()


if __name__ == "__main__":
    unittest.main()
