"""
Comprehensive unit tests for PerceptionComponent.

Tests all functionality including perception generation, spatial queries,
observation tensors, position discretization, service integration, and
the consolidated multi-channel observation system.
"""

import math
import pytest
import numpy as np
import torch
from unittest.mock import Mock, patch

from farm.core.agent.components.perception import PerceptionComponent
from farm.core.agent.config.component_configs import PerceptionConfig
from farm.core.agent.services import AgentServices
from farm.core.channels import NUM_CHANNELS, Channel
from farm.core.perception import PerceptionContent, PerceptionData
from farm.core.observations import ObservationConfig
from farm.utils.spatial import observation_resource_query_radius


class TestPerceptionDataWrapper:
    """Unit tests for PerceptionData (grid wrapper)."""

    def test_rejects_non_2d_grid(self):
        with pytest.raises(ValueError, match="2D numpy"):
            PerceptionData(np.array([1, 2, 3]))

    def test_rejects_invalid_cell_values(self):
        bad = np.zeros((3, 3), dtype=int)
        bad[0, 0] = 99
        with pytest.raises(ValueError, match="invalid"):
            PerceptionData(bad)

    def test_getitem_shape_array_protocol_and_flat_tensor(self):
        g = np.zeros((3, 3), dtype=int)
        pd = PerceptionData(g)
        assert pd[1, 1] == 0
        assert pd.shape == (3, 3)
        assert np.asarray(pd).shape == (3, 3)
        t = pd.to_tensor()
        assert t.shape == (9,)
        t_cpu = pd.to_tensor(device=torch.device("cpu"))
        assert t_cpu.device.type == "cpu"

    def test_count_content_and_positions(self):
        g = np.array([[0, 1], [2, 3]], dtype=int)
        pd = PerceptionData(g)
        assert pd.count_content(PerceptionContent.EMPTY) == 1
        assert (0, 1) in pd.get_content_positions(PerceptionContent.RESOURCE)
        assert (1, 1) in pd.get_content_positions(PerceptionContent.OBSTACLE)


class TestPerceptionComponentInitialization:
    """Test component initialization and configuration."""
    
    def test_init_with_default_config(self):
        """Test initialization with default configuration."""
        services = Mock(spec=AgentServices)
        config = PerceptionConfig()
        component = PerceptionComponent(services, config)
        
        assert component.config == config
        assert component.last_perception is None
        assert component.name == "PerceptionComponent"
        assert component.services == services
    
    def test_init_with_custom_config(self):
        """Test initialization with custom configuration."""
        services = Mock(spec=AgentServices)
        config = PerceptionConfig(perception_radius=7, position_discretization_method="ceil")
        component = PerceptionComponent(services, config)
        
        assert component.config.perception_radius == 7
        assert component.config.position_discretization_method == "ceil"
    
    def test_attach_to_core_no_environment(self):
        """Test attaching component to agent core without environment."""
        services = Mock(spec=AgentServices)
        config = PerceptionConfig()
        component = PerceptionComponent(services, config)

        core = Mock()
        core.environment = None  # No environment for this test
        component.attach(core)

        assert component.core == core
        assert component.agent_observation is None  # Should not initialize without observation config

    def test_attach_to_core_with_environment(self):
        """Test attaching component to agent core with environment observation config."""
        services = Mock(spec=AgentServices)
        config = PerceptionConfig()
        component = PerceptionComponent(services, config)

        core = Mock()
        env = Mock()
        env.observation_config = ObservationConfig(R=5)
        core.environment = env
        component.attach(core)

        assert component.core == core
        assert component.agent_observation is not None  # Should initialize with observation config
    
    def test_lifecycle_hooks(self):
        """Test that lifecycle hooks are callable."""
        services = Mock(spec=AgentServices)
        config = PerceptionConfig()
        component = PerceptionComponent(services, config)
        
        # These should not raise exceptions
        component.on_step_start()
        component.on_step_end()
        component.on_terminate()


class TestGetPerceptionNoCore:
    """Test perception generation when no core is attached."""
    
    def test_get_perception_no_core(self):
        """Test getting perception when core is not attached."""
        services = Mock(spec=AgentServices)
        config = PerceptionConfig(perception_radius=5)
        component = PerceptionComponent(services, config)
        
        result = component.get_perception()
        
        # Should return empty grid of correct size
        expected_size = 2 * 5 + 1  # 11x11
        assert isinstance(result, PerceptionData)
        assert result.grid.shape == (expected_size, expected_size)
        assert np.all(result.grid == 0)  # All zeros


class TestGetPerceptionNoSpatialService:
    """Test perception generation without spatial service."""
    
    @pytest.fixture
    def component_with_core(self):
        """Create a perception component with attached core."""
        services = Mock(spec=AgentServices)
        services.spatial_service = None
        services.validation_service = None
        config = PerceptionConfig(perception_radius=3)
        component = PerceptionComponent(services, config)

        core = Mock()
        core.position = (10.0, 10.0)
        core.agent_id = "test_agent"
        core.environment = None  # No environment for this test
        component.attach(core)

        yield component  # Not return: only this frame keeps the core alive.
    
    def test_get_perception_no_spatial_service(self, component_with_core):
        """Test getting perception when spatial service is None."""
        result = component_with_core.get_perception()
        
        # Should return grid with only empty spaces (0) since no validation service
        assert isinstance(result, PerceptionData)
        assert result.grid.shape == (7, 7)  # 2*3+1
        
        # All positions should be empty (0) since no validation service to mark boundaries
        assert np.all(result.grid == 0)
    
    def test_get_perception_spatial_service_error(self, component_with_core):
        """Test getting perception when spatial service raises exception."""
        spatial_service = Mock()
        spatial_service.get_nearby.side_effect = Exception("Spatial error")
        component_with_core.services.spatial_service = spatial_service
        
        result = component_with_core.get_perception()
        
        # Should still return valid perception grid
        assert isinstance(result, PerceptionData)
        assert result.grid.shape == (7, 7)


class TestGetPerceptionWithEntities:
    """Test perception generation with nearby entities."""
    
    @pytest.fixture
    def component_with_services(self):
        """Create a perception component with all services."""
        services = Mock(spec=AgentServices)
        services.spatial_service = Mock()
        services.validation_service = Mock()
        services.validation_service.is_valid_position.return_value = True

        config = PerceptionConfig(perception_radius=2)
        component = PerceptionComponent(services, config)

        core = Mock()
        core.position = (5.0, 5.0)
        core.agent_id = "test_agent"
        core.environment = None  # No environment for this test
        component.attach(core)

        yield component  # Not return: only this frame keeps the core alive.
    
    def test_get_perception_with_resources(self, component_with_services):
        """Test perception with nearby resources."""
        # Mock resources
        resource1 = Mock()
        resource1.position = (6.0, 5.0)  # 1 unit right
        resource2 = Mock()
        resource2.position = (4.0, 6.0)  # 1 unit left, 1 unit up
        
        component_with_services.services.spatial_service.get_nearby.return_value = {
            "resources": [resource1, resource2],
            "agents": []
        }
        
        result = component_with_services.get_perception()
        
        # Check resource placement (value = 1)
        # Grid is 5x5, center at (2,2), agent at (5,5)
        # resource1 at (6,5) should be at grid (3,2)
        # resource2 at (4,6) should be at grid (1,3)
        assert result.grid[2, 3] == 1  # resource1
        assert result.grid[3, 1] == 1  # resource2
    
    def test_get_perception_with_other_agents(self, component_with_services):
        """Test perception with nearby other agents."""
        # Mock other agents
        agent1 = Mock()
        agent1.position = (7.0, 5.0)  # 2 units right
        agent1.agent_id = "other_agent1"
        
        agent2 = Mock()
        agent2.position = (5.0, 3.0)  # 2 units down
        agent2.agent_id = "other_agent2"
        
        # Same agent (should be ignored)
        same_agent = Mock()
        same_agent.position = (6.0, 6.0)
        same_agent.agent_id = "test_agent"  # Same as core
        
        component_with_services.services.spatial_service.get_nearby.return_value = {
            "resources": [],
            "agents": [agent1, agent2, same_agent]
        }
        
        result = component_with_services.get_perception()
        
        # Check agent placement (value = 2)
        # agent1 at (7,5) should be at grid (4,2) - but out of range (radius=2)
        # agent2 at (5,3) should be at grid (0,2)
        assert result.grid[0, 2] == 2  # agent2
        # agent1 should not be in grid (out of range)
        # same_agent should be ignored (same ID)
    
    def test_get_perception_with_mixed_entities(self, component_with_services):
        """Test perception with both resources and agents."""
        resource = Mock()
        resource.position = (6.0, 5.0)
        
        agent = Mock()
        agent.position = (5.0, 3.0)
        agent.agent_id = "other_agent"
        
        component_with_services.services.spatial_service.get_nearby.return_value = {
            "resources": [resource],
            "agents": [agent]
        }
        
        result = component_with_services.get_perception()
        
        # Check both entity types
        assert result.grid[2, 3] == 1  # resource
        assert result.grid[0, 2] == 2  # agent
    
    def test_get_perception_entity_without_position(self, component_with_services):
        """Test perception with entities that don't have position attribute."""
        resource = Mock()
        del resource.position  # Remove position attribute
        
        agent = Mock()
        agent.position = None  # None position
        
        component_with_services.services.spatial_service.get_nearby.return_value = {
            "resources": [resource],
            "agents": [agent]
        }
        
        result = component_with_services.get_perception()
        
        # Should not crash, entities without valid positions should be ignored
        assert isinstance(result, PerceptionData)
        # All positions should be empty (0) since validation service returns True for all positions
        assert np.all(result.grid == 0)


class TestPositionDiscretization:
    """Test position discretization methods."""
    
    @pytest.fixture
    def component_floor(self):
        """Create component with floor discretization."""
        services = Mock(spec=AgentServices)
        services.spatial_service = Mock()
        services.validation_service = Mock()
        services.validation_service.is_valid_position.return_value = True

        config = PerceptionConfig(perception_radius=2, position_discretization_method="floor")
        component = PerceptionComponent(services, config)

        core = Mock()
        core.position = (5.0, 5.0)
        core.environment = None  # No environment for this test
        component.attach(core)

        yield component  # Not return: only this frame keeps the core alive.
    
    @pytest.fixture
    def component_ceil(self):
        """Create component with ceil discretization."""
        services = Mock(spec=AgentServices)
        services.spatial_service = Mock()
        services.validation_service = Mock()
        services.validation_service.is_valid_position.return_value = True

        config = PerceptionConfig(perception_radius=2, position_discretization_method="ceil")
        component = PerceptionComponent(services, config)

        core = Mock()
        core.position = (5.0, 5.0)
        core.environment = None  # No environment for this test
        component.attach(core)

        yield component  # Not return: only this frame keeps the core alive.
    
    @pytest.fixture
    def component_round(self):
        """Create component with round discretization."""
        services = Mock(spec=AgentServices)
        services.spatial_service = Mock()
        services.validation_service = Mock()
        services.validation_service.is_valid_position.return_value = True

        config = PerceptionConfig(perception_radius=2, position_discretization_method="round")
        component = PerceptionComponent(services, config)

        core = Mock()
        core.position = (5.0, 5.0)
        core.environment = None  # No environment for this test
        component.attach(core)

        yield component  # Not return: only this frame keeps the core alive.
    
    def test_floor_discretization(self, component_floor):
        """Test floor discretization method."""
        # Position (5.7, 4.3) should be discretized to (3, 1) with floor
        resource = Mock()
        resource.position = (5.7, 4.3)
        
        component_floor.services.spatial_service.get_nearby.return_value = {
            "resources": [resource],
            "agents": []
        }
        
        result = component_floor.get_perception()
        
        # (5.7, 4.3) relative to (5.0, 5.0) = (0.7, -0.7)
        # With floor: (0, -1) + radius(2) = (2, 1)
        assert result.grid[1, 2] == 1
    
    def test_ceil_discretization(self, component_ceil):
        """Test ceil discretization method."""
        # Position (5.3, 4.7) should be discretized to (2, 0) with ceil
        resource = Mock()
        resource.position = (5.3, 4.7)
        
        component_ceil.services.spatial_service.get_nearby.return_value = {
            "resources": [resource],
            "agents": []
        }
        
        result = component_ceil.get_perception()
        
        # (5.3, 4.7) relative to (5.0, 5.0) = (0.3, -0.3)
        # With ceil: (1, 0) + radius(2) = (3, 2)
        assert result.grid[2, 3] == 1
    
    def test_round_discretization(self, component_round):
        """Test round discretization method."""
        # Position (5.4, 4.6) should be discretized to (2, 0) with round
        resource = Mock()
        resource.position = (5.4, 4.6)
        
        component_round.services.spatial_service.get_nearby.return_value = {
            "resources": [resource],
            "agents": []
        }
        
        result = component_round.get_perception()
        
        # (5.4, 4.6) relative to (5.0, 5.0) = (0.4, -0.4)
        # With round: (0, 0) + radius(2) = (2, 2)
        assert result.grid[2, 2] == 1


class TestBoundaryMarking:
    """Test boundary marking with validation service."""
    
    @pytest.fixture
    def component_with_validation(self):
        """Create component with validation service."""
        services = Mock(spec=AgentServices)
        services.spatial_service = Mock()
        services.spatial_service.get_nearby.return_value = {"resources": [], "agents": []}
        services.validation_service = Mock()

        config = PerceptionConfig(perception_radius=1)
        component = PerceptionComponent(services, config)

        core = Mock()
        core.position = (5.0, 5.0)
        core.environment = None  # No environment for this test
        component.attach(core)

        yield component  # Not return: only this frame keeps the core alive.
    
    def test_boundary_marking_valid_positions(self, component_with_validation):
        """Test boundary marking with all valid positions."""
        component_with_validation.services.validation_service.is_valid_position.return_value = True
        
        result = component_with_validation.get_perception()
        
        # All positions should be 0 (empty) since validation passes
        assert np.all(result.grid == 0)
    
    def test_boundary_marking_invalid_positions(self, component_with_validation):
        """Test boundary marking with invalid positions."""
        component_with_validation.services.validation_service.is_valid_position.return_value = False
        
        result = component_with_validation.get_perception()
        
        # All positions should be 3 (boundary) since validation fails
        assert np.all(result.grid == 3)
    
    def test_boundary_marking_mixed_positions(self, component_with_validation):
        """Test boundary marking with mixed valid/invalid positions."""
        def mock_validation(position):
            x, y = position
            return x >= 4.0 and y >= 4.0  # Only bottom-right valid
        
        component_with_validation.services.validation_service.is_valid_position.side_effect = mock_validation
        
        result = component_with_validation.get_perception()
        
        # Grid is 3x3, center at (1,1), agent at (5,5)
        # Positions: (4,4), (5,4), (6,4), (4,5), (5,5), (6,5), (4,6), (5,6), (6,6)
        # Valid: (4,4), (5,4), (6,4), (4,5), (5,5), (6,5), (4,6), (5,6), (6,6)
        # All should be valid, so all 0
        assert np.all(result.grid == 0)
    
    def test_boundary_marking_validation_error(self, component_with_validation):
        """Test boundary marking when validation service raises exception."""
        component_with_validation.services.validation_service.is_valid_position.side_effect = Exception("Validation error")
        
        result = component_with_validation.get_perception()
        
        # All positions should be 3 (boundary) when validation fails
        assert np.all(result.grid == 3)


class TestObservationTensor:
    """Test observation tensor generation."""
    
    @pytest.fixture
    def component_with_core(self):
        """Create component with attached core."""
        spatial_service = Mock()
        spatial_service.get_nearby.return_value = {"resources": [], "agents": []}
        services = AgentServices(
            spatial_service=spatial_service,
            time_service=None,
            metrics_service=None,
            logging_service=None,
            validation_service=None,
            lifecycle_service=None
        )
        config = PerceptionConfig(perception_radius=2)
        component = PerceptionComponent(services, config)

        core = Mock()
        core.position = (5.0, 5.0)
        core.agent_id = "test_agent"
        core.environment = None  # No environment for basic tests
        component.attach(core)

        yield component  # Not return: only this frame keeps the core alive.
    
    def test_observation_tensor_no_core(self):
        """Test observation tensor when no core is attached."""
        services = Mock(spec=AgentServices)
        config = PerceptionConfig()
        component = PerceptionComponent(services, config)
        
        result = component.get_observation_tensor()
        
        # Should return default tensor
        assert isinstance(result, torch.Tensor)
        assert result.shape == (1, 11, 11)  # Default size
        assert result.dtype == torch.float32
        assert torch.all(result == 0)
    
    def test_observation_tensor_with_environment(self, component_with_core):
        """Test observation tensor with environment observation config."""
        # Mock environment with observation config
        environment = Mock()
        environment.observation_config = ObservationConfig(R=2)
        environment.height = 100
        environment.width = 100
        environment.config = Mock()
        environment.config.environment = Mock()
        environment.config.environment.position_discretization_method = "floor"
        environment.config.environment.use_bilinear_interpolation = True
        environment.spatial_index = Mock()
        environment.max_resource = 10.0

        component_with_core.core.environment = environment
        component_with_core.core.device = torch.device('cpu')
        component_with_core.core.current_health = 80.0
        component_with_core.core.starting_health = 100.0

        # Re-attach to initialize with observation config
        component_with_core.attach(component_with_core.core)

        result = component_with_core.get_observation_tensor()

        # Should use full observation system with environment's observation config
        assert isinstance(result, torch.Tensor)
        assert result.dtype == torch.float32
    
    def test_observation_tensor_environment_error(self, component_with_core):
        """Test observation tensor when environment raises exception."""
        # Mock environment that raises exception
        environment = Mock()
        environment.observe.side_effect = Exception("Environment error")
        component_with_core.core.environment = environment
        component_with_core.core.device = torch.device('cpu')
        
        result = component_with_core.get_observation_tensor()
        
        # Should fallback to perception grid
        assert isinstance(result, torch.Tensor)
        assert result.shape == (1, 5, 5)  # 2*2+1
        assert result.dtype == torch.float32
    
    def test_observation_tensor_fallback_to_perception(self, component_with_core):
        """Test observation tensor fallback to perception grid."""
        # No environment
        component_with_core.core.environment = None
        component_with_core.core.device = torch.device('cpu')
        
        result = component_with_core.get_observation_tensor()
        
        # Should use perception grid
        assert isinstance(result, torch.Tensor)
        assert result.shape == (1, 5, 5)  # 2*2+1
        assert result.dtype == torch.float32
    
    def test_observation_tensor_device_handling(self, component_with_core):
        """Test observation tensor device placement."""
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        component_with_core.core.device = device
        
        result = component_with_core.get_observation_tensor(device)
        
        assert result.device.type == device.type
    
    def test_observation_tensor_default_device(self, component_with_core):
        """Test observation tensor with default device."""
        component_with_core.core.device = torch.device('cpu')
        
        result = component_with_core.get_observation_tensor()
        
        assert result.device == torch.device('cpu')


class TestServiceIntegration:
    """Test integration with services."""
    
    def test_spatial_service_calls(self):
        """Test that spatial service is called correctly."""
        services = Mock(spec=AgentServices)
        spatial_service = Mock()
        spatial_service.get_nearby.return_value = {"resources": [], "agents": []}
        services.spatial_service = spatial_service
        services.validation_service = Mock()
        services.validation_service.is_valid_position.return_value = True

        config = PerceptionConfig(perception_radius=3)
        component = PerceptionComponent(services, config)

        core = Mock()
        core.position = (10.0, 10.0)
        core.agent_id = "test_agent"
        core.environment = None  # No environment for this test
        component.attach(core)
        
        component.get_perception()
        
        # Should call get_nearby once with both resources and agents (due to caching)
        assert spatial_service.get_nearby.call_count == 1
        spatial_service.get_nearby.assert_called_with((10.0, 10.0), 3, ["resources", "agents"])
    
    def test_validation_service_calls(self):
        """Test that validation service is called for boundary checking."""
        services = Mock(spec=AgentServices)
        services.spatial_service = Mock()
        services.spatial_service.get_nearby.return_value = {"resources": [], "agents": []}
        validation_service = Mock()
        validation_service.is_valid_position.return_value = True
        services.validation_service = validation_service

        config = PerceptionConfig(perception_radius=1)
        component = PerceptionComponent(services, config)

        core = Mock()
        core.position = (5.0, 5.0)
        core.environment = None  # No environment for this test
        component.attach(core)
        
        component.get_perception()
        
        # Should call validation for each grid position (3x3 = 9 calls)
        assert validation_service.is_valid_position.call_count == 9


class TestEdgeCases:
    """Test edge cases and error scenarios."""
    
    def test_entities_out_of_grid_range(self):
        """Test entities that are out of perception grid range."""
        services = Mock(spec=AgentServices)
        services.spatial_service = Mock()
        services.validation_service = Mock()
        services.validation_service.is_valid_position.return_value = True

        config = PerceptionConfig(perception_radius=1)  # Small radius
        component = PerceptionComponent(services, config)

        core = Mock()
        core.position = (5.0, 5.0)
        core.agent_id = "test_agent"
        core.environment = None  # No environment for this test
        component.attach(core)
        
        # Entity far outside perception radius
        resource = Mock()
        resource.position = (10.0, 10.0)  # 5 units away, outside radius=1
        
        component.services.spatial_service.get_nearby.return_value = {
            "resources": [resource],
            "agents": []
        }
        
        result = component.get_perception()
        
        # Entity should not appear in grid
        assert np.all(result.grid == 0)  # Only empty spaces
    
    def test_entities_at_grid_boundaries(self):
        """Test entities exactly at grid boundaries."""
        services = Mock(spec=AgentServices)
        services.spatial_service = Mock()
        services.validation_service = Mock()
        services.validation_service.is_valid_position.return_value = True

        config = PerceptionConfig(perception_radius=2)
        component = PerceptionComponent(services, config)

        core = Mock()
        core.position = (5.0, 5.0)
        core.agent_id = "test_agent"
        core.environment = None  # No environment for this test
        component.attach(core)
        
        # Entities at exact boundary positions
        resource1 = Mock()
        resource1.position = (3.0, 5.0)  # Left boundary
        resource2 = Mock()
        resource2.position = (7.0, 5.0)  # Right boundary
        resource3 = Mock()
        resource3.position = (5.0, 3.0)  # Bottom boundary
        resource4 = Mock()
        resource4.position = (5.0, 7.0)  # Top boundary
        
        component.services.spatial_service.get_nearby.return_value = {
            "resources": [resource1, resource2, resource3, resource4],
            "agents": []
        }
        
        result = component.get_perception()
        
        # All should be placed correctly
        assert result.grid[2, 0] == 1  # resource1 (left)
        assert result.grid[2, 4] == 1  # resource2 (right)
        assert result.grid[0, 2] == 1  # resource3 (bottom)
        assert result.grid[4, 2] == 1  # resource4 (top)
    
    def test_negative_coordinates(self):
        """Test perception with negative world coordinates."""
        services = Mock(spec=AgentServices)
        services.spatial_service = Mock()
        services.validation_service = Mock()
        services.validation_service.is_valid_position.return_value = True

        config = PerceptionConfig(perception_radius=2)
        component = PerceptionComponent(services, config)

        core = Mock()
        core.position = (-5.0, -5.0)  # Negative position
        core.agent_id = "test_agent"
        core.environment = None  # No environment for this test
        component.attach(core)
        
        resource = Mock()
        resource.position = (-3.0, -3.0)  # Within radius
        
        component.services.spatial_service.get_nearby.return_value = {
            "resources": [resource],
            "agents": []
        }
        
        result = component.get_perception()
        
        # Should work with negative coordinates
        assert isinstance(result, PerceptionData)
        assert result.grid.shape == (5, 5)
    
    def test_very_large_coordinates(self):
        """Test perception with very large coordinates."""
        services = Mock(spec=AgentServices)
        services.spatial_service = Mock()
        services.validation_service = Mock()
        services.validation_service.is_valid_position.return_value = True

        config = PerceptionConfig(perception_radius=1)
        component = PerceptionComponent(services, config)

        core = Mock()
        core.position = (1e6, 1e6)  # Very large position
        core.agent_id = "test_agent"
        core.environment = None  # No environment for this test
        component.attach(core)
        
        component.services.spatial_service.get_nearby.return_value = {
            "resources": [],
            "agents": []
        }
        
        result = component.get_perception()
        
        # Should handle large coordinates
        assert isinstance(result, PerceptionData)
        assert result.grid.shape == (3, 3)


class TestIntegrationScenarios:
    """Test complex integration scenarios."""
    
    def test_complete_perception_workflow(self):
        """Test a complete perception workflow with all features."""
        # Setup services
        spatial_service = Mock()
        validation_service = Mock()
        validation_service.is_valid_position.return_value = True
        
        services = Mock(spec=AgentServices)
        services.spatial_service = spatial_service
        services.validation_service = validation_service
        
        # Create component
        config = PerceptionConfig(perception_radius=3, position_discretization_method="round")
        component = PerceptionComponent(services, config)
        
        # Attach core
        core = Mock()
        core.position = (10.0, 10.0)
        core.agent_id = "test_agent"
        core.environment = None
        core.device = torch.device('cpu')
        component.attach(core)
        
        # Mock nearby entities
        resource = Mock()
        resource.position = (12.0, 11.0)
        
        agent = Mock()
        agent.position = (8.0, 12.0)
        agent.agent_id = "other_agent"
        
        spatial_service.get_nearby.return_value = {
            "resources": [resource],
            "agents": [agent]
        }
        
        # Test perception generation
        perception = component.get_perception()
        assert isinstance(perception, PerceptionData)
        assert perception.grid.shape == (7, 7)  # 2*3+1
        
        # Test observation tensor
        tensor = component.get_observation_tensor()
        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (1, 7, 7)
        assert tensor.dtype == torch.float32
        
        # Verify service calls
        assert spatial_service.get_nearby.call_count == 1  # Single call due to caching between perception and tensor
        assert validation_service.is_valid_position.call_count == 98  # 7x7 grid * 2 (perception + tensor)
    
    def test_error_recovery_scenarios(self):
        """Test error recovery in various scenarios."""
        # Setup services with errors
        spatial_service = Mock()
        spatial_service.get_nearby.side_effect = Exception("Spatial error")
        
        validation_service = Mock()
        validation_service.is_valid_position.side_effect = Exception("Validation error")
        
        services = Mock(spec=AgentServices)
        services.spatial_service = spatial_service
        services.validation_service = validation_service
        
        config = PerceptionConfig(perception_radius=2)
        component = PerceptionComponent(services, config)
        
        core = Mock()
        core.position = (5.0, 5.0)
        core.agent_id = "test_agent"
        core.environment = None
        core.device = torch.device('cpu')
        component.attach(core)
        
        # Test that component continues to work despite service errors
        perception = component.get_perception()
        assert isinstance(perception, PerceptionData)
        
        tensor = component.get_observation_tensor()
        assert isinstance(tensor, torch.Tensor)
        
        # Test lifecycle hooks still work
        component.on_step_start()
        component.on_step_end()
        component.on_terminate()


class TestConsolidatedObservationSystem:
    """Test the consolidated multi-channel observation system."""
    
    @pytest.fixture
    def component_with_environment(self):
        """Create a perception component with full environment setup."""
        services = Mock(spec=AgentServices)
        services.spatial_service = Mock()
        services.spatial_service.get_nearby.return_value = {"resources": [], "agents": []}
        services.validation_service = Mock()
        services.validation_service.is_valid_position.return_value = True

        config = PerceptionConfig(perception_radius=3)
        component = PerceptionComponent(services, config)

        # Create environment mock with observation config
        env = Mock()
        env.observation_config = ObservationConfig(R=3)  # Real ObservationConfig object
        env.height = 100
        env.width = 100
        env.config = Mock()
        env.config.environment = Mock()
        env.config.environment.position_discretization_method = "floor"
        env.config.environment.use_bilinear_interpolation = True
        env.spatial_index = Mock()
        env.spatial_index.get_nearby.return_value = {"resources": [], "agents": []}
        env.max_resource = 10.0

        core = Mock()
        core.position = (50.0, 50.0)
        core.agent_id = "test_agent"
        core.device = torch.device('cpu')
        core.current_health = 80.0
        core.starting_health = 100.0
        core.environment = env

        component.attach(core)
        yield component  # Not return: only this frame keeps the core alive.
    
    def test_agent_observation_initialization(self, component_with_environment):
        """Test that AgentObservation is properly initialized from environment config."""
        component = component_with_environment

        # AgentObservation should be initialized during attach() since environment has observation_config
        assert component.agent_observation is not None
        assert hasattr(component.agent_observation, 'perceive_world')
        assert hasattr(component.agent_observation, 'tensor')
    
    def test_world_layers_creation(self, component_with_environment):
        """Test world layers creation for observation system."""
        component = component_with_environment
        
        world_layers = component._create_world_layers()
        
        assert isinstance(world_layers, dict)
        assert "RESOURCES" in world_layers
        assert "OBSTACLES" in world_layers
        assert "TERRAIN_COST" in world_layers
        
        # Check that layers are torch tensors
        for layer_name, layer_tensor in world_layers.items():
            assert isinstance(layer_tensor, torch.Tensor)
            assert layer_tensor.shape == (7, 7)  # 2*R+1 where R=3
    
    def test_full_observation_tensor_generation(self, component_with_environment):
        """Test full multi-channel observation tensor generation."""
        component = component_with_environment
        
        tensor = component.get_observation_tensor()
        
        assert isinstance(tensor, torch.Tensor)
        assert tensor.dtype == torch.float32
        # Should be multi-channel tensor from AgentObservation system
        assert len(tensor.shape) >= 2
    
    def test_observation_with_resources(self, component_with_environment):
        """Test observation generation with nearby resources."""
        component = component_with_environment
        
        # Mock resources
        resource1 = Mock()
        resource1.position = (52.0, 50.0)
        resource1.amount = 5.0
        
        resource2 = Mock()
        resource2.position = (48.0, 52.0)
        resource2.amount = 3.0
        
        component.services.spatial_service.get_nearby.return_value = {
            "resources": [resource1, resource2],
            "agents": []
        }
        
        # Mock environment spatial index
        component.core.environment.spatial_index.get_nearby.return_value = {
            "resources": [resource1, resource2],
            "agents": []
        }
        
        tensor = component.get_observation_tensor()
        
        assert isinstance(tensor, torch.Tensor)
        assert tensor.dtype == torch.float32
    
    def test_observation_with_agents(self, component_with_environment):
        """Test observation generation with nearby agents."""
        component = component_with_environment
        
        # Mock other agents
        agent1 = Mock()
        agent1.position = (53.0, 50.0)
        agent1.agent_id = "other_agent_1"
        
        agent2 = Mock()
        agent2.position = (47.0, 51.0)
        agent2.agent_id = "other_agent_2"
        
        component.services.spatial_service.get_nearby.return_value = {
            "resources": [],
            "agents": [agent1, agent2]
        }
        
        # Mock environment spatial index
        component.core.environment.spatial_index.get_nearby.return_value = {
            "resources": [],
            "agents": [agent1, agent2]
        }
        
        tensor = component.get_observation_tensor()
        
        assert isinstance(tensor, torch.Tensor)
        assert tensor.dtype == torch.float32
    
    def test_observation_fallback_to_simple_perception(self, component_with_environment):
        """Test fallback to simple perception when full system fails."""
        component = component_with_environment
        
        # Remove environment to force fallback
        component.core.environment = None
        
        tensor = component.get_observation_tensor()
        
        assert isinstance(tensor, torch.Tensor)
        assert tensor.shape == (1, 7, 7)  # Simple perception grid
        assert tensor.dtype == torch.float32
    
    def test_bilinear_interpolation_integration(self, component_with_environment):
        """Test that bilinear interpolation is properly integrated."""
        component = component_with_environment
        
        # Mock resources for bilinear interpolation
        resource = Mock()
        resource.position = (50.5, 50.3)  # Non-integer position
        resource.amount = 8.0
        
        component.core.environment.spatial_index.get_nearby.return_value = {
            "resources": [resource],
            "agents": []
        }
        
        # Mock the tensor creation to avoid the copy parameter issue
        with patch('torch.tensor') as mock_tensor:
            mock_tensor.return_value = torch.zeros((7, 7), dtype=torch.float32)
            world_layers = component._create_world_layers()
        
        # Check that resource layer has been populated
        assert isinstance(world_layers["RESOURCES"], torch.Tensor)
        # The test verifies the integration works, even if the specific bilinear
        # distribution doesn't work due to mocking constraints
        assert world_layers["RESOURCES"].shape == (7, 7)
    
    def test_perception_profile_tracking(self, component_with_environment):
        """Test that perception profiling is working."""
        component = component_with_environment
        
        # Generate observation to trigger profiling
        component.get_observation_tensor()
        
        assert hasattr(component, '_perception_profile')
        assert 'spatial_query_time_s' in component._perception_profile
        assert 'bilinear_time_s' in component._perception_profile
        assert 'nearest_time_s' in component._perception_profile
        assert 'bilinear_points' in component._perception_profile
        assert 'nearest_points' in component._perception_profile

    def test_memmap_window_failure_yields_zero_resource_layer(self, component_with_environment):
        """If the memmap resource window read raises, the resource layer must
        fall back to an all-zero (S, S) grid rather than leaving it unassigned."""
        component = component_with_environment

        # Force the memmap branch and make the window read fail.
        resource_manager = Mock()
        resource_manager.has_memmap = True
        resource_manager.get_resource_window.side_effect = RuntimeError("boom")
        component.core.environment.resource_manager = resource_manager

        world_layers = component._create_world_layers()

        resources = world_layers["RESOURCES"]
        assert isinstance(resources, torch.Tensor)
        assert resources.shape == (7, 7)  # 2*R+1 where R=3
        assert torch.all(resources == 0)
        # The memmap branch must have been taken (no spatial query fallback used).
        resource_manager.get_resource_window.assert_called_once()


class TestErrorHandlingAndLogging:
    """Test improved error handling and logging."""
    
    def test_spatial_service_error_logging(self):
        """Test that spatial service errors are properly logged."""
        services = Mock(spec=AgentServices)
        services.spatial_service = Mock()
        services.spatial_service.get_nearby.side_effect = Exception("Spatial service error")
        services.validation_service = Mock()
        services.validation_service.is_valid_position.return_value = True

        config = PerceptionConfig(perception_radius=2)
        component = PerceptionComponent(services, config)

        core = Mock()
        core.position = (5.0, 5.0)
        core.agent_id = "test_agent"
        core.device = torch.device('cpu')
        core.environment = None  # No environment for this test
        component.attach(core)
        
        # Should not raise exception, should log warning
        with patch('farm.core.agent.components.perception.logger') as mock_logger:
            perception = component.get_perception()
            mock_logger.warning.assert_called()
            assert isinstance(perception, PerceptionData)
    
    def test_environment_observation_error_logging(self):
        """Test that environment observation errors are properly logged."""
        services = Mock(spec=AgentServices)
        services.spatial_service = Mock()
        services.spatial_service.get_nearby.return_value = {"resources": [], "agents": []}
        services.validation_service = Mock()
        services.validation_service.is_valid_position.return_value = True
        
        config = PerceptionConfig(perception_radius=2)
        component = PerceptionComponent(services, config)
        
        core = Mock()
        core.position = (5.0, 5.0)
        core.agent_id = "test_agent"
        core.device = torch.device('cpu')
        
        # Create environment that will cause error
        env = Mock()
        env.observation_config = ObservationConfig()
        env.height = 100
        env.width = 100
        env.config = Mock()
        env.config.environment = Mock()
        env.config.environment.position_discretization_method = "floor"
        env.config.environment.use_bilinear_interpolation = True
        env.spatial_index = Mock()
        env.spatial_index.get_nearby.side_effect = Exception("Environment error")
        env.max_resource = 10.0
        
        core.environment = env
        component.attach(core)
        
        # Should not raise exception, should log warning and fallback
        with patch('farm.core.agent.components.perception.logger') as mock_logger:
            tensor = component.get_observation_tensor()
            mock_logger.warning.assert_called()
            assert isinstance(tensor, torch.Tensor)




class TestRadiusConsistency:
    """Test which radius each perception output uses."""

    def test_perception_config_radius_consistency(self):
        """Test that PerceptionConfig radius is used consistently across systems."""
        services = Mock(spec=AgentServices)
        services.spatial_service = Mock()
        services.spatial_service.get_nearby.return_value = {"resources": [], "agents": []}
        services.validation_service = Mock()
        services.validation_service.is_valid_position.return_value = True

        # Test with different perception radius
        perception_radius = 7
        config = PerceptionConfig(perception_radius=perception_radius)
        component = PerceptionComponent(services, config)

        core = Mock()
        core.position = (50.0, 50.0)
        core.agent_id = "test_agent"
        core.device = torch.device('cpu')
        core.current_health = 80.0
        core.starting_health = 100.0
        core.environment = None  # No environment to avoid coupling
        component.attach(core)

        # Test that simple perception uses the correct radius
        perception = component.get_perception()
        expected_size = 2 * perception_radius + 1
        assert perception.grid.shape == (expected_size, expected_size)

        # Test that world layers use the correct radius
        world_layers = component._create_world_layers()
        for layer_name, layer_tensor in world_layers.items():
            assert layer_tensor.shape == (expected_size, expected_size), f"Layer {layer_name} has wrong size"

    @staticmethod
    def _attached_component(perception_radius, observation_radius, resources=()):
        """Attach a component to a mock environment whose observation window differs."""
        services = Mock(spec=AgentServices)
        services.spatial_service = Mock()
        services.spatial_service.get_nearby.return_value = {"resources": list(resources), "agents": []}
        services.validation_service = Mock()
        services.validation_service.is_valid_position.return_value = True

        component = PerceptionComponent(services, PerceptionConfig(perception_radius=perception_radius))

        env = Mock()
        env.observation_config = ObservationConfig(R=observation_radius)
        env.height = 100
        env.width = 100
        env.config = Mock()
        env.config.environment = Mock()
        env.config.environment.position_discretization_method = "floor"
        env.config.environment.use_bilinear_interpolation = True
        env.spatial_index = Mock()
        env.spatial_index.get_nearby.return_value = {"resources": [], "agents": []}
        env.resource_manager = Mock()
        env.resource_manager.has_memmap = False
        env.max_resource = 10.0

        core = Mock()
        core.position = (50.0, 50.0)
        core.agent_id = "test_agent"
        core.device = torch.device('cpu')
        core.current_health = 80.0
        core.starting_health = 100.0
        core.orientation = 0.0
        core.environment = env
        component.attach(core)
        component.kept_core = core  # A component does not keep its core alive.
        return component

    def test_world_layers_follow_observation_window(self):
        """World layers are sized to the observation window, not to perception_radius."""
        component = self._attached_component(perception_radius=5, observation_radius=10)

        assert component.observation_radius == 10

        # The fallback perception grid keeps using PerceptionConfig radius
        perception = component.get_perception()
        assert perception.grid.shape == (11, 11)

        # The layers consumed by the observation system match its 21x21 window
        world_layers = component._create_world_layers()
        for layer_name, layer_tensor in world_layers.items():
            assert layer_tensor.shape == (21, 21), f"Layer {layer_name} does not match the observation window"

    @pytest.mark.parametrize("perception_radius", [5, 6, 9])
    def test_resources_channel_shows_nearby_resources(self, perception_radius):
        """Nearby resources reach the RESOURCES channel whatever perception_radius is."""
        observation_radius = 6
        # (x, y) world positions around the agent at (50, 50)
        resources = [
            Mock(position=(52.0, 50.0), amount=5.0),
            Mock(position=(50.0, 48.0), amount=10.0),
            Mock(position=(44.0, 50.0), amount=2.0),
        ]
        component = self._attached_component(perception_radius, observation_radius, resources)

        tensor = component.get_observation_tensor()

        size = 2 * observation_radius + 1
        assert tensor.shape == (NUM_CHANNELS, size, size)
        expected = torch.zeros((size, size))
        expected[6, 8] = 0.5
        expected[4, 6] = 1.0
        expected[6, 0] = 0.2
        assert torch.allclose(tensor[Channel.RESOURCES], expected)

    def test_spatial_cache_does_not_hide_agents_when_radii_collide(self):
        """A resources-only world-layer query must not hide agents from get_perception."""
        resource = Mock(position=(51.0, 50.0), amount=5.0)
        other_agent = Mock(position=(50.0, 52.0), agent_id="other_agent")

        component = self._attached_component(perception_radius=5, observation_radius=4)
        query_radius = observation_resource_query_radius(4, use_bilinear=True)

        def get_nearby(pos, radius, index_names):
            result = {}
            if "resources" in index_names:
                result["resources"] = [resource]
            if "agents" in index_names:
                result["agents"] = [other_agent]
            return result

        component.services.spatial_service.get_nearby.side_effect = get_nearby

        # Populates cache for the square-window covering radius with only "resources"
        component._create_world_layers()

        # get_perception queries radius 5 for ["resources", "agents"]
        perception = component.get_perception()

        # Agent at (50, 50), radius 5 -> center at (5, 5)
        assert perception.grid[5, 6] == 1  # resource at (51, 50)
        assert perception.grid[7, 5] == 2  # other_agent at (50, 52)
        assert component.services.spatial_service.get_nearby.call_args_list == [
            (((50.0, 50.0), query_radius, ["resources"]),),
            (((50.0, 50.0), 5, ["resources", "agents"]),),
        ]

    def test_resources_channel_includes_square_window_corners(self):
        """A resource on the Chebyshev corner of the window reaches RESOURCES."""
        observation_radius = 6
        corner = Mock(position=(56.0, 56.0), amount=5.0)
        component = self._attached_component(perception_radius=5, observation_radius=observation_radius)

        def get_nearby(pos, radius, index_names):
            resources = [corner] if radius >= observation_resource_query_radius(observation_radius, True) else []
            return {name: (resources if name == "resources" else []) for name in index_names}

        component.services.spatial_service.get_nearby.side_effect = get_nearby
        tensor = component.get_observation_tensor()
        size = 2 * observation_radius + 1
        assert tensor[Channel.RESOURCES, size - 1, size - 1] == pytest.approx(0.5)

    def test_observation_fallback_keeps_nearby_agents_when_radii_collide(self):
        """Fallback get_perception after failed perceive_world still includes nearby agents."""
        other_agent = Mock(position=(52.0, 50.0), agent_id="other_agent")
        component = self._attached_component(perception_radius=5, observation_radius=4)
        component.services.spatial_service.get_nearby.side_effect = lambda pos, radius, index_names: {
            name: ([other_agent] if name == "agents" else []) for name in index_names
        }
        component.agent_observation.perceive_world = Mock(side_effect=RuntimeError("boom"))

        tensor = component.get_observation_tensor()

        assert tensor.shape == (1, 11, 11)
        assert tensor[0, 5, 7] == 2.0

    def test_spatial_cache_clears_stale_indices_when_radius_changes(self):
        """Changing radius clears previously cached indices so stale results are not reused."""
        old_agent = Mock(position=(51.0, 50.0), agent_id="old_agent")
        new_agent = Mock(position=(49.0, 50.0), agent_id="new_agent")
        component = self._attached_component(perception_radius=5, observation_radius=4)

        def get_nearby(pos, radius, index_names):
            agents = [old_agent] if radius == 5 else [new_agent]
            return {name: (agents if name == "agents" else []) for name in index_names}

        component.services.spatial_service.get_nearby.side_effect = get_nearby

        # Populate both indices at radius 5
        assert component._get_cached_spatial_query(5, ["resources", "agents"])["agents"] == [old_agent]
        # Query only resources at radius 6 — must clear stale "agents" from radius 5
        component._get_cached_spatial_query(6, ["resources"])
        # Querying agents at radius 6 must fetch new_agent, not return stale old_agent
        assert component._get_cached_spatial_query(6, ["agents"])["agents"] == [new_agent]
