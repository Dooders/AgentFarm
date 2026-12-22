from unittest.mock import Mock, patch

import pytest

from farm.core.agent import AgentFactory, AgentServices


@pytest.fixture
def agent():
    services = AgentServices(
        spatial_service=Mock(),
        time_service=Mock(current_time=Mock(return_value=7)),
        lifecycle_service=Mock(),
    )
    agent = AgentFactory(services).create_minimal_agent("agent-1", (0.0, 0.0))
    agent._components = {"broken": Mock(), "next": Mock()}
    agent._create_observation = Mock(return_value="observation")
    agent._get_enabled_actions = Mock(return_value=["action"])
    agent.behavior.decide_action = Mock(return_value="action")
    agent._execute_action = Mock()
    return agent


@pytest.mark.parametrize("hook", ["on_step_start", "on_step_end"])
def test_step_hook_failure_warns_and_step_continues(agent, hook):
    getattr(agent._components["broken"], hook).side_effect = RuntimeError("component boom")

    with patch("farm.core.agent.core.logger") as logger:
        agent.step()

    logger.warning.assert_called_once_with(
        "agent_component_hook_failed",
        agent_id="agent-1",
        component="broken",
        hook=hook,
        error_type="RuntimeError",
        error_message="component boom",
        exc_info=True,
    )
    getattr(agent._components["next"], hook).assert_called_once_with()
    agent.behavior.decide_action.assert_called_once_with(agent, "observation", ["action"])
    agent._execute_action.assert_called_once_with("action", "observation")
    agent._components["next"].on_step_end.assert_called_once_with()


def test_terminate_hook_failure_warns_and_cleanup_continues(agent):
    agent._components["broken"].on_terminate.side_effect = RuntimeError("component boom")

    with patch("farm.core.agent.core.logger") as logger:
        agent.terminate()

    logger.warning.assert_called_once_with(
        "agent_component_hook_failed",
        agent_id="agent-1",
        component="broken",
        hook="on_terminate",
        error_type="RuntimeError",
        error_message="component boom",
        exc_info=True,
    )
    assert not agent.alive
    agent._components["next"].on_terminate.assert_called_once_with()
    agent.services.lifecycle_service.remove_agent.assert_called_once_with(agent)


def test_lifecycle_removal_failure_warns_without_raising(agent):
    agent.services.lifecycle_service.remove_agent.side_effect = RuntimeError("removal boom")

    with patch("farm.core.agent.core.logger") as logger:
        agent.terminate()

    logger.warning.assert_called_once_with(
        "agent_lifecycle_remove_failed",
        agent_id="agent-1",
        error_type="RuntimeError",
        error_message="removal boom",
        exc_info=True,
    )
    assert not agent.alive
    agent._components["next"].on_terminate.assert_called_once_with()
