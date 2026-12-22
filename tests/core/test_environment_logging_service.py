"""Tests for EnvironmentLoggingService failure visibility."""

from unittest.mock import Mock, patch

from farm.core.services.implementations import EnvironmentLoggingService


def test_log_health_incident_warns_when_database_write_fails():
    env = Mock()
    env.db.logger.log_health_incident.side_effect = RuntimeError("sqlite boom")
    service = EnvironmentLoggingService(env)

    with patch("farm.core.services.implementations.logger") as logger:
        service.log_health_incident(
            step_number=3,
            agent_id="agent-1",
            health_before=100.0,
            health_after=90.0,
            cause="combat_damage",
            details={"damage_dealt": 10.0},
        )

    logger.warning.assert_called_once_with(
        "health_incident_log_failed",
        agent_id="agent-1",
        cause="combat_damage",
        step_number=3,
        error_type="RuntimeError",
        error_message="sqlite boom",
        exc_info=True,
    )


def test_log_health_incident_is_noop_without_database():
    env = Mock()
    env.db = None
    service = EnvironmentLoggingService(env)

    with patch("farm.core.services.implementations.logger") as logger:
        service.log_health_incident(
            step_number=3,
            agent_id="agent-1",
            health_before=100.0,
            health_after=90.0,
            cause="combat_damage",
        )

    logger.warning.assert_not_called()
