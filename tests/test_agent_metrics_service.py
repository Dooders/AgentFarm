"""Combat and share actions must record metrics through AgentCore.metrics_service."""

import pytest

from farm.config import SimulationConfig
from farm.core.action import attack_action, share_action
from farm.core.agent import AgentComponentConfig, AgentFactory
from farm.core.environment import Environment
from farm.core.simulation import create_services_from_environment


@pytest.fixture
def combat_environment():
    config = SimulationConfig.from_centralized_config(environment="testing")
    environment = Environment(
        width=12,
        height=12,
        resource_distribution={"amount": 0},
        config=config,
        db_path=None,
    )
    services = create_services_from_environment(environment)
    factory = AgentFactory(services)
    component_config = AgentComponentConfig.from_simulation_config(config)
    attacker = factory.create_default_agent(
        "attacker",
        (1.0, 1.0),
        config=component_config,
        environment=environment,
    )
    target = factory.create_default_agent(
        "target",
        (1.0, 2.0),
        config=component_config,
        environment=environment,
    )
    environment.add_agent(attacker)
    environment.add_agent(target)
    try:
        yield environment, attacker, target
    finally:
        environment.cleanup()


def test_agent_core_exposes_metrics_service_from_services(combat_environment):
    _, attacker, _ = combat_environment
    assert attacker.services.metrics_service is not None
    assert attacker.metrics_service is attacker.services.metrics_service


def test_successful_attack_records_combat_metrics(combat_environment):
    environment, attacker, _ = combat_environment
    assert environment.metrics_tracker.step_metrics.combat_encounters == 0
    assert environment.metrics_tracker.step_metrics.successful_attacks == 0

    result = attack_action(attacker)

    assert result["success"], result
    assert result["details"]["damage_dealt"] > 0
    assert environment.metrics_tracker.step_metrics.combat_encounters == 1
    assert environment.metrics_tracker.step_metrics.successful_attacks == 1


def test_successful_share_records_resources_shared(combat_environment):
    environment, attacker, target = combat_environment
    attacker.resource_level = 20.0
    target.resource_level = 1.0
    assert environment.metrics_tracker.step_metrics.resources_shared == 0.0

    result = share_action(attacker)

    assert result["success"], result
    shared = result["details"]["amount_shared"]
    assert shared > 0
    assert environment.metrics_tracker.step_metrics.resources_shared == shared
