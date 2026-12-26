"""Action parameters from SimulationConfig must reach live AgentComponentConfig."""

from __future__ import annotations

import pytest

from farm.config import SimulationConfig
from farm.core.action import action_registry, attack_action, defend_action, gather_action, share_action
from farm.core.agent import AgentComponentConfig, AgentFactory
from farm.core.agent.config.component_configs import ActionConfig
from farm.core.environment import Environment
from farm.core.resources import Resource
from farm.core.simulation import create_services_from_environment


def _environment(config: SimulationConfig, width: int = 50, height: int = 50) -> Environment:
    return Environment(
        width=width,
        height=height,
        resource_distribution={"amount": 0},
        config=config,
        db_path=None,
    )


def _agent(environment: Environment, agent_id: str, position: tuple[float, float], resources: float = 20.0):
    services = create_services_from_environment(environment)
    agent = AgentFactory(services).create_default_agent(
        agent_id,
        position,
        initial_resources=resources,
        config=AgentComponentConfig.from_simulation_config(environment.config),
        environment=environment,
    )
    environment.add_agent(agent)
    return agent


def _refresh_spatial(environment: Environment) -> None:
    environment.spatial_index.set_references(
        list(environment._agent_objects.values()),
        environment.resources,
    )
    environment.spatial_index.update()


def test_from_simulation_config_copies_action_and_curriculum_fields():
    cfg = SimulationConfig()
    cfg.agent_behavior.gathering_range = 7
    cfg.agent_behavior.max_gather_amount = 4
    cfg.combat.attack_range = 9.0
    cfg.modules.share_range = 11.0
    cfg.modules.share_amount = 3
    cfg.modules.min_keep_resources = 6
    cfg.combat.defense_duration = 8
    cfg.combat.defense_healing = 2.0
    cfg.combat.defense_cost = 1.5

    component = AgentComponentConfig.from_simulation_config(cfg)

    assert component.action.gathering_range == 7
    assert component.action.max_gather_amount == 4
    assert component.action.attack_range == 9.0
    assert component.action.share_range == 11.0
    assert component.action.share_amount == 3
    assert component.action.min_keep_resources == 6
    assert component.action.defense_duration == 8
    assert component.action.defense_healing == 2.0
    assert component.action.defense_cost == 1.5
    assert component.decision.curriculum_phases == cfg.curriculum.curriculum_phases
    assert component.decision.curriculum_phases is not cfg.curriculum.curriculum_phases


def test_gathering_range_one_rejects_resource_ten_cells_away():
    cfg = SimulationConfig()
    cfg.agent_behavior.gathering_range = 1
    environment = _environment(cfg)
    try:
        agent = _agent(environment, "gatherer", (25.0, 25.0), resources=0.0)
        environment.resources = [
            Resource(resource_id=1, position=(35.0, 25.0), amount=10.0, max_amount=10.0, regeneration_rate=0.0)
        ]
        _refresh_spatial(environment)

        result = gather_action(agent)

        assert result["success"] is False
        assert result["details"]["gathering_range"] == 1
        assert environment.resources[0].amount == 10.0
    finally:
        environment.cleanup()


def test_default_max_gather_amount_gathers_three_not_ten():
    cfg = SimulationConfig()
    environment = _environment(cfg)
    try:
        agent = _agent(environment, "gatherer", (10.0, 10.0), resources=0.0)
        environment.resources = [
            Resource(resource_id=1, position=(10.0, 10.0), amount=20.0, max_amount=20.0, regeneration_rate=0.0)
        ]
        _refresh_spatial(environment)

        result = gather_action(agent)

        assert result["success"] is True
        assert result["details"]["amount_gathered"] == 3
        assert agent.config.action.max_gather_amount == 3
        assert environment.resources[0].amount == 17.0
    finally:
        environment.cleanup()


def test_attack_range_from_live_component_config_is_respected():
    cfg = SimulationConfig()
    cfg.combat.attack_range = 1.0
    environment = _environment(cfg)
    try:
        attacker = _agent(environment, "attacker", (10.0, 10.0))
        target = _agent(environment, "target", (20.0, 10.0))
        _refresh_spatial(environment)
        health_before = target.current_health

        result = attack_action(attacker)

        assert result["success"] is False
        assert result["details"]["attack_range"] == 1.0
        assert target.current_health == health_before
        assert attacker.config.action.attack_range == 1.0
    finally:
        environment.cleanup()


def test_share_fields_from_live_component_config_are_respected():
    cfg = SimulationConfig()
    cfg.modules.share_range = 1.0
    cfg.modules.share_amount = 4
    cfg.modules.min_keep_resources = 10
    environment = _environment(cfg)
    try:
        donor = _agent(environment, "donor", (10.0, 10.0), resources=20.0)
        near_partner = _agent(environment, "near", (20.0, 10.0), resources=1.0)
        _refresh_spatial(environment)

        far_result = share_action(donor)
        assert far_result["success"] is False
        assert far_result["details"]["share_range"] == 1.0

        near_partner.position = (10.5, 10.0)
        near_partner.get_component("movement").position = (10.5, 10.0)
        _refresh_spatial(environment)
        donor.resource_level = 13.0
        blocked = share_action(donor)
        assert blocked["success"] is False
        assert blocked["details"]["share_amount"] == 4
        assert blocked["details"]["min_keep"] == 10

        donor.resource_level = 20.0
        shared = share_action(donor)
        assert shared["success"] is True
        assert shared["details"]["amount_shared"] == 4
        assert donor.resource_level == 16.0
        assert donor.config.action.share_amount == 4
        assert donor.config.action.min_keep_resources == 10
    finally:
        environment.cleanup()


def test_defend_fields_from_live_component_config_are_respected():
    cfg = SimulationConfig()
    cfg.combat.defense_duration = 7
    cfg.combat.defense_healing = 4.0
    cfg.combat.defense_cost = 2.0
    environment = _environment(cfg)
    try:
        agent = _agent(environment, "defender", (10.0, 10.0), resources=10.0)
        combat = agent.get_component("combat")
        combat.health = 50.0
        resources_before = agent.resource_level

        result = defend_action(agent)

        assert result["success"] is True
        assert result["details"]["duration"] == 7
        assert result["details"]["healing"] == 4.0
        assert result["details"]["cost"] == 2.0
        assert agent.defense_timer == 7
        assert agent.resource_level == resources_before - 2.0
        assert combat.health == 54.0
        assert agent.config.action.defense_duration == 7
    finally:
        environment.cleanup()


@pytest.mark.parametrize("centralized", [False, True])
def test_default_defend_healing_reward_is_below_successful_gather(centralized):
    cfg = SimulationConfig.from_centralized_config(environment="development") if centralized else SimulationConfig()
    environment = _environment(cfg)
    try:
        agent = _agent(environment, "defender", (10.0, 10.0))
        combat = agent.get_component("combat")
        combat.health = 50.0
        environment.resources = [
            Resource(resource_id=1, position=(10.0, 10.0), amount=20.0, max_amount=20.0, regeneration_rate=0.0)
        ]
        _refresh_spatial(environment)

        agent._update_state_snapshot()
        before_defend = agent.get_state()
        defend = defend_action(agent)
        agent._update_state_snapshot()
        after_defend = agent.get_state()
        defend_reward = agent._calculate_reward(before_defend, after_defend, action_registry.get("defend"))

        gather = gather_action(agent)
        agent._update_state_snapshot()
        gather_reward = agent._calculate_reward(after_defend, agent.get_state(), action_registry.get("gather"))

        assert defend["success"] and gather["success"]
        assert defend["details"]["healing_applied"] == pytest.approx(0.1)
        assert defend["details"]["cost"] == 0
        assert defend_reward == pytest.approx(0.2)
        assert gather_reward == pytest.approx(0.45)
        assert defend_reward < gather_reward
    finally:
        environment.cleanup()


def test_default_curriculum_leaves_every_action_enabled():
    cfg = SimulationConfig()
    environment = _environment(cfg)
    try:
        agent = _agent(environment, "student", (10.0, 10.0))

        assert cfg.curriculum.curriculum_phases == []
        assert agent.config.decision.curriculum_phases == []
        assert agent._get_enabled_actions() is None
        assert sorted(action.name for action in agent.actions) == [
            "attack",
            "communicate",
            "defend",
            "gather",
            "move",
            "pass",
            "reproduce",
            "share",
        ]
    finally:
        environment.cleanup()


def test_curriculum_phases_restrict_enabled_actions_in_early_steps():
    cfg = SimulationConfig()
    cfg.curriculum.curriculum_phases = [
        {"steps": 100, "enabled_actions": ["move", "gather"]},
        {"steps": -1, "enabled_actions": ["move", "gather", "share", "attack", "reproduce"]},
    ]
    environment = _environment(cfg)
    try:
        agent = _agent(environment, "student", (10.0, 10.0))
        enabled = agent._get_enabled_actions()

        assert enabled is not None
        assert sorted(action.name for action in enabled) == ["gather", "move"]
        assert agent.config.decision.curriculum_phases == cfg.curriculum.curriculum_phases
    finally:
        environment.cleanup()


def test_unknown_action_parameter_fails_at_config_load():
    with pytest.raises(TypeError):
        SimulationConfig.from_dict({"gathering_range": 30, "not_an_action_parameter": 1})


def test_missing_action_parameter_fails_at_config_load():
    cfg = SimulationConfig()
    cfg.agent_behavior.gathering_range = None

    with pytest.raises(ValueError, match="agent_behavior.gathering_range"):
        AgentComponentConfig.from_simulation_config(cfg)

    incomplete = SimulationConfig()
    incomplete.combat.attack_range = None
    with pytest.raises(ValueError, match="combat.attack_range"):
        AgentComponentConfig.from_simulation_config(incomplete)


def test_invalid_action_config_values_fail_at_construction():
    with pytest.raises(ValueError, match="gathering_range"):
        ActionConfig(gathering_range=0)
    with pytest.raises(ValueError, match="defense_duration"):
        ActionConfig(defense_duration=0)


def test_default_component_config_uses_published_action_defaults():
    action = AgentComponentConfig.default().action
    assert action.gathering_range == 30
    assert action.max_gather_amount == 3
    assert action.attack_range == 20.0
    assert action.share_range == 30.0
    assert action.share_amount == 2
    assert action.min_keep_resources == 5
    assert action.defense_duration == 3
    assert action.defense_healing == 0.1
    assert action.defense_cost == 0
