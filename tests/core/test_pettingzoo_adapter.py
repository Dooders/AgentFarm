"""Unit tests for the PettingZoo AEC adapter around Environment."""

from __future__ import annotations

import numpy as np
import pytest

from farm.core.environment import Environment
from farm.core.pettingzoo_adapter import (
    PettingZooAECAdapter,
    add_default_agents,
    create_environment_from_config,
    make_pettingzoo_environment,
    make_small_simulation_config,
)


@pytest.fixture
def adapter():
    env = make_pettingzoo_environment(seed=42, num_agents=3, max_steps=20)
    env.reset(seed=42)
    try:
        yield env
    finally:
        env.close()


def test_reset_and_step_return_none(adapter):
    assert adapter.reset(seed=42) is None
    observation, reward, terminated, truncated, info = adapter.last()
    action = adapter.action_space(adapter.agent_selection).sample()
    assert adapter.step(int(action)) is None
    assert observation is not None
    assert isinstance(reward, float)
    assert terminated is False
    assert truncated is False
    assert isinstance(info, dict)


def test_space_objects_are_cached(adapter):
    agent = adapter.agents[0]
    assert adapter.observation_space(agent) is adapter.observation_space(agent)
    assert adapter.action_space(agent) is adapter.action_space(agent)
    assert adapter.observation_spaces[agent] is adapter.observation_space(agent)
    assert adapter.action_spaces[agent] is adapter.action_space(agent)


def test_reward_accumulation_and_clearing(adapter):
    adapter.reset(seed=7)
    first = adapter.agent_selection
    adapter.rewards[first] = 0.0
    adapter.step(0)
    # After the acting agent steps, last() for the next agent reports that
    # agent's accumulated reward since it last acted (zero at episode start).
    _obs, reward, _terminated, _truncated, _info = adapter.last()
    assert reward == pytest.approx(adapter._cumulative_rewards[adapter.agent_selection])

    seen = {agent: 0.0 for agent in adapter.agents}
    adapter.reset(seed=7)
    for _ in range(len(adapter.agents) * 3):
        agent = adapter.agent_selection
        _obs, reward, terminated, truncated, _info = adapter.last()
        assert reward == pytest.approx(seen[agent])
        seen[agent] = 0.0
        action = None if terminated or truncated else 0
        adapter.step(action)
        for other, value in adapter.rewards.items():
            seen[other] += value
        if not adapter.agents:
            break


def test_off_turn_death_reward_is_credited(adapter):
    adapter.reset(seed=42)
    victim = adapter.agents[1]
    env_id = adapter._aec_to_env[victim]
    victim_obj = adapter.env._agent_objects[env_id]
    victim_obj.take_damage(1000.0)
    death_reward = float(victim_obj.step_reward)
    assert death_reward < 0.0

    adapter.step(0)
    assert adapter.rewards[victim] == pytest.approx(death_reward)

    while adapter.agents and adapter.agent_selection != victim:
        _obs, _reward, terminated, truncated, _info = adapter.last()
        adapter.step(None if terminated or truncated else 0)

    _obs, reward, terminated, truncated, _info = adapter.last()
    assert terminated or truncated
    assert reward == pytest.approx(death_reward)


def test_dead_agent_stays_until_final_none_step(adapter):
    adapter.reset(seed=42)
    victim = adapter.agents[1]
    env_id = adapter._aec_to_env[victim]
    agent_obj = adapter.env._agent_objects[env_id]
    agent_obj.alive = False
    adapter.env.remove_agent(agent_obj)

    # Advance until the dead agent is selected.
    for _ in range(len(adapter.agents) + 1):
        adapter._sync_population()
        if adapter.agent_selection == victim:
            break
        _obs, _reward, terminated, truncated, _info = adapter.last()
        adapter.step(None if terminated or truncated else 0)

    assert victim in adapter.agents
    _obs, _reward, terminated, truncated, _info = adapter.last()
    assert terminated or truncated
    assert adapter.step(None) is None
    assert victim not in adapter.agents
    assert victim not in adapter.rewards
    assert victim not in adapter.terminations


def test_reset_restores_agents_after_deaths(adapter):
    adapter.reset(seed=42)
    initial = list(adapter.agents)
    for env_id in list(adapter.env._agent_objects):
        agent_obj = adapter.env._agent_objects[env_id]
        agent_obj.alive = False
        adapter.env.remove_agent(agent_obj)
    adapter.reset(seed=42)
    assert adapter.agents == initial
    assert adapter.num_agents == len(initial)
    assert not any(adapter.terminations.values())
    assert not any(adapter.truncations.values())


def test_deterministic_seeding():
    first = make_pettingzoo_environment(seed=123, num_agents=3, max_steps=10)
    second = make_pettingzoo_environment(seed=123, num_agents=3, max_steps=10)
    try:
        first.reset(seed=123)
        second.reset(seed=123)
        assert first.agents == second.agents
        assert first.agent_selection == second.agent_selection
        np.testing.assert_array_equal(first.observe(first.agents[0]), second.observe(second.agents[0]))

        for _ in range(6):
            action = 0
            first.step(action)
            second.step(action)
            if not first.agents or not second.agents:
                break
            np.testing.assert_array_equal(
                first.observe(first.agent_selection),
                second.observe(second.agent_selection),
            )
    finally:
        first.close()
        second.close()


def test_wraps_existing_environment_without_mutating_step_contract():
    config = make_small_simulation_config(seed=11, max_steps=8)
    environment = create_environment_from_config(config, seed=11)
    add_default_agents(environment, 2)
    environment.reset(seed=11)
    adapter = PettingZooAECAdapter(
        environment,
        seed=11,
        agent_builder=lambda env: add_default_agents(env, 2),
    )
    try:
        adapter.reset(seed=11)
        raw = environment.step(0)
        assert isinstance(raw, tuple) and len(raw) == 5
        adapter.reset(seed=11)
        assert adapter.step(0) is None
        assert isinstance(environment, Environment)
    finally:
        adapter.close()
