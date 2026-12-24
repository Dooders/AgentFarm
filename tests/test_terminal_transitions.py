"""Terminal learning transitions are stored once per death with the death penalty."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from farm.config import SimulationConfig
from farm.core.action import Action, registry_action_index
from farm.core.agent import AgentComponentConfig, AgentFactory, AgentServices
from farm.core.environment import Environment
from farm.core.hyperparameter_chromosome import default_reward_weights
from farm.core.simulation import init_random_seeds


def _learning_world(*, seed: int = 11, starvation_threshold: int = 3, initial_resources: float = 5.0):
    init_random_seeds(seed)
    config = SimulationConfig.from_centralized_config(environment="testing")
    config.database.use_in_memory_db = True
    config.agent_behavior.starvation_threshold = starvation_threshold
    config.seed = seed
    environment = Environment(
        width=20,
        height=20,
        resource_distribution={"amount": 0},
        config=config,
        db_path=None,
    )
    services = AgentServices(
        spatial_service=environment.spatial_service,
        time_service=getattr(environment, "time_service", None),
        metrics_service=getattr(environment, "metrics_service", None),
        logging_service=getattr(environment, "logging_service", None),
        validation_service=getattr(environment, "validation_service", None),
        lifecycle_service=getattr(environment, "lifecycle_service", None),
    )
    factory = AgentFactory(services)
    agent_config = AgentComponentConfig.from_simulation_config(config)
    agent = factory.create_learning_agent(
        "learner",
        (5.0, 5.0),
        initial_resources=initial_resources,
        config=agent_config,
        environment=environment,
    )
    environment.add_agent(agent)
    return environment, agent, factory, agent_config


def _transitions(agent) -> list[dict]:
    algorithm = agent.behavior.decision_module.algorithm
    buffer = getattr(algorithm, "replay_buffer", None)
    if buffer is not None and hasattr(buffer, "buffer"):
        return list(buffer.buffer)
    memory = getattr(algorithm, "memory", None)
    if memory is not None:
        return [
            {"state": item[0], "action": item[1], "reward": item[2], "next_state": item[3], "done": item[4]}
            for item in memory
        ]
    raise AssertionError("learning agent has no replay buffer")


def _terminal(agent) -> list[dict]:
    return [transition for transition in _transitions(agent) if transition["done"]]


@pytest.fixture
def learning_world():
    environment, agent, factory, agent_config = _learning_world()
    try:
        yield environment, agent, factory, agent_config
    finally:
        environment.cleanup()


def test_starvation_death_stores_one_terminal_transition(learning_world):
    environment, agent, _, _ = learning_world
    resource = agent.get_component("resource")
    resource.level = 0.0
    agent.state.update_resource_level(0.0)

    for _ in range(resource.config.starvation_threshold + 1):
        if agent.alive:
            agent.step()

    assert not agent.alive
    terminals = _terminal(agent)
    assert len(terminals) == 1
    death_penalty = default_reward_weights()["reward_death_penalty"]
    assert terminals[0]["reward"] <= -death_penalty
    living = [transition for transition in _transitions(agent) if not transition["done"]]
    assert all(transition["reward"] > -death_penalty for transition in living)


def test_combat_death_stores_one_terminal_transition(learning_world):
    _, agent, _, _ = learning_world
    for _ in range(3):
        agent.step()
    living_before = len(_transitions(agent))
    assert living_before >= 1
    assert all(not transition["done"] for transition in _transitions(agent))

    agent.take_damage(1000.0)

    assert not agent.alive
    terminals = _terminal(agent)
    assert len(terminals) == 1
    death_penalty = default_reward_weights()["reward_death_penalty"]
    assert terminals[0]["reward"] <= -death_penalty
    assert len(_transitions(agent)) == living_before + 1


def test_terminate_is_idempotent_for_terminal_storage(learning_world):
    _, agent, _, _ = learning_world
    agent.step()
    agent.terminate()
    agent.terminate()

    assert not agent.alive
    assert len(_terminal(agent)) == 1


def test_non_learning_agent_death_does_not_raise(learning_world):
    environment, _, factory, agent_config = learning_world
    agent = factory.create_default_agent(
        "random",
        (8.0, 8.0),
        initial_resources=0.0,
        config=agent_config,
        environment=environment,
    )
    environment.add_agent(agent)
    resource = agent.get_component("resource")
    resource.level = 0.0

    for _ in range(resource.config.starvation_threshold + 1):
        if agent.alive:
            agent.step()

    assert not agent.alive
    agent.take_damage(1000.0)
    assert not agent.alive


def test_death_penalty_uses_agent_reward_weight(learning_world):
    _, agent, _, _ = learning_world
    weights = agent._reward_weights()
    agent.take_damage(1000.0)

    terminals = _terminal(agent)
    assert len(terminals) == 1
    assert terminals[0]["reward"] <= -weights["reward_death_penalty"]


def test_terminal_transition_trains_even_when_learning_is_deferred(learning_world):
    environment, agent, _, _ = learning_world
    environment.defer_learning_training = True
    resource = agent.get_component("resource")
    resource.level = 20.0
    agent.state.update_resource_level(20.0)
    for _ in range(40):
        agent.step()
        agent.train_learning_if_ready()

    train_calls = {"count": 0}
    algorithm = agent.behavior.decision_module.algorithm
    original_train = algorithm.train_on_batch

    def counting_train(*args, **kwargs):
        train_calls["count"] += 1
        return original_train(*args, **kwargs)

    algorithm.train_on_batch = counting_train
    agent.take_damage(1000.0)

    assert not agent.alive
    assert len(_terminal(agent)) == 1
    assert train_calls["count"] >= 1


def test_failed_terminal_store_falls_back_during_own_action(learning_world):
    _, agent, _, _ = learning_world
    algorithm = agent.behavior.decision_module.algorithm
    original_store = algorithm.store_experience
    calls = {"count": 0}

    def flaky_store(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("terminal store failed")
        return original_store(*args, **kwargs)

    def fatal_pass(target):
        target.take_damage(1000.0)
        return {"success": True, "error": None, "details": {}}

    algorithm.store_experience = flaky_store
    agent.behavior.decide_action = lambda *_args, **_kwargs: Action("pass", 0.05, fatal_pass)
    agent.step()

    assert not agent.alive
    assert len(_terminal(agent)) == 1
    assert agent._terminal_transition_stored


def test_failed_step_clears_pending_transition(learning_world):
    _, agent, _, _ = learning_world
    original_reward = agent._calculate_reward

    def boom(*_args, **_kwargs):
        raise RuntimeError("reward failed")

    agent._calculate_reward = boom
    agent.step()
    assert agent.alive
    assert agent._pending_transition is None

    agent._calculate_reward = original_reward
    agent.take_damage(1000.0)
    terminals = _terminal(agent)
    assert len(terminals) == 1
    death_penalty = default_reward_weights()["reward_death_penalty"]
    assert terminals[0]["reward"] <= -death_penalty
    assert terminals[0]["action"] == registry_action_index("pass")


def test_full_replay_buffer_still_stores_one_terminal_transition(learning_world):
    _, agent, _, _ = learning_world
    buffer = agent.behavior.decision_module.algorithm.replay_buffer
    observation = agent._create_observation().detach().cpu().numpy()
    buffer.max_size = 2
    buffer.append(observation, 0, 0.1, observation, False)
    buffer.append(observation, 0, 0.1, observation, False)
    assert len(buffer) == 2

    agent.take_damage(1000.0)

    assert not agent.alive
    terminals = _terminal(agent)
    assert len(terminals) == 1
    assert agent._terminal_transition_stored


def test_off_turn_death_reuses_last_observation(learning_world):
    _, agent, _, _ = learning_world
    agent.step()
    last = agent._last_observation
    assert last is not None
    agent.take_damage(1000.0)

    terminal = _terminal(agent)[0]
    assert torch_equal(terminal["state"], last)
    assert torch_equal(terminal["next_state"], last)


def test_in_action_death_keeps_pre_action_observation(learning_world):
    _, agent, _, _ = learning_world
    observed = {}

    def fatal_pass(target):
        observed["pre"] = target._clone_observation(target._create_observation())
        target.take_damage(1000.0)
        return {"success": True, "error": None, "details": {}}

    agent.behavior.decide_action = lambda *_args, **_kwargs: Action("pass", 0.05, fatal_pass)
    agent.step()

    terminal = _terminal(agent)[0]
    assert torch_equal(terminal["state"], observed["pre"])


def test_live_action_keeps_pre_action_observation(learning_world):
    _, agent, _, _ = learning_world
    observed = {}

    def damage_pass(target):
        observed["pre"] = target._clone_observation(target._create_observation())
        target.take_damage(10.0)
        return {"success": True, "error": None, "details": {}}

    agent.behavior.decide_action = lambda *_args, **_kwargs: Action("pass", 0.05, damage_pass)
    agent.step()

    transitions = _transitions(agent)
    assert agent.alive
    assert len(transitions) == 1
    transition = transitions[0]
    post = agent._clone_observation(agent._create_observation())
    assert not torch_equal(observed["pre"], post)
    assert torch_equal(transition["state"], observed["pre"])
    assert torch_equal(transition["next_state"], post)

    cache = agent.get_component("perception").agent_observation.dense_cache
    cache_view = cache.detach().cpu().numpy()
    stored_state = np.asarray(transition["state"])
    stored_next = np.asarray(transition["next_state"])
    assert not np.shares_memory(stored_state, cache_view)
    assert not np.shares_memory(stored_next, cache_view)
    cache.add_(1.0)
    assert torch_equal(transition["state"], observed["pre"])
    assert torch_equal(transition["next_state"], post)
    cache.add_(-1.0)


def test_terminal_training_respects_disable_switch(learning_world):
    environment, agent, _, _ = learning_world
    environment.defer_learning_training = True
    resource = agent.get_component("resource")
    resource.level = 20.0
    agent.state.update_resource_level(20.0)
    for _ in range(8):
        agent.step()

    algorithm = agent.behavior.decision_module.algorithm
    algorithm.training_enabled = False
    train_calls = {"count": 0}
    original_train = algorithm.train_on_batch

    def counting_train(*args, **kwargs):
        train_calls["count"] += 1
        return original_train(*args, **kwargs)

    algorithm.train_on_batch = counting_train
    agent.take_damage(1000.0)

    assert not agent.alive
    assert len(_terminal(agent)) == 1
    assert train_calls["count"] == 0


def test_terminal_training_runs_before_full_batch(learning_world):
    _, agent, _, _ = learning_world
    algorithm = agent.behavior.decision_module.algorithm
    train_calls = {"count": 0, "include_latest": None}
    original_train = algorithm.train_on_batch

    def counting_train(*args, **kwargs):
        train_calls["count"] += 1
        train_calls["include_latest"] = kwargs.get("include_latest")
        return original_train(*args, **kwargs)

    algorithm.train_on_batch = counting_train
    agent.step()
    agent.take_damage(1000.0)

    assert len(_transitions(agent)) < algorithm.batch_size
    assert train_calls["count"] == 1
    assert train_calls["include_latest"] is True


def torch_equal(left, right) -> bool:
    left_t = left if torch.is_tensor(left) else torch.as_tensor(np.asarray(left))
    right_t = right if torch.is_tensor(right) else torch.as_tensor(np.asarray(right))
    return bool(torch.equal(left_t.cpu(), right_t.cpu()))


def test_terminal_transition_counts_are_deterministic():
    def run(seed: int) -> tuple[int, int, tuple[float, ...]]:
        environment, agent, _, _ = _learning_world(seed=seed, starvation_threshold=2, initial_resources=0.0)
        try:
            for _ in range(4):
                if agent.alive:
                    agent.step()
            terminals = _terminal(agent)
            rewards = tuple(round(float(item["reward"]), 6) for item in terminals)
            return int(not agent.alive), len(terminals), rewards
        finally:
            environment.cleanup()

    assert run(22) == run(22)
