"""Dead agents leave memory when they die, not at the next full garbage collection (#1366)."""

from __future__ import annotations

import gc
import weakref
from types import SimpleNamespace

import pytest

from farm.config import SimulationConfig
from farm.core.agent import AgentFactory
from farm.core.agent.config.component_configs import AgentComponentConfig
from farm.core.environment import Environment
from farm.core.simulation import create_services_from_environment, run_simulation
from farm.utils.weak_reference import weak_reference

pytestmark = pytest.mark.unit


@pytest.fixture
def no_garbage_collection():
    """Turn collection off, so only reference counts can free anything."""
    gc.collect()
    gc.disable()
    try:
        yield
    finally:
        gc.enable()


def _config() -> SimulationConfig:
    config = SimulationConfig.from_centralized_config(environment="testing")
    config.environment.width = 20
    config.environment.height = 20
    config.population.system_agents = 2
    config.population.independent_agents = 2
    config.population.control_agents = 0
    config.population.order_agents = 0
    config.population.chaos_agents = 0
    # Enough food that nobody starves before the test ends one agent's life.
    config.agent_behavior.initial_resource_level = 40.0
    config.database.use_in_memory_db = True
    config.database.persist_db_on_completion = False
    return config


def _references(agent) -> dict[str, weakref.ref]:
    algorithm = agent.behavior.decision_module.algorithm
    return {
        "agent": weakref.ref(agent),
        "learner": weakref.ref(algorithm),
        "network": weakref.ref(algorithm.policy.model),
    }


def _still_in_memory(references: dict[str, weakref.ref]) -> list[str]:
    return [name for name, reference in references.items() if reference() is not None]


def test_dead_learning_agent_is_freed_without_a_collection(no_garbage_collection):
    config = _config()
    environment = Environment(
        width=20, height=20, resource_distribution={"amount": 5}, config=config, db_path=":memory:"
    )
    try:
        agent = AgentFactory(create_services_from_environment(environment)).create_learning_agent(
            agent_id=environment.get_next_agent_id(),
            position=(5.0, 5.0),
            initial_resources=5.0,
            config=AgentComponentConfig.from_simulation_config(config),
            environment=environment,
        )
        environment.add_agent(agent)
        environment.spatial_index.update()
        references = _references(agent)

        agent.terminate()
        environment.spatial_index.update()
        del agent

        assert _still_in_memory(references) == []
    finally:
        environment.cleanup()


def test_agent_that_dies_mid_run_is_freed_by_the_end_of_the_next_step(no_garbage_collection):
    references: dict[str, weakref.ref] = {}
    kept_after_next_step: list[list[str]] = []

    def _on_step_end(environment, step: int) -> None:
        if step == 3:
            victim = environment.alive_agent_objects[0]
            references.update(_references(victim))
            victim.terminate()
        elif step == 4:
            kept_after_next_step.append(_still_in_memory(references))

    run_simulation(num_steps=5, config=_config(), save_config=False, seed=7, on_step_end=_on_step_end)

    assert references, "no agent was alive to end"
    assert kept_after_next_step == [[]]


def test_components_and_decision_module_reach_a_living_agent():
    config = _config()
    environment = Environment(
        width=20, height=20, resource_distribution={"amount": 5}, config=config, db_path=":memory:"
    )
    try:
        agent = AgentFactory(create_services_from_environment(environment)).create_learning_agent(
            agent_id=environment.get_next_agent_id(),
            position=(5.0, 5.0),
            initial_resources=5.0,
            config=AgentComponentConfig.from_simulation_config(config),
            environment=environment,
        )
        gc.collect()

        assert agent.behavior.decision_module.agent is agent
        assert agent.get_component("combat").core is agent
        assert agent.get_component("perception").core is agent
    finally:
        environment.cleanup()


def test_weak_reference_lets_its_owner_go():
    class _Owner:
        pass

    owner = _Owner()
    reference = weak_reference(owner)
    assert reference() is owner

    del owner
    gc.collect()
    assert reference() is None


@pytest.mark.parametrize("owner", [None, SimpleNamespace(agent_id="stand-in")])
def test_weak_reference_holds_what_cannot_be_weakly_referenced(owner):
    assert weak_reference(owner)() is owner
