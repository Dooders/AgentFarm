"""Tests for farm/database/models.py construction and serialization helpers."""

import pytest
from sqlalchemy import create_engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from farm.database.data_types import SimulationState
from farm.database.models import (
    AgentModel,
    AgentStateModel,
    Base,
    ExperimentModel,
    ResourceModel,
    Simulation,
    SimulationStepModel,
    metrics_for_simulation_step,
)


class TestAgentStateModelInit:
    def test_id_includes_simulation_id_when_present(self):
        state = AgentStateModel(agent_id="a1", step_number=3, simulation_id="sim_1")
        assert state.id == "sim_1:a1-3"

    def test_id_without_simulation_id(self):
        state = AgentStateModel(agent_id="a1", step_number=3)
        assert state.id == "a1-3"

    def test_explicit_id_is_preserved(self):
        state = AgentStateModel(id="custom-id")
        assert state.id == "custom-id"

    def test_missing_identifiers_raise(self):
        with pytest.raises(ValueError, match="agent_id and step_number"):
            AgentStateModel(step_number=3)

    def test_generate_id_matches_init_format(self):
        assert AgentStateModel.generate_id("a1", 3) == "a1-3"


class TestAsDictMethods:
    def test_agent_state_as_dict(self):
        state = AgentStateModel(
            agent_id="a1",
            step_number=2,
            position_x=1.0,
            position_y=2.0,
            resource_level=5.0,
            current_health=0.9,
            is_defending=False,
            total_reward=1.5,
            age=2,
        )
        result = state.as_dict()
        assert result["agent_id"] == "a1"
        assert result["step_number"] == 2
        assert result["total_reward"] == 1.5

    def test_resource_state_as_dict(self):
        resource = ResourceModel(
            resource_id="resource_1", amount=12.5, position_x=4.0, position_y=5.0
        )
        assert resource.as_dict() == {
            "resource_id": "resource_1",
            "amount": 12.5,
            "position": (4.0, 5.0),
        }

    def test_simulation_step_as_dict_extracts_agent_type_counts(self):
        step = SimulationStepModel(
            total_agents=5,
            agent_type_counts={"system": 2, "independent": 3},
        )
        result = step.as_dict()
        assert result["total_agents"] == 5
        assert result["system_agents"] == 2
        assert result["independent_agents"] == 3

    def test_simulation_step_as_dict_handles_missing_counts(self):
        step = SimulationStepModel(total_agents=0, agent_type_counts=None)
        result = step.as_dict()
        assert result["system_agents"] == 0
        assert result["independent_agents"] == 0

    def test_simulation_step_lineage_diversity_aliases_genetic_diversity(self):
        step = SimulationStepModel(genetic_diversity=0.4)
        assert step.lineage_diversity == 0.4
        result = step.as_dict()
        assert result["lineage_diversity"] == 0.4
        assert result["genetic_diversity"] == 0.4

        aliased = SimulationStepModel(lineage_diversity=0.25)
        assert aliased.genetic_diversity == 0.25
        assert aliased.lineage_diversity == 0.25


class TestMetricsForSimulationStep:
    def test_drops_canonical_key_and_keeps_column_alias(self):
        stored = metrics_for_simulation_step(
            {"total_agents": 3, "lineage_diversity": 0.5, "genetic_diversity": 0.5}
        )
        assert "lineage_diversity" not in stored
        assert stored["genetic_diversity"] == 0.5
        assert stored["total_agents"] == 3

    def test_copies_canonical_value_when_alias_missing(self):
        stored = metrics_for_simulation_step({"lineage_diversity": 0.75})
        assert stored["genetic_diversity"] == 0.75
        assert "lineage_diversity" not in stored


class TestSimulationStateLineageAlias:
    def test_fills_lineage_diversity_from_deprecated_alias(self):
        state = SimulationState(
            total_agents=1,
            system_agents=1,
            independent_agents=0,
            control_agents=0,
            total_resources=1.0,
            average_agent_resources=1.0,
            births=0,
            deaths=0,
            current_max_generation=0,
            resource_efficiency=1.0,
            resource_distribution_entropy=0.0,
            average_agent_health=1.0,
            average_agent_age=0.0,
            average_reward=0.0,
            combat_encounters=0,
            successful_attacks=0,
            resources_shared=0.0,
            genetic_diversity=0.6,
            dominant_genome_ratio=1.0,
            resources_consumed=0.0,
        )
        assert state.lineage_diversity == 0.6
        assert state.genetic_diversity == 0.6


class TestReprs:
    def test_experiment_repr(self):
        experiment = ExperimentModel(experiment_id="exp_1", name="trial", status="running")
        assert "exp_1" in repr(experiment)
        assert "trial" in repr(experiment)

    def test_simulation_repr(self):
        sim = Simulation(simulation_id="sim_1", status="done", parameters={}, simulation_db_path="x.db")
        assert "sim_1" in repr(sim)
        assert "done" in repr(sim)


def _agent_row(agent_id: str, simulation_id: str, genome_id: str) -> AgentModel:
    return AgentModel(
        simulation_id=simulation_id,
        agent_id=agent_id,
        birth_time=0,
        agent_type="system",
        position_x=0.0,
        position_y=0.0,
        initial_resources=1.0,
        starting_health=1.0,
        genome_id=genome_id,
        generation=0,
    )


class TestAgentModelGenomeUniqueness:
    """Schema uniqueness for (simulation_id, genome_id) on AgentModel."""

    def _session(self):
        engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(engine)
        session = sessionmaker(bind=engine)()
        return engine, session

    def test_duplicate_simulation_genome_id_raises_integrity_error(self):
        engine, session = self._session()
        try:
            session.add(
                Simulation(
                    simulation_id="sim_a",
                    parameters={},
                    simulation_db_path=":memory:",
                )
            )
            session.add(_agent_row("a1", "sim_a", "::1"))
            session.commit()

            session.add(_agent_row("a2", "sim_a", "::1"))
            with pytest.raises(IntegrityError):
                session.commit()
            session.rollback()
        finally:
            session.close()
            engine.dispose()

    def test_same_genome_id_allowed_across_simulations(self):
        engine, session = self._session()
        try:
            session.add(
                Simulation(
                    simulation_id="sim_a",
                    parameters={},
                    simulation_db_path=":memory:",
                )
            )
            session.add(
                Simulation(
                    simulation_id="sim_b",
                    parameters={},
                    simulation_db_path=":memory:",
                )
            )
            session.add(_agent_row("a1", "sim_a", "::1"))
            session.add(_agent_row("a2", "sim_b", "::1"))
            session.commit()

            rows = session.query(AgentModel).order_by(AgentModel.agent_id).all()
            assert [(row.agent_id, row.simulation_id, row.genome_id) for row in rows] == [
                ("a1", "sim_a", "::1"),
                ("a2", "sim_b", "::1"),
            ]
        finally:
            session.close()
            engine.dispose()
