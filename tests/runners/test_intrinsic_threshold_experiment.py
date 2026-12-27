"""Tests for the intrinsic-evolution threshold experiment runner."""

from __future__ import annotations

import json
import os
import random
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from farm.analysis.intrinsic_thresholds import mean_nearest_neighbor_distance
from farm.config import SimulationConfig
from farm.core.agent.config.component_configs import ReproductionConfig
from farm.runners.intrinsic_threshold_experiment import (
    DRIVER_FAMILIES,
    IntrinsicThresholdExperiment,
    IntrinsicThresholdExperimentConfig,
    active_habitat_node_count,
    apply_allee_gate,
    apply_habitat_fragmentation,
    community_mix_counts,
    hysteresis_phase,
    split_population,
)
from farm.runners.replication import DEFAULT_EXPERIMENT_SEEDS, MIN_RECOMMENDED_REPLICATES
from scripts import run_intrinsic_threshold_experiment as cli_mod


def test_split_population_covers_three_types():
    assert split_population(9) == (3, 3, 3)
    assert split_population(10) == (4, 3, 3)
    assert sum(split_population(7)) == 7


def test_community_mix_counts_respect_control_fraction():
    system, independent, control = community_mix_counts(20, 0.5)
    assert control == 10
    assert system + independent + control == 20
    _, _, none = community_mix_counts(12, 0.0)
    assert none == 0
    _, _, all_control = community_mix_counts(12, 1.0)
    assert all_control == 12


def test_hysteresis_phase_thirds():
    assert hysteresis_phase(0, 9) == "healthy"
    assert hysteresis_phase(3, 9) == "degraded"
    assert hysteresis_phase(8, 9) == "restored"


def test_config_rejects_unknown_family():
    with pytest.raises(ValueError):
        IntrinsicThresholdExperimentConfig(families=("not_a_family",))


def test_config_rejects_negative_allee_census():
    with pytest.raises(ValueError):
        IntrinsicThresholdExperimentConfig(allee_census=-1)


def test_allee_gate_blocks_reproduction_below_census():
    agents = [
        SimpleNamespace(
            config=SimpleNamespace(reproduction=ReproductionConfig(reproduction_chance=0.5)),
            get_component=None,
        )
        for _ in range(2)
    ]
    env = SimpleNamespace(
        alive_agent_objects=agents,
        config=SimpleNamespace(agent_behavior=SimpleNamespace(reproduction_chance=0.5)),
    )
    apply_allee_gate(env, 5)
    assert all(agent.config.reproduction.reproduction_chance == 0.0 for agent in agents)

    env.alive_agent_objects = agents + [
        SimpleNamespace(
            config=SimpleNamespace(reproduction=ReproductionConfig(reproduction_chance=0.0)),
            get_component=None,
        )
        for _ in range(3)
    ]
    apply_allee_gate(env, 5)
    assert all(
        agent.config.reproduction.reproduction_chance == 0.5
        for agent in env.alive_agent_objects
    )


def test_active_habitat_node_count_falls_with_fragmentation():
    assert active_habitat_node_count(8, 0.0) == 8
    assert active_habitat_node_count(8, 0.5) == 5
    assert active_habitat_node_count(8, 1.0) == 2
    assert active_habitat_node_count(8, 1.0) < active_habitat_node_count(8, 0.25)


def test_apply_habitat_fragmentation_increases_isolation():
    rng_layout = random.Random(0)
    resources = [
        SimpleNamespace(position=(rng_layout.uniform(0, 50), rng_layout.uniform(0, 50)))
        for _ in range(16)
    ]
    env = SimpleNamespace(
        resources=resources,
        width=50.0,
        height=50.0,
        resource_manager=None,
        spatial_index=None,
        alive_agent_objects=[],
    )
    before_nn = mean_nearest_neighbor_distance(
        [tuple(r.position) for r in env.resources]
    )
    mild = apply_habitat_fragmentation(env, 0.25, random.Random(1))
    mild_nn = mean_nearest_neighbor_distance(
        [tuple(r.position) for r in env.resources]
    )
    assert mild["n_patches"] >= 2
    assert mild["n_active"] == active_habitat_node_count(16, 0.25)
    assert len(env.resources) == int(mild["n_active"])
    assert mild_nn < before_nn

    severe = apply_habitat_fragmentation(env, 1.0, random.Random(3))
    assert severe["n_active"] == active_habitat_node_count(16, 1.0)
    assert len(env.resources) == int(severe["n_active"])
    assert severe["n_active"] < mild["n_active"]

    restored = apply_habitat_fragmentation(env, 0.0, random.Random(2))
    restored_nn = mean_nearest_neighbor_distance(
        [tuple(r.position) for r in env.resources]
    )
    assert restored["n_patches"] == 1.0
    assert restored["n_active"] == 16
    assert len(env.resources) == 16
    assert restored_nn == pytest.approx(before_nn)


def test_planned_cells_include_sweep_and_hysteresis():
    config = IntrinsicThresholdExperimentConfig(
        families=("ecological_productivity", "population_mvp"),
        protocols=("sweep", "hysteresis"),
        seeds=(1, 2),
        driver_levels={
            "ecological_productivity": (0.05, 0.15),
            "population_mvp": (6.0, 12.0),
        },
    )
    experiment = IntrinsicThresholdExperiment(
        SimulationConfig.from_centralized_config(environment="testing"),
        config,
    )
    cells = experiment.planned_cells()
    sweep = [c for c in cells if c["protocol"] == "sweep"]
    hysteresis = [c for c in cells if c["protocol"] == "hysteresis"]
    assert len(sweep) == 8  # 2 families * 2 levels * 2 seeds
    # MVP has no hysteresis arm; productivity contributes 3 phases * 2 seeds.
    assert len(hysteresis) == 6
    assert all(c["family"] == "ecological_productivity" for c in hysteresis)


def _stub_run_simulation(*, num_agents: int = 6, num_steps: int = 4, crash: bool = False):
    def _side_effect(**kwargs):
        on_ready = kwargs.get("on_environment_ready")
        on_step_end = kwargs.get("on_step_end")
        resources = [
            SimpleNamespace(position=(float(i), float(i)), amount=5.0)
            for i in range(8)
        ]
        agents = [
            SimpleNamespace(
                agent_id=str(i),
                agent_type=["system", "independent", "control"][i % 3],
                hyperparameter_chromosome=None,
            )
            for i in range(num_agents)
        ]
        env = SimpleNamespace(
            alive_agent_objects=agents,
            resources=resources,
            width=25.0,
            height=25.0,
            config=kwargs["config"],
            resource_manager=None,
            spatial_index=None,
            intrinsic_evolution_policy=None,
            intrinsic_evolution_rng=None,
            inheritance_telemetry=None,
        )
        if on_ready is not None:
            on_ready(env)
        steps = kwargs.get("num_steps", num_steps)
        for step in range(steps):
            if crash and step == steps - 1:
                env.alive_agent_objects = []
            if on_step_end is not None:
                on_step_end(env, step)
        return env

    return _side_effect


def test_runner_writes_summary_with_mocked_simulation():
    with tempfile.TemporaryDirectory() as tmp:
        config = IntrinsicThresholdExperimentConfig(
            num_steps=4,
            seeds=(42,),
            output_dir=tmp,
            families=("ecological_productivity",),
            protocols=("sweep",),
            driver_levels={"ecological_productivity": (0.05, 0.15)},
        )
        experiment = IntrinsicThresholdExperiment(
            SimulationConfig.from_centralized_config(environment="testing"),
            config,
        )
        with patch(
            "farm.runners.intrinsic_threshold_experiment.run_simulation",
            side_effect=_stub_run_simulation(num_agents=6, num_steps=4),
        ):
            result = experiment.run()

        assert len(result.runs) == 2
        assert all(run.persisted for run in result.runs)
        summary_path = os.path.join(tmp, "intrinsic_threshold_summary.json")
        assert os.path.exists(summary_path)
        with open(summary_path, encoding="utf-8") as handle:
            payload = json.load(handle)
        assert payload["n_runs"] == 2
        assert "ecological_productivity" in payload["family_summaries"]
        assert result.low_replication_warning is not None
        assert "recommended minimum of 5" in payload["low_replication_warning"]
        trajectory = os.path.join(
            tmp,
            "ecological_productivity",
            "sweep",
            "constant",
            "driver_0p05",
            "seed_42",
            "threshold_trajectory.jsonl",
        )
        with open(trajectory, encoding="utf-8") as handle:
            first = json.loads(handle.readline())
        assert "total_resources" in first


def test_runner_raises_max_steps_to_requested_horizon():
    seen = {}

    def _capture(num_steps, config, **kwargs):
        seen["max_steps"] = config.max_steps
        seen["num_steps"] = num_steps
        return _stub_run_simulation(num_agents=6, num_steps=num_steps)(
            num_steps=num_steps, config=config, **kwargs
        )

    config = IntrinsicThresholdExperimentConfig(
        num_steps=250,
        seeds=(42,),
        output_dir=None,
        families=("ecological_productivity",),
        protocols=("sweep",),
        driver_levels={"ecological_productivity": (0.16,)},
    )
    base = SimulationConfig.from_centralized_config(environment="development")
    assert base.max_steps < 250
    experiment = IntrinsicThresholdExperiment(base, config)
    with patch(
        "farm.runners.intrinsic_threshold_experiment.run_simulation",
        side_effect=_capture,
    ):
        experiment.run()
    assert seen["num_steps"] == 250
    assert seen["max_steps"] >= 250


def test_runner_resume_reuses_completed_cell_metrics():
    with tempfile.TemporaryDirectory() as tmp:
        config = IntrinsicThresholdExperimentConfig(
            num_steps=4,
            seeds=(42,),
            output_dir=tmp,
            families=("ecological_productivity",),
            protocols=("sweep",),
            driver_levels={"ecological_productivity": (0.16,)},
        )
        experiment = IntrinsicThresholdExperiment(
            SimulationConfig.from_centralized_config(environment="testing"),
            config,
        )
        with patch(
            "farm.runners.intrinsic_threshold_experiment.run_simulation",
            side_effect=_stub_run_simulation(num_agents=6, num_steps=4),
        ):
            first = experiment.run()

        resumed = IntrinsicThresholdExperiment(
            SimulationConfig.from_centralized_config(environment="testing"),
            IntrinsicThresholdExperimentConfig(
                num_steps=4,
                seeds=(42,),
                output_dir=tmp,
                families=("ecological_productivity",),
                protocols=("sweep",),
                driver_levels={"ecological_productivity": (0.16,)},
                resume=True,
            ),
        )
        with patch(
            "farm.runners.intrinsic_threshold_experiment.run_simulation",
            side_effect=AssertionError("resume should not rerun a completed cell"),
        ):
            second = resumed.run()
        assert second.runs[0].final_population == first.runs[0].final_population
        assert second.runs[0].resource_series == first.runs[0].resource_series


def test_runner_marks_extinction_when_population_crashes():
    config = IntrinsicThresholdExperimentConfig(
        num_steps=3,
        seeds=(7,),
        output_dir=None,
        families=("population_mvp",),
        protocols=("sweep",),
        driver_levels={"population_mvp": (6.0,)},
    )
    experiment = IntrinsicThresholdExperiment(
        SimulationConfig.from_centralized_config(environment="testing"),
        config,
    )
    with patch(
        "farm.runners.intrinsic_threshold_experiment.run_simulation",
        side_effect=_stub_run_simulation(num_agents=6, num_steps=3, crash=True),
    ):
        result = experiment.run()
    assert result.runs[0].extinct is True
    assert result.runs[0].persisted is False
    assert result.runs[0].collapsed is True
    assert result.runs[0].final_population == 0


def test_cli_dry_run_prints_matrix(capsys):
    exit_code = cli_mod.main(
        [
            "--dry-run",
            "--families",
            "ecological_productivity",
            "--protocols",
            "sweep",
            "--productivity-levels",
            "0.05,0.15",
            "--seeds",
            "42",
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr()
    start = captured.out.rfind("\n{")
    assert start >= 0
    payload = json.loads(captured.out[start + 1 :])
    assert payload["n_cells"] == 2


def test_cli_smoke_overrides_matrix():
    parser = cli_mod._build_parser()
    args = parser.parse_args(["--smoke", "--output-dir", "experiments/tmp_thresholds"])
    config = cli_mod._config_from_args(args)
    assert config.num_steps == 12
    assert config.seeds == (42,)
    assert set(config.families) == {
        "ecological_productivity",
        "habitat_fragmentation",
    }
    experiment = IntrinsicThresholdExperiment(
        SimulationConfig.from_centralized_config(environment="testing"),
        config,
    )
    # 2 families * 2 levels * 1 seed sweep + 2 families * 3 hysteresis phases
    assert len(experiment.planned_cells()) == 10


def test_default_families_cover_article_threshold_types():
    assert "ecological_productivity" in DRIVER_FAMILIES
    assert "habitat_fragmentation" in DRIVER_FAMILIES
    assert "population_mvp" in DRIVER_FAMILIES
    assert "community_mix" in DRIVER_FAMILIES


def test_default_seeds_match_recommended_minimum():
    assert IntrinsicThresholdExperimentConfig().seeds == DEFAULT_EXPERIMENT_SEEDS
    assert len(DEFAULT_EXPERIMENT_SEEDS) == MIN_RECOMMENDED_REPLICATES
    args = cli_mod._build_parser().parse_args([])
    assert args.seeds == list(DEFAULT_EXPERIMENT_SEEDS)
    assert args.require_min_replicates is False


def test_threshold_low_seed_counts_warn_and_record_summary_field():
    for seeds in ((42,), (42, 7, 19)):
        with tempfile.TemporaryDirectory() as tmp:
            config = IntrinsicThresholdExperimentConfig(
                num_steps=3,
                seeds=seeds,
                output_dir=tmp,
                families=("ecological_productivity",),
                protocols=("sweep",),
                driver_levels={"ecological_productivity": (0.16,)},
            )
            experiment = IntrinsicThresholdExperiment(
                SimulationConfig.from_centralized_config(environment="testing"),
                config,
            )
            with patch("farm.runners.replication.logger") as mock_logger, patch(
                "farm.runners.intrinsic_threshold_experiment.run_simulation",
                side_effect=_stub_run_simulation(num_agents=6, num_steps=3),
            ):
                result = experiment.run()
            mock_logger.warning.assert_called()
            assert result.low_replication_warning is not None
            with open(os.path.join(tmp, "intrinsic_threshold_summary.json"), encoding="utf-8") as handle:
                payload = json.load(handle)
            assert "recommended minimum of 5" in payload["low_replication_warning"]


def test_threshold_recommended_seed_count_omits_warning():
    with tempfile.TemporaryDirectory() as tmp:
        config = IntrinsicThresholdExperimentConfig(
            num_steps=3,
            seeds=DEFAULT_EXPERIMENT_SEEDS,
            output_dir=tmp,
            families=("ecological_productivity",),
            protocols=("sweep",),
            driver_levels={"ecological_productivity": (0.16,)},
        )
        experiment = IntrinsicThresholdExperiment(
            SimulationConfig.from_centralized_config(environment="testing"),
            config,
        )
        with patch("farm.runners.replication.logger") as mock_logger, patch(
            "farm.runners.intrinsic_threshold_experiment.run_simulation",
            side_effect=_stub_run_simulation(num_agents=6, num_steps=3),
        ):
            result = experiment.run()
        mock_logger.warning.assert_not_called()
        assert result.low_replication_warning is None
        with open(os.path.join(tmp, "intrinsic_threshold_summary.json"), encoding="utf-8") as handle:
            payload = json.load(handle)
        assert payload["low_replication_warning"] is None


def test_threshold_require_min_replicates_rejects_low_seed_counts():
    config = IntrinsicThresholdExperimentConfig(
        num_steps=3,
        seeds=(42,),
        require_min_replicates=True,
        output_dir=None,
        families=("ecological_productivity",),
        protocols=("sweep",),
        driver_levels={"ecological_productivity": (0.16,)},
    )
    experiment = IntrinsicThresholdExperiment(
        SimulationConfig.from_centralized_config(environment="testing"),
        config,
    )
    with pytest.raises(ValueError, match="recommended minimum of 5"):
        experiment.run()


def test_threshold_require_min_replicates_allows_recommended_seed_count():
    config = IntrinsicThresholdExperimentConfig(
        num_steps=3,
        seeds=DEFAULT_EXPERIMENT_SEEDS,
        require_min_replicates=True,
        output_dir=None,
        families=("ecological_productivity",),
        protocols=("sweep",),
        driver_levels={"ecological_productivity": (0.16,)},
    )
    experiment = IntrinsicThresholdExperiment(
        SimulationConfig.from_centralized_config(environment="testing"),
        config,
    )
    with patch(
        "farm.runners.intrinsic_threshold_experiment.run_simulation",
        side_effect=_stub_run_simulation(num_agents=6, num_steps=3),
    ):
        result = experiment.run()
    assert len(result.runs) == len(DEFAULT_EXPERIMENT_SEEDS)
    assert result.low_replication_warning is None


def test_cli_require_min_replicates_fails_below_minimum(tmp_path):
    exit_code = cli_mod.main(
        [
            "--num-steps",
            "3",
            "--seeds",
            "42",
            "--require-min-replicates",
            "--families",
            "ecological_productivity",
            "--protocols",
            "sweep",
            "--productivity-levels",
            "0.16",
            "--environment",
            "testing",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert exit_code == 1
