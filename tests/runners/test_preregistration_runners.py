"""Each experiment runner writes preregistration.json before simulations start."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from farm.config import SimulationConfig
from farm.experiments.consensus.experiment import (
    ExperimentConfig,
    SweepConfig,
    record_consensus_preregistration,
)
from farm.experiments.veil_ceiling.experiment import MatrixConfig, run_matrix
from farm.provenance.preregistration import PREREGISTRATION_FILENAME, PreregistrationMismatchError
from farm.runners.batch_runner import BatchRunner
from farm.runners.cohort_runner import CohortRunner
from farm.runners.consensus_paradigms_experiment import ConsensusParadigmsExperiment
from farm.runners.evolution_experiment import EvolutionExperiment, EvolutionExperimentConfig
from farm.runners.experiment_runner import ExperimentRunner
from farm.runners.intrinsic_evolution_experiment import (
    IntrinsicEvolutionExperiment,
    IntrinsicEvolutionExperimentConfig,
    IntrinsicEvolutionPolicy,
)
from farm.runners.intrinsic_goals_experiment import IntrinsicGoalsExperiment, IntrinsicGoalsExperimentConfig
from farm.runners.intrinsic_threshold_experiment import (
    IntrinsicThresholdExperiment,
    IntrinsicThresholdExperimentConfig,
)
from farm.runners.parallel_experiment_runner import ParallelExperimentRunner


def _load_manifest(directory: str | Path) -> dict:
    path = Path(directory) / PREREGISTRATION_FILENAME
    assert path.is_file(), f"missing {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _mock_env():
    env = Mock()
    env.db = Mock()
    env.db.logger = Mock()
    env.db.logger.flush_all_buffers = Mock()
    env.agents = [Mock(), Mock()]
    return env


def test_experiment_runner_writes_manifest_before_simulation():
    with tempfile.TemporaryDirectory() as tmpdir:
        previous = os.getcwd()
        os.chdir(tmpdir)
        try:
            runner = ExperimentRunner(SimulationConfig(), "prereg_exp")
            seen = {}

            def _run_simulation(**kwargs):
                seen["exists"] = (Path(runner.results_dir) / PREREGISTRATION_FILENAME).is_file()
                return _mock_env()

            with patch("farm.runners.experiment_runner.run_simulation", side_effect=_run_simulation):
                runner.run_iterations(num_iterations=2, num_steps=1, run_analysis=False)

            assert seen["exists"] is True
            manifest = _load_manifest(runner.results_dir)
            assert manifest["runner"] == "ExperimentRunner"
            assert manifest["primary_endpoint"] is None
            assert manifest["seeds"] == [SimulationConfig().seed, SimulationConfig().seed + 1]

            out_path = Path(tmpdir) / "custom_out"
            with patch("farm.runners.experiment_runner.run_simulation", side_effect=_run_simulation):
                runner.run_iterations(num_iterations=1, num_steps=1, path=out_path, run_analysis=False)
            assert (out_path / PREREGISTRATION_FILENAME).is_file()
        finally:
            os.chdir(previous)


def test_parallel_experiment_runner_writes_manifest_before_simulation():
    runner = ParallelExperimentRunner(SimulationConfig(), "prereg_parallel", n_jobs=1)
    with tempfile.TemporaryDirectory() as tmpdir:
        seen = {}

        def _parallel_side_effect(*args, **kwargs):
            seen["exists"] = (Path(tmpdir) / PREREGISTRATION_FILENAME).is_file()
            return [_success_result()]

        with patch("farm.runners.parallel_experiment_runner.Parallel") as mock_parallel:
            mock_parallel.return_value = Mock(side_effect=lambda *_args, **_kwargs: _parallel_side_effect())
            with patch("farm.runners.parallel_experiment_runner.delayed", side_effect=lambda fn: fn):
                runner.run_iterations(num_iterations=1, num_steps=1, output_dir=tmpdir, seeds=[11])

        assert seen["exists"] is True
        manifest = _load_manifest(tmpdir)
        assert manifest["runner"] == "ParallelExperimentRunner"
        assert manifest["seeds"] == [11]
        assert manifest["primary_endpoint"] is None

        with tempfile.TemporaryDirectory() as fallback_dir:
            with patch("farm.runners.parallel_experiment_runner.Parallel") as mock_parallel:
                mock_parallel.return_value = Mock(return_value=[_success_result()])
                with patch("farm.runners.parallel_experiment_runner.delayed", side_effect=lambda fn: fn):
                    runner.run_iterations(num_iterations=1, num_steps=1, output_dir=fallback_dir)
            fallback = _load_manifest(fallback_dir)
            assert fallback["seeds"] == [SimulationConfig().seed]

        zero_config = SimulationConfig()
        zero_config.seed = 0
        zero_runner = ParallelExperimentRunner(zero_config, "prereg_parallel_zero", n_jobs=1)
        with tempfile.TemporaryDirectory() as zero_dir:
            with patch("farm.runners.parallel_experiment_runner.Parallel") as mock_parallel:
                mock_parallel.return_value = Mock(return_value=[_success_result()])
                with patch("farm.runners.parallel_experiment_runner.delayed", side_effect=lambda fn: fn):
                    zero_runner.run_iterations(num_iterations=1, num_steps=1, output_dir=zero_dir)
            assert _load_manifest(zero_dir)["seeds"] == [None]


def _success_result():
    return {"success": True, "final_system_agents": 1}


def test_batch_runner_writes_manifest_before_simulation():
    runner = BatchRunner(SimulationConfig())
    runner.add_parameter_variation("max_steps", [3, 4])
    with tempfile.TemporaryDirectory() as tmpdir:
        previous = os.getcwd()
        os.chdir(tmpdir)
        seen = {}

        def _map(fn, args):
            batch_dirs = list(Path("batch_results").glob("prereg_batch_*"))
            seen["exists"] = bool(batch_dirs) and (batch_dirs[0] / PREREGISTRATION_FILENAME).is_file()
            return [None] * len(args)

        try:
            with patch("farm.runners.batch_runner.Pool") as mock_pool:
                mock_pool.return_value.__enter__.return_value.map.side_effect = _map
                with patch("farm.runners.batch_runner.configure_logging"):
                    with patch.object(runner, "_save_results"):
                        runner.run(experiment_name="prereg_batch", num_steps=2)
            assert seen["exists"] is True
            batch_dir = next(Path("batch_results").glob("prereg_batch_*"))
            manifest = _load_manifest(batch_dir)
            assert manifest["runner"] == "BatchRunner"
            assert manifest["arms"] == [{"max_steps": 3}, {"max_steps": 4}]
            assert manifest["seeds"] == [SimulationConfig().seed, SimulationConfig().seed]
        finally:
            os.chdir(previous)


def test_evolution_experiment_writes_manifest_before_rng_and_simulation():
    with tempfile.TemporaryDirectory() as output_dir:
        seen = {}

        def evaluator(candidate, candidate_config, generation, member_index):
            seen["exists"] = (Path(output_dir) / PREREGISTRATION_FILENAME).is_file()
            return 1.0, {"member": member_index}

        config = EvolutionExperimentConfig(
            num_generations=1,
            population_size=2,
            num_steps_per_candidate=1,
            seed=3,
            output_dir=output_dir,
        )
        EvolutionExperiment(SimulationConfig(), config).run(fitness_evaluator=evaluator)
        assert seen["exists"] is True
        manifest = _load_manifest(output_dir)
        assert manifest["runner"] == "EvolutionExperiment"
        assert manifest["primary_endpoint"] is None
        assert manifest["seeds"] == [3]


def test_cohort_runner_writes_manifest_before_seed_runs():
    with tempfile.TemporaryDirectory() as output_dir:
        seen = {}

        def fake_run(self, fitness_evaluator=None, **kwargs):
            seen["kwargs"] = kwargs
            seen["exists"] = (Path(output_dir) / PREREGISTRATION_FILENAME).is_file()
            result = Mock()
            result.best_candidate.fitness = 1.0
            result.generation_summaries = []
            result.converged = False
            result.convergence_reason = None
            result.generation_of_convergence = None
            return result

        template = EvolutionExperimentConfig(
            num_generations=1,
            population_size=2,
            num_steps_per_candidate=1,
        )
        with patch.object(EvolutionExperiment, "run", fake_run):
            CohortRunner(
                SimulationConfig(),
                template,
                seeds=[4, 5],
                output_dir=output_dir,
                primary_endpoint="best_fitness",
                planned_analysis="paired_ttest",
                correction_method="holm_adjust",
            ).run()

        assert seen["exists"] is True
        assert seen["kwargs"]["primary_endpoint"] == "best_fitness"
        assert seen["kwargs"]["planned_analysis"] == "paired_ttest"
        assert seen["kwargs"]["correction_method"] == "holm_adjust"
        manifest = _load_manifest(output_dir)
        assert manifest["runner"] == "CohortRunner"
        assert manifest["seeds"] == [4, 5]
        assert manifest["primary_endpoint"] == "best_fitness"


def test_intrinsic_evolution_writes_manifest_before_simulation():
    with tempfile.TemporaryDirectory() as output_dir:
        seen = {}

        def _run_simulation(**kwargs):
            seen["exists"] = (Path(output_dir) / PREREGISTRATION_FILENAME).is_file()
            env = Mock()
            env.agents = []
            env.alive_agent_objects = []
            return env

        cfg = IntrinsicEvolutionExperimentConfig(num_steps=1, snapshot_interval=1, output_dir=output_dir, seed=8)
        with patch(
            "farm.runners.intrinsic_evolution_experiment.run_simulation",
            side_effect=_run_simulation,
        ):
            try:
                IntrinsicEvolutionExperiment(SimulationConfig(), cfg).run()
            except Exception:
                # The stub environment is intentionally incomplete; the assertion
                # below only requires that the manifest existed before simulation.
                pass

        assert seen.get("exists") is True
        manifest = _load_manifest(output_dir)
        assert manifest["runner"] == "IntrinsicEvolutionExperiment"
        assert manifest["primary_endpoint"] == "final_population"
        assert manifest["seeds"] == [8]
        assert manifest["parameters"]["simulation_seed"] == 8
        assert manifest["parameters"]["policy_seed"] == 8


def test_intrinsic_evolution_records_policy_seed_separately():
    with tempfile.TemporaryDirectory() as output_dir:
        def _run_simulation(**kwargs):
            raise RuntimeError("stop after preregistration")

        cfg = IntrinsicEvolutionExperimentConfig(
            num_steps=1,
            snapshot_interval=1,
            output_dir=output_dir,
            seed=8,
            policy=IntrinsicEvolutionPolicy(seed=99),
        )
        with patch(
            "farm.runners.intrinsic_evolution_experiment.run_simulation",
            side_effect=_run_simulation,
        ):
            with pytest.raises(RuntimeError, match="stop after preregistration"):
                IntrinsicEvolutionExperiment(SimulationConfig(), cfg).run()

        manifest = _load_manifest(output_dir)
        assert manifest["seeds"] == [8]
        assert manifest["parameters"]["simulation_seed"] == 8
        assert manifest["parameters"]["policy_seed"] == 99
        assert manifest["parameters"]["policy"]["inheritance_mode"] == "baldwinian"
        assert "initial_conditions" in manifest["parameters"]


def test_intrinsic_evolution_records_base_config_fallback_seed():
    with tempfile.TemporaryDirectory() as output_dir:
        def _run_simulation(**kwargs):
            raise RuntimeError("stop after preregistration")

        base = SimulationConfig()
        base.seed = 21
        cfg = IntrinsicEvolutionExperimentConfig(
            num_steps=1,
            snapshot_interval=1,
            output_dir=output_dir,
            seed=None,
        )
        with patch(
            "farm.runners.intrinsic_evolution_experiment.run_simulation",
            side_effect=_run_simulation,
        ):
            with pytest.raises(RuntimeError, match="stop after preregistration"):
                IntrinsicEvolutionExperiment(base, cfg).run()

        manifest = _load_manifest(output_dir)
        assert manifest["seeds"] == [21]
        assert manifest["parameters"]["simulation_seed"] == 21


def test_intrinsic_goals_writes_manifest_before_simulation():
    with tempfile.TemporaryDirectory() as output_dir:
        seen = {}

        def _run_simulation(**kwargs):
            seen["exists"] = (Path(output_dir) / PREREGISTRATION_FILENAME).is_file()
            raise RuntimeError("stop after preregistration")

        cfg = IntrinsicGoalsExperimentConfig(num_steps=1, seed=2, output_dir=output_dir, num_replicates=1)
        with patch("farm.runners.intrinsic_goals_experiment.run_simulation", side_effect=_run_simulation):
            with pytest.raises(RuntimeError, match="stop after preregistration"):
                IntrinsicGoalsExperiment(SimulationConfig(), cfg).run()

        assert seen["exists"] is True
        manifest = _load_manifest(output_dir)
        assert manifest["runner"] == "IntrinsicGoalsExperiment"
        assert manifest["planned_analysis"] == "paired_ttest"
        assert manifest["arms"] == [
            "uniform",
            "shared",
            "unique",
            "random",
            "no_learning",
        ]
        assert manifest["seeds"] == [2]


def test_intrinsic_threshold_writes_manifest_before_simulation():
    with tempfile.TemporaryDirectory() as output_dir:
        seen = {}

        def _run_simulation(**kwargs):
            seen["exists"] = (Path(output_dir) / PREREGISTRATION_FILENAME).is_file()
            raise RuntimeError("stop after preregistration")

        cfg = IntrinsicThresholdExperimentConfig(
            num_steps=2,
            seeds=(1,),
            output_dir=output_dir,
            families=("ecological_productivity",),
            protocols=("sweep",),
            driver_levels={"ecological_productivity": (0.05,)},
        )
        with patch(
            "farm.runners.intrinsic_threshold_experiment.run_simulation",
            side_effect=_run_simulation,
        ):
            with pytest.raises(RuntimeError, match="stop after preregistration"):
                IntrinsicThresholdExperiment(SimulationConfig(), cfg).run()

        assert seen["exists"] is True
        manifest = _load_manifest(output_dir)
        assert manifest["runner"] == "IntrinsicThresholdExperiment"
        assert manifest["seeds"] == [1]
        assert "healthy_drivers" in manifest["parameters"]
        assert "degraded_drivers" in manifest["parameters"]


def test_consensus_runner_writes_manifest_before_trials():
    with tempfile.TemporaryDirectory() as output_dir:
        seen = {}

        def _run_trials(config):
            seen["exists"] = (Path(output_dir) / "results" / PREREGISTRATION_FILENAME).is_file()
            raise RuntimeError("stop after preregistration")

        experiment = ConsensusParadigmsExperiment(output_dir=output_dir)
        with patch("farm.runners.consensus_paradigms_experiment.run_trials", side_effect=_run_trials):
            with pytest.raises(RuntimeError, match="stop after preregistration"):
                experiment.run(trials=2, voters=20, candidates=4, notarize=False)

        assert seen["exists"] is True
        manifest = _load_manifest(Path(output_dir) / "results")
        assert manifest["runner"] == "ConsensusParadigmsExperiment"
        assert manifest["primary_endpoint"] == ["minority_welfare", "total_welfare"]
        assert manifest["planned_analysis"] == "wilcoxon_signed_rank"
        assert manifest["correction_method"] == "holm_adjust"


def test_consensus_runner_records_constrained_arm_when_enabled():
    with tempfile.TemporaryDirectory() as output_dir:
        def _run_trials(config):
            raise RuntimeError("stop after preregistration")

        experiment = ConsensusParadigmsExperiment(output_dir=output_dir)
        with patch("farm.runners.consensus_paradigms_experiment.run_trials", side_effect=_run_trials):
            with pytest.raises(RuntimeError, match="stop after preregistration"):
                experiment.run(trials=2, voters=20, candidates=4, notarize=False, include_constrained=True)

        manifest = _load_manifest(Path(output_dir) / "results")
        assert "constrained_individual" in manifest["arms"]


def test_consensus_cli_helper_records_lambda_endpoints(tmp_path):
    config = ExperimentConfig(trials=2, voters=20, candidates=4, seed=0, lambda_correlated=True)
    record_consensus_preregistration(tmp_path, runner="consensus_experiment", config=config)
    manifest = _load_manifest(tmp_path)
    assert manifest["primary_endpoint"] == ["minority_welfare", "total_welfare", "lambda_winner"]
    assert manifest["parameters"]["voting"] == "sincere"
    assert manifest["parameters"]["lambda_cap"] == 0.25


def test_consensus_sweep_hashes_voting_and_lambda_cap(tmp_path):
    sweep = SweepConfig(
        base=ExperimentConfig(
            trials=2,
            voters=20,
            candidates=4,
            seed=0,
            voting="abandon_trailing",
            lambda_cap=0.1,
        ),
        populations=["two_cluster"],
        candidate_counts=(4,),
    )
    record_consensus_preregistration(tmp_path, runner="consensus_sweep", sweep=sweep)
    manifest = _load_manifest(tmp_path)
    assert manifest["parameters"]["voting"] == "abandon_trailing"
    assert manifest["parameters"]["lambda_cap"] == 0.1


def test_veil_matrix_writes_manifest_before_simulation(tmp_path):
    seen = {}

    def _pool(*_args, **_kwargs):
        seen["exists"] = (tmp_path / PREREGISTRATION_FILENAME).is_file()
        raise RuntimeError("stop after preregistration")

    matrix = MatrixConfig(
        seeds=(1,),
        condition_names=("C0",),
        include_robustness=False,
        train_ticks=2,
        eval_ticks=1,
        window_ticks=1,
        workers=1,
    )
    with patch("farm.experiments.veil_ceiling.experiment.ProcessPoolExecutor", side_effect=_pool):
        with pytest.raises(RuntimeError, match="stop after preregistration"):
            run_matrix(matrix, tmp_path, progress=None, resume=False)

    assert seen["exists"] is True
    manifest = _load_manifest(tmp_path)
    assert manifest["runner"] == "veil_ceiling"
    assert manifest["primary_endpoint"] == "delta_true"
    assert manifest["planned_analysis"] == "bootstrap_ci"
    assert manifest["seeds"] == [1]
    assert "world" in manifest["parameters"]
    assert "learner" in manifest["parameters"]
    assert "conditions" in manifest["parameters"]


def test_runner_resume_mismatch_is_refused(tmp_path):
    config = EvolutionExperimentConfig(
        num_generations=1,
        population_size=2,
        num_steps_per_candidate=1,
        seed=1,
        output_dir=str(tmp_path),
    )
    experiment = EvolutionExperiment(SimulationConfig(), config)
    experiment.run(fitness_evaluator=lambda *args, **kwargs: (1.0, {}))
    mismatched = EvolutionExperimentConfig(
        num_generations=1,
        population_size=2,
        num_steps_per_candidate=1,
        seed=99,
        output_dir=str(tmp_path),
    )
    with pytest.raises(PreregistrationMismatchError, match="preregistration mismatch"):
        EvolutionExperiment(SimulationConfig(), mismatched).run(
            fitness_evaluator=lambda *args, **kwargs: (1.0, {})
        )
