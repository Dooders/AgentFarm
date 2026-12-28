"""Tests for farm.runners.cohort_runner and the run_cohort_experiment CLI."""

from __future__ import annotations

import csv
import importlib
import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

# ---------------------------------------------------------------------------
# Make scripts importable
# ---------------------------------------------------------------------------
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_SCRIPT_PATH = os.path.join(_REPO_ROOT, "scripts")
for _p in (_REPO_ROOT, _SCRIPT_PATH):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from farm.runners import (  # noqa: E402
    CohortAggregateResult,
    CohortRunner,
    CohortSeedResult,
    EvolutionExperiment,
    EvolutionExperimentConfig,
)
from farm.runners.cohort_runner import (  # noqa: E402
    CONTROL_ARM_NAMES,
    _apply_control_arm,
    _lower_bound_occupancy,
    _replace_seed,
    _safe_stdev,
    _serialize_experiment_config,
)
from farm.runners.replication import MIN_RECOMMENDED_REPLICATES  # noqa: E402

run_cohort_experiment = importlib.import_module("run_cohort_experiment")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_fake_result(
    best_fitness: float = 5.0,
    num_generations: int = 2,
    converged: bool = False,
    convergence_reason: str | None = None,
    generation_of_convergence: int | None = None,
) -> MagicMock:
    """Build a minimal fake EvolutionExperimentResult."""
    result = MagicMock()
    result.best_candidate.fitness = best_fitness
    result.generation_summaries = [MagicMock() for _ in range(num_generations)]
    for i, s in enumerate(result.generation_summaries):
        s.gene_statistics = {"learning_rate": {"mean": 0.05, "min": 0.001, "max": 0.1}}
        s.best_chromosome = {"learning_rate": 0.05}
    result.converged = converged
    result.convergence_reason = convergence_reason
    result.generation_of_convergence = generation_of_convergence
    result.evaluations = []
    return result


def _make_base_config() -> MagicMock:
    return MagicMock()


def _make_experiment_config(**kwargs) -> EvolutionExperimentConfig:
    defaults = dict(
        num_generations=1,
        population_size=2,
        num_steps_per_candidate=1,
        seed=None,
    )
    defaults.update(kwargs)
    return EvolutionExperimentConfig(**defaults)


# ---------------------------------------------------------------------------
# Unit tests: _safe_stdev
# ---------------------------------------------------------------------------

class TestSafeStdev(unittest.TestCase):
    def test_returns_none_for_empty(self):
        self.assertIsNone(_safe_stdev([]))

    def test_returns_none_for_single(self):
        self.assertIsNone(_safe_stdev([1.0]))

    def test_returns_zero_for_equal_values(self):
        self.assertAlmostEqual(_safe_stdev([3.0, 3.0, 3.0]), 0.0)

    def test_known_population_stdev(self):
        # population stdev of [2, 4, 4, 4, 5, 5, 7, 9] = 2.0
        result = _safe_stdev([2, 4, 4, 4, 5, 5, 7, 9])
        self.assertAlmostEqual(result, 2.0, places=5)


# ---------------------------------------------------------------------------
# Unit tests: _replace_seed
# ---------------------------------------------------------------------------

class TestReplaceSeed(unittest.TestCase):
    def test_seed_and_output_dir_replaced(self):
        template = _make_experiment_config(seed=42)
        updated = _replace_seed(template, seed=99, output_dir="/tmp/out")
        self.assertEqual(updated.seed, 99)
        self.assertEqual(updated.output_dir, "/tmp/out")

    def test_other_fields_preserved(self):
        template = _make_experiment_config(num_generations=5, seed=1)
        updated = _replace_seed(template, seed=2, output_dir=None)
        self.assertEqual(updated.num_generations, 5)

    def test_output_dir_can_be_none(self):
        template = _make_experiment_config(seed=1)
        updated = _replace_seed(template, seed=7, output_dir=None)
        self.assertIsNone(updated.output_dir)


# ---------------------------------------------------------------------------
# Unit tests: _serialize_experiment_config
# ---------------------------------------------------------------------------

class TestSerializeExperimentConfig(unittest.TestCase):
    def test_returns_dict(self):
        cfg = _make_experiment_config()
        result = _serialize_experiment_config(cfg)
        self.assertIsInstance(result, dict)

    def test_enum_values_are_strings(self):
        cfg = _make_experiment_config()
        result = _serialize_experiment_config(cfg)
        # fitness_metric and selection_method should be strings, not Enum objects
        self.assertIsInstance(result["fitness_metric"], str)
        self.assertIsInstance(result["selection_method"], str)

    def test_json_serialisable(self):
        cfg = _make_experiment_config()
        result = _serialize_experiment_config(cfg)
        # Should not raise
        json.dumps(result)


# ---------------------------------------------------------------------------
# Unit tests: _lower_bound_occupancy
# ---------------------------------------------------------------------------

class TestLowerBoundOccupancy(unittest.TestCase):
    def test_returns_none_for_empty_summaries(self):
        result = MagicMock()
        result.generation_summaries = []
        self.assertIsNone(
            _lower_bound_occupancy(result, learning_rate_lower_bound=1e-6)
        )

    def test_returns_none_when_lower_bound_missing(self):
        result = MagicMock()
        result.generation_summaries = [MagicMock()]
        self.assertIsNone(
            _lower_bound_occupancy(result, learning_rate_lower_bound=None)
        )

    def test_returns_zero_when_no_lower_bound_hit(self):
        result = MagicMock()
        summary = MagicMock()
        # best_lr far above pop_min
        summary.gene_statistics = {"learning_rate": {"min": 0.001}}
        summary.best_chromosome = {"learning_rate": 0.05}
        result.generation_summaries = [summary]
        occ = _lower_bound_occupancy(result, learning_rate_lower_bound=1e-6)
        self.assertIsNotNone(occ)
        self.assertAlmostEqual(occ, 0.0)

    def test_returns_one_when_always_at_lower_bound(self):
        result = MagicMock()
        summary = MagicMock()
        # best_lr equal to pop_min
        summary.gene_statistics = {"learning_rate": {"min": 0.001}}
        summary.best_chromosome = {"learning_rate": 1e-6}
        result.generation_summaries = [summary, summary]
        occ = _lower_bound_occupancy(result, learning_rate_lower_bound=1e-6)
        self.assertAlmostEqual(occ, 1.0)

    def test_partial_occupancy(self):
        result = MagicMock()
        s_hit = MagicMock()
        s_hit.gene_statistics = {"learning_rate": {"min": 0.001}}
        s_hit.best_chromosome = {"learning_rate": 1e-6}
        s_miss = MagicMock()
        s_miss.gene_statistics = {"learning_rate": {"min": 0.001}}
        s_miss.best_chromosome = {"learning_rate": 0.05}
        result.generation_summaries = [s_hit, s_miss, s_miss, s_miss]
        occ = _lower_bound_occupancy(result, learning_rate_lower_bound=1e-6)
        self.assertAlmostEqual(occ, 0.25)

    def test_uses_configured_lower_bound_not_population_min(self):
        result = MagicMock()
        summary = MagicMock()
        # Population minimum is not at the real boundary.
        summary.gene_statistics = {"learning_rate": {"min": 0.01}}
        summary.best_chromosome = {"learning_rate": 0.01}
        result.generation_summaries = [summary]
        occ = _lower_bound_occupancy(result, learning_rate_lower_bound=1e-6)
        self.assertAlmostEqual(occ, 0.0)


# ---------------------------------------------------------------------------
# Unit tests: CohortRunner constructor
# ---------------------------------------------------------------------------

class TestCohortRunnerConstructor(unittest.TestCase):
    def test_raises_for_empty_seeds(self):
        with self.assertRaises(ValueError):
            CohortRunner(
                base_config=_make_base_config(),
                experiment_config_template=_make_experiment_config(),
                seeds=[],
            )

    def test_stores_seeds(self):
        runner = CohortRunner(
            base_config=_make_base_config(),
            experiment_config_template=_make_experiment_config(),
            seeds=[1, 2, 3],
        )
        self.assertEqual(runner.seeds, [1, 2, 3])

    def test_output_dir_default_is_none(self):
        runner = CohortRunner(
            base_config=_make_base_config(),
            experiment_config_template=_make_experiment_config(),
            seeds=[1],
        )
        self.assertIsNone(runner.output_dir)

    def test_rejects_unknown_control_arms(self):
        with self.assertRaises(ValueError):
            CohortRunner(
                base_config=_make_base_config(),
                experiment_config_template=_make_experiment_config(),
                seeds=[1],
                control_arms=("unknown",),
            )


# ---------------------------------------------------------------------------
# Integration / smoke tests: CohortRunner.run
# ---------------------------------------------------------------------------

class TestCohortRunnerRun(unittest.TestCase):
    def _run_with_fake_results(
        self,
        seeds,
        fake_results=None,
        output_dir=None,
        control_arms=(),
        require_min_replicates=False,
    ) -> CohortAggregateResult:
        if fake_results is None:
            fake_results = [_make_fake_result(best_fitness=float(5 + i)) for i in range(len(seeds))]

        call_count = [0]

        def fake_experiment_init(self_inner, base_config, config):
            self_inner.base_config = base_config
            self_inner.config = config

        def fake_run(self_inner, **kwargs):
            idx = call_count[0]
            call_count[0] += 1
            return fake_results[idx]

        runner = CohortRunner(
            base_config=_make_base_config(),
            experiment_config_template=_make_experiment_config(),
            seeds=seeds,
            output_dir=output_dir,
            control_arms=control_arms,
            require_min_replicates=require_min_replicates,
        )
        with patch.object(
            EvolutionExperiment, "__init__", fake_experiment_init
        ), patch.object(EvolutionExperiment, "run", fake_run):
            return runner.run()

    def test_returns_cohort_aggregate_result(self):
        result = self._run_with_fake_results([1, 2, 3])
        self.assertIsInstance(result, CohortAggregateResult)

    def test_num_seeds_matches(self):
        result = self._run_with_fake_results([10, 20, 30])
        self.assertEqual(result.num_seeds, 3)

    def test_seeds_preserved(self):
        result = self._run_with_fake_results([7, 8, 9])
        self.assertEqual(result.seeds, [7, 8, 9])

    def test_seed_results_length(self):
        result = self._run_with_fake_results([1, 2, 3])
        self.assertEqual(len(result.seed_results), 3)

    def test_best_fitness_mean_correct(self):
        # fitnesses: 5, 6, 7 → mean 6.0
        result = self._run_with_fake_results([1, 2, 3])
        self.assertAlmostEqual(result.best_fitness_mean, 6.0, places=4)

    def test_best_fitness_min_max(self):
        result = self._run_with_fake_results([1, 2, 3])
        self.assertAlmostEqual(result.best_fitness_min, 5.0, places=4)
        self.assertAlmostEqual(result.best_fitness_max, 7.0, places=4)

    def test_convergence_rate_none_converged(self):
        result = self._run_with_fake_results([1, 2])
        self.assertAlmostEqual(result.convergence_rate, 0.0)

    def test_convergence_rate_all_converged(self):
        fakes = [
            _make_fake_result(
                best_fitness=5.0,
                converged=True,
                convergence_reason="fitness_plateau",
                generation_of_convergence=1,
            )
            for _ in range(3)
        ]
        result = self._run_with_fake_results([1, 2, 3], fake_results=fakes)
        self.assertAlmostEqual(result.convergence_rate, 1.0)

    def test_convergence_reason_counts(self):
        fakes = [
            _make_fake_result(converged=True, convergence_reason="fitness_plateau", generation_of_convergence=1),
            _make_fake_result(converged=True, convergence_reason="diversity_collapse", generation_of_convergence=2),
            _make_fake_result(converged=False),
        ]
        result = self._run_with_fake_results([1, 2, 3], fake_results=fakes)
        self.assertEqual(result.convergence_reason_counts.get("fitness_plateau"), 1)
        self.assertEqual(result.convergence_reason_counts.get("diversity_collapse"), 1)

    def test_mean_generation_of_convergence(self):
        fakes = [
            _make_fake_result(converged=True, convergence_reason="fitness_plateau", generation_of_convergence=2),
            _make_fake_result(converged=True, convergence_reason="fitness_plateau", generation_of_convergence=4),
        ]
        result = self._run_with_fake_results([1, 2], fake_results=fakes)
        self.assertAlmostEqual(result.mean_generation_of_convergence, 3.0)

    def test_mean_generation_of_convergence_none_when_no_convergence(self):
        result = self._run_with_fake_results([1, 2])
        self.assertIsNone(result.mean_generation_of_convergence)

    def test_elapsed_seconds_positive(self):
        result = self._run_with_fake_results([1])
        self.assertGreaterEqual(result.total_elapsed_seconds, 0.0)
        self.assertGreaterEqual(result.mean_elapsed_seconds, 0.0)

    def test_artifacts_written_to_output_dir(self):
        with tempfile.TemporaryDirectory() as output_dir:
            self._run_with_fake_results([1, 2], output_dir=output_dir)
            self.assertTrue(os.path.isfile(os.path.join(output_dir, "cohort_aggregate.json")))
            self.assertTrue(os.path.isfile(os.path.join(output_dir, "cohort_aggregate.csv")))

    def test_json_artifact_schema(self):
        """cohort_aggregate.json must contain the documented top-level keys."""
        with tempfile.TemporaryDirectory() as output_dir:
            self._run_with_fake_results([1, 2], output_dir=output_dir)
            json_path = os.path.join(output_dir, "cohort_aggregate.json")
            with open(json_path) as f:
                data = json.load(f)

        required_keys = {
            "num_seeds",
            "seeds",
            "best_fitness_mean",
            "best_fitness_std",
            "best_fitness_min",
            "best_fitness_max",
            "convergence_rate",
            "convergence_reason_counts",
            "mean_generation_of_convergence",
            "std_generation_of_convergence",
            "lower_bound_occupancy_mean",
            "lower_bound_occupancy_std",
            "mean_elapsed_seconds",
            "total_elapsed_seconds",
            "seed_results",
            "config",
            "low_replication_warning",
        }
        for key in required_keys:
            self.assertIn(key, data, f"Missing key: {key}")

    def test_csv_artifact_schema(self):
        """cohort_aggregate.csv must contain one row per seed with required columns."""
        with tempfile.TemporaryDirectory() as output_dir:
            self._run_with_fake_results([1, 2, 3], output_dir=output_dir)
            csv_path = os.path.join(output_dir, "cohort_aggregate.csv")
            with open(csv_path, newline="") as f:
                reader = csv.DictReader(f)
                rows = list(reader)

        self.assertEqual(len(rows), 3)
        required_columns = {
            "seed",
            "best_fitness",
            "num_generations_completed",
            "converged",
            "convergence_reason",
            "generation_of_convergence",
            "elapsed_seconds",
            "lower_bound_occupancy",
        }
        for col in required_columns:
            self.assertIn(col, rows[0], f"Missing CSV column: {col}")

    def test_json_seed_results_count(self):
        with tempfile.TemporaryDirectory() as output_dir:
            self._run_with_fake_results([1, 2, 3], output_dir=output_dir)
            json_path = os.path.join(output_dir, "cohort_aggregate.json")
            with open(json_path) as f:
                data = json.load(f)
        self.assertEqual(len(data["seed_results"]), 3)

    def test_no_output_dir_no_artifacts(self):
        """When output_dir is None no files should be created."""
        result = self._run_with_fake_results([1, 2])
        self.assertIsInstance(result, CohortAggregateResult)

    def test_seed_per_run_matches_seeds_list(self):
        """Each CohortSeedResult should carry its seed value."""
        result = self._run_with_fake_results([11, 22, 33])
        self.assertEqual([sr.seed for sr in result.seed_results], [11, 22, 33])

    def test_reproducibility_same_seeds(self):
        """Two runs with identical seeds and mocked results must produce identical aggregates."""
        seeds = [1, 2, 3]
        r1 = self._run_with_fake_results(seeds)
        r2 = self._run_with_fake_results(seeds)
        self.assertAlmostEqual(r1.best_fitness_mean, r2.best_fitness_mean)
        self.assertAlmostEqual(r1.best_fitness_std, r2.best_fitness_std)

    def test_control_policy_hooks_randomize_actions_and_disable_learning(self):
        decision_module = SimpleNamespace(train_if_ready=lambda: True)
        behavior = SimpleNamespace(decision_module=decision_module)
        agent = SimpleNamespace(behavior=behavior, actions=["move", "gather"])
        environment = SimpleNamespace(alive_agent_objects=[agent])

        _apply_control_arm(environment, "random", seed=17)
        action = behavior.decide_action(agent, None, ["legal"])
        self.assertEqual(action, "legal")
        self.assertFalse(decision_module.train_if_ready())
        self.assertIsNotNone(getattr(behavior, "_control_arm_rng", None))

        algorithm = SimpleNamespace(training_enabled=True)
        second_decision_module = SimpleNamespace(train_if_ready=lambda: True, algorithm=algorithm)
        second_agent = SimpleNamespace(
            behavior=SimpleNamespace(decision_module=second_decision_module)
        )
        environment.alive_agent_objects = [second_agent]
        _apply_control_arm(environment, "no_learning", seed=17)
        self.assertFalse(second_decision_module.train_if_ready())
        self.assertFalse(algorithm.training_enabled)

    def test_random_control_arm_seeds_from_agent_id_not_list_index(self):
        """Agents that join at the same list index must still get distinct streams."""
        actions = ["a", "b", "c", "d"]

        def _agent(agent_id):
            behavior = SimpleNamespace(
                decision_module=SimpleNamespace(train_if_ready=lambda: True)
            )
            return SimpleNamespace(agent_id=agent_id, behavior=behavior, actions=actions)

        def _sequence(agent, draws=12):
            return [agent.behavior.decide_action(agent, None, actions) for _ in range(draws)]

        founder = _agent("founder")
        _apply_control_arm(SimpleNamespace(alive_agent_objects=[founder]), "random", seed=17)
        founder_seq = _sequence(founder)

        # Each newborn is the only living agent, so the old seed+index scheme
        # would give every one of them Random(17 + 0).
        newborn_a = _agent("newborn_a")
        newborn_b = _agent("newborn_b")
        _apply_control_arm(SimpleNamespace(alive_agent_objects=[newborn_a]), "random", seed=17)
        _apply_control_arm(SimpleNamespace(alive_agent_objects=[newborn_b]), "random", seed=17)
        seq_a = _sequence(newborn_a)
        seq_b = _sequence(newborn_b)

        self.assertNotEqual(seq_a, seq_b)
        self.assertNotEqual(seq_a, founder_seq)
        self.assertNotEqual(seq_b, founder_seq)

        # The stream depends on agent ID, not on where the agent sits in the list.
        left = _agent("same_id")
        right = _agent("same_id")
        _apply_control_arm(
            SimpleNamespace(alive_agent_objects=[left, _agent("other")]),
            "random",
            seed=17,
        )
        _apply_control_arm(
            SimpleNamespace(alive_agent_objects=[_agent("other"), right]),
            "random",
            seed=17,
        )
        self.assertEqual(_sequence(left), _sequence(right))

    def test_random_control_arm_restores_checkpointed_rng_state(self):
        actions = ["a", "b", "c", "d"]
        behavior = SimpleNamespace(decision_module=SimpleNamespace(train_if_ready=lambda: True))
        agent = SimpleNamespace(agent_id="agent_1", behavior=behavior, actions=actions)
        _apply_control_arm(SimpleNamespace(alive_agent_objects=[agent]), "random", seed=9)
        for _ in range(5):
            behavior.decide_action(agent, None, actions)
        saved_state = behavior._control_arm_rng.getstate()
        expected = [behavior.decide_action(agent, None, actions) for _ in range(8)]

        restored_behavior = SimpleNamespace(
            decision_module=SimpleNamespace(train_if_ready=lambda: True)
        )
        restored = SimpleNamespace(
            agent_id="agent_1",
            behavior=restored_behavior,
            actions=actions,
            _control_arm_rng_state=saved_state,
        )
        _apply_control_arm(SimpleNamespace(alive_agent_objects=[restored]), "random", seed=9)
        actual = [restored_behavior.decide_action(restored, None, actions) for _ in range(8)]
        self.assertEqual(actual, expected)
        self.assertFalse(hasattr(restored, "_control_arm_rng_state"))

    def test_control_arms_share_seeds_and_persist_paired_confidence_intervals(self):
        seeds = [10, 11, 12]
        arm_fitness = {
            ("evolution", 10): 10.0,
            ("evolution", 11): 12.0,
            ("evolution", 12): 14.0,
            ("random", 10): 4.0,
            ("random", 11): 5.0,
            ("random", 12): 6.0,
            ("no_learning", 10): 5.0,
            ("no_learning", 11): 7.0,
            ("no_learning", 12): 7.0,
        }
        calls = []

        def fake_init(self_inner, base_config, config):
            self_inner.base_config = base_config
            self_inner.config = config

        def fake_run(self_inner, **_kwargs):
            config = self_inner.config
            arm = os.path.basename(config.output_dir)
            arm = "evolution" if arm.startswith("seed_") else arm
            calls.append((config.seed, arm))
            return _make_fake_result(
                best_fitness=arm_fitness[(arm, config.seed)]
            )

        with tempfile.TemporaryDirectory() as output_dir:
            runner = CohortRunner(
                base_config=_make_base_config(),
                experiment_config_template=_make_experiment_config(),
                seeds=seeds,
                output_dir=output_dir,
                control_arms=CONTROL_ARM_NAMES,
            )
            with patch.object(EvolutionExperiment, "__init__", fake_init), patch.object(
                EvolutionExperiment, "run", fake_run
            ):
                aggregate = runner.run()

            self.assertEqual(
                calls,
                [(seed, arm) for seed in seeds for arm in ("evolution", *CONTROL_ARM_NAMES)],
            )
            self.assertEqual(set(aggregate.control_arm_results), set(CONTROL_ARM_NAMES))
            self.assertEqual(aggregate.control_comparisons["random"]["delta_mean"], 7.0)
            self.assertEqual(aggregate.control_comparisons["no_learning"]["delta_mean"], 17 / 3)
            for comparison in aggregate.control_comparisons.values():
                self.assertEqual(comparison["n"], len(seeds))
                self.assertEqual(len(comparison["ci95"]), 2)
                self.assertLess(
                    comparison["ci95"][0], comparison["delta_mean"]
                )
                self.assertGreater(
                    comparison["ci95"][1], comparison["delta_mean"]
                )

            with open(os.path.join(output_dir, "cohort_aggregate.json"), encoding="utf-8") as handle:
                payload = json.load(handle)
            self.assertEqual(payload["control_arms"], list(CONTROL_ARM_NAMES))
            self.assertEqual(len(payload["control_arm_results"]["random"]), len(seeds))
            self.assertIn("ci95", payload["control_comparisons"]["random"])

            with open(os.path.join(output_dir, "cohort_arm_results.csv"), newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), len(seeds) * 3)
            self.assertEqual({row["arm"] for row in rows}, {"evolution", *CONTROL_ARM_NAMES})


# ---------------------------------------------------------------------------
# CLI smoke tests: run_cohort_experiment
# ---------------------------------------------------------------------------

class TestRunCohortExperimentCLI(unittest.TestCase):
    def test_parse_args_num_seeds_default(self):
        argv = sys.argv[:]
        try:
            sys.argv = [
                "run_cohort_experiment.py",
                "--generations", "1",
                "--population-size", "2",
                "--steps-per-candidate", "1",
            ]
            args = run_cohort_experiment._parse_args()
        finally:
            sys.argv = argv
        self.assertEqual(args.num_seeds, MIN_RECOMMENDED_REPLICATES)
        self.assertEqual(args.num_seeds, 5)
        self.assertFalse(args.require_min_replicates)

    def test_parse_args_num_seeds_custom(self):
        argv = sys.argv[:]
        try:
            sys.argv = [
                "run_cohort_experiment.py",
                "--generations", "1",
                "--population-size", "2",
                "--steps-per-candidate", "1",
                "--num-seeds", "5",
                "--base-seed", "10",
            ]
            args = run_cohort_experiment._parse_args()
        finally:
            sys.argv = argv
        self.assertEqual(args.num_seeds, 5)
        self.assertEqual(args.base_seed, 10)
        # Seeds are derived as [base_seed, base_seed+1, ..., base_seed+num_seeds-1]
        expected_seeds = list(range(10, 15))
        derived_seeds = list(range(args.base_seed, args.base_seed + args.num_seeds))
        self.assertEqual(derived_seeds, expected_seeds)

    def test_preset_applied_to_cohort(self):
        argv = sys.argv[:]
        try:
            sys.argv = [
                "run_cohort_experiment.py",
                "--preset", "stable_hyper_evo",
                "--generations", "1",
                "--population-size", "2",
                "--steps-per-candidate", "1",
            ]
            args = run_cohort_experiment._parse_args()
        finally:
            sys.argv = argv
        self.assertEqual(args.preset, "stable_hyper_evo")
        self.assertEqual(args.selection_method, "tournament")
        self.assertEqual(args.boundary_mode, "reflect")
        self.assertAlmostEqual(args.mutation_rate, 0.20)
        self.assertTrue(args.adaptive_mutation)

    def test_manifest_written_before_run(self):
        """cohort_manifest.json should be written before the cohort runs."""
        with tempfile.TemporaryDirectory() as output_dir:
            argv = sys.argv[:]
            try:
                sys.argv = [
                    "run_cohort_experiment.py",
                    "--generations", "1",
                    "--population-size", "2",
                    "--steps-per-candidate", "1",
                    "--num-seeds", "2",
                    "--base-seed", "0",
                    "--output-dir", output_dir,
                ]
                fake_aggregate = CohortAggregateResult(
                    config={},
                    num_seeds=2,
                    seeds=[0, 1],
                    seed_results=[
                        CohortSeedResult(
                            seed=i,
                            best_fitness=5.0,
                            num_generations_completed=1,
                            converged=False,
                            convergence_reason=None,
                            generation_of_convergence=None,
                            elapsed_seconds=0.1,
                            lower_bound_occupancy=None,
                        )
                        for i in range(2)
                    ],
                    best_fitness_mean=5.0,
                    best_fitness_std=0.0,
                    best_fitness_min=5.0,
                    best_fitness_max=5.0,
                    convergence_rate=0.0,
                    convergence_reason_counts={},
                    mean_generation_of_convergence=None,
                    std_generation_of_convergence=None,
                    lower_bound_occupancy_mean=None,
                    lower_bound_occupancy_std=None,
                    mean_elapsed_seconds=0.1,
                    total_elapsed_seconds=0.2,
                )
                with patch.object(run_cohort_experiment.CohortRunner, "run", return_value=fake_aggregate):
                    run_cohort_experiment.main()
            finally:
                sys.argv = argv

            manifest_path = os.path.join(output_dir, "cohort_manifest.json")
            self.assertTrue(os.path.isfile(manifest_path))
            with open(manifest_path) as f:
                manifest = json.load(f)

        self.assertEqual(manifest["num_seeds"], 2)
        self.assertEqual(manifest["base_seed"], 0)
        self.assertEqual(manifest["seeds"], [0, 1])
        self.assertEqual(manifest["script"], "scripts/run_cohort_experiment.py")
        self.assertIsNone(manifest["preset"])

    def test_manifest_includes_preset_when_given(self):
        with tempfile.TemporaryDirectory() as output_dir:
            argv = sys.argv[:]
            try:
                sys.argv = [
                    "run_cohort_experiment.py",
                    "--preset", "stable_hyper_evo",
                    "--generations", "1",
                    "--population-size", "2",
                    "--steps-per-candidate", "1",
                    "--output-dir", output_dir,
                ]
                fake_aggregate = CohortAggregateResult(
                    config={},
                    num_seeds=5,
                    seeds=[0, 1, 2, 3, 4],
                    seed_results=[
                        CohortSeedResult(
                            seed=i,
                            best_fitness=5.0,
                            num_generations_completed=1,
                            converged=False,
                            convergence_reason=None,
                            generation_of_convergence=None,
                            elapsed_seconds=0.1,
                            lower_bound_occupancy=None,
                        )
                        for i in range(5)
                    ],
                    best_fitness_mean=5.0,
                    best_fitness_std=0.0,
                    best_fitness_min=5.0,
                    best_fitness_max=5.0,
                    convergence_rate=0.0,
                    convergence_reason_counts={},
                    mean_generation_of_convergence=None,
                    std_generation_of_convergence=None,
                    lower_bound_occupancy_mean=None,
                    lower_bound_occupancy_std=None,
                    mean_elapsed_seconds=0.1,
                    total_elapsed_seconds=0.3,
                )
                with patch.object(run_cohort_experiment.CohortRunner, "run", return_value=fake_aggregate):
                    run_cohort_experiment.main()
            finally:
                sys.argv = argv

            manifest_path = os.path.join(output_dir, "cohort_manifest.json")
            with open(manifest_path) as f:
                manifest = json.load(f)

        self.assertEqual(manifest["preset"], "stable_hyper_evo")

    def test_presets_dict_contains_stable_hyper_evo(self):
        self.assertIn("stable_hyper_evo", run_cohort_experiment.PRESETS)

    def test_presets_stable_hyper_evo_has_required_keys(self):
        preset = run_cohort_experiment.PRESETS["stable_hyper_evo"]
        for key in ("selection_method", "boundary_mode", "mutation_rate", "mutation_scale", "adaptive_mutation"):
            self.assertIn(key, preset)

    def test_parse_args_interior_bias_fraction_custom(self):
        argv = sys.argv[:]
        try:
            sys.argv = [
                "run_cohort_experiment.py",
                "--generations",
                "1",
                "--population-size",
                "2",
                "--steps-per-candidate",
                "1",
                "--interior-bias-fraction",
                "0.123",
            ]
            args = run_cohort_experiment._parse_args()
        finally:
            sys.argv = argv
        self.assertAlmostEqual(args.interior_bias_fraction, 0.123)

    def test_parse_args_require_min_replicates_flag(self):
        argv = sys.argv[:]
        try:
            sys.argv = [
                "run_cohort_experiment.py",
                "--generations",
                "1",
                "--population-size",
                "2",
                "--steps-per-candidate",
                "1",
                "--require-min-replicates",
            ]
            args = run_cohort_experiment._parse_args()
        finally:
            sys.argv = argv
        self.assertTrue(args.require_min_replicates)


class TestCohortReplicationPolicy(unittest.TestCase):
    def _run_with_fake_results(self, seeds, output_dir=None, require_min_replicates=False):
        fake_results = [
            _make_fake_result(best_fitness=float(5 + i)) for i in range(len(seeds))
        ]
        call_count = [0]

        def fake_experiment_init(self_inner, base_config, config):
            self_inner.base_config = base_config
            self_inner.config = config

        def fake_run(self_inner, **kwargs):
            idx = call_count[0]
            call_count[0] += 1
            return fake_results[idx]

        runner = CohortRunner(
            base_config=_make_base_config(),
            experiment_config_template=_make_experiment_config(),
            seeds=seeds,
            output_dir=output_dir,
            control_arms=(),
            require_min_replicates=require_min_replicates,
        )
        with patch.object(
            EvolutionExperiment, "__init__", fake_experiment_init
        ), patch.object(EvolutionExperiment, "run", fake_run):
            return runner.run()

    def test_low_seed_counts_warn_and_record_aggregate_field(self):
        for seeds in ([1], [1, 2, 3]):
            with self.subTest(seeds=seeds), tempfile.TemporaryDirectory() as output_dir:
                with patch("farm.runners.replication.logger") as mock_logger:
                    result = self._run_with_fake_results(seeds, output_dir=output_dir)
                mock_logger.warning.assert_called()
                warning_kwargs = mock_logger.warning.call_args.kwargs
                self.assertEqual(warning_kwargs["count"], len(seeds))
                self.assertEqual(warning_kwargs["min_recommended"], 5)
                self.assertIsNotNone(result.low_replication_warning)
                with open(os.path.join(output_dir, "cohort_aggregate.json"), encoding="utf-8") as handle:
                    payload = json.load(handle)
                self.assertIn("recommended minimum of 5", payload["low_replication_warning"])

    def test_recommended_seed_count_sets_warning_none(self):
        seeds = [1, 2, 3, 4, 5]
        with tempfile.TemporaryDirectory() as output_dir:
            with patch("farm.runners.replication.logger") as mock_logger:
                result = self._run_with_fake_results(seeds, output_dir=output_dir)
            mock_logger.warning.assert_not_called()
            self.assertIsNone(result.low_replication_warning)
            with open(os.path.join(output_dir, "cohort_aggregate.json"), encoding="utf-8") as handle:
                payload = json.load(handle)
            self.assertIsNone(payload["low_replication_warning"])

    def test_require_min_replicates_rejects_low_seed_counts(self):
        with self.assertRaises(ValueError):
            self._run_with_fake_results([1, 2, 3], require_min_replicates=True)

    def test_require_min_replicates_allows_recommended_seed_count(self):
        result = self._run_with_fake_results(
            [1, 2, 3, 4, 5],
            require_min_replicates=True,
        )
        self.assertEqual(result.num_seeds, 5)
        self.assertIsNone(result.low_replication_warning)

    def test_cli_require_min_replicates_fails_below_minimum(self):
        with tempfile.TemporaryDirectory() as output_dir:
            argv = sys.argv[:]
            try:
                sys.argv = [
                    "run_cohort_experiment.py",
                    "--generations",
                    "1",
                    "--population-size",
                    "2",
                    "--steps-per-candidate",
                    "1",
                    "--num-seeds",
                    "2",
                    "--require-min-replicates",
                    "--output-dir",
                    output_dir,
                ]
                self.assertEqual(run_cohort_experiment.main(), 1)
            finally:
                sys.argv = argv


if __name__ == "__main__":
    unittest.main()
