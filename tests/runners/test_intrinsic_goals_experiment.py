"""Tests for the intrinsic-goals experiment runner."""

from __future__ import annotations

import json
import os
import random
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from farm.config import SimulationConfig
from farm.core.hyperparameter_chromosome import (
    INTRINSIC_REWARD_GENE_NAMES,
    default_hyperparameter_chromosome,
)
from farm.runners.intrinsic_goals_experiment import (
    ARM_CONTRASTS,
    ARM_NAMES,
    ArmResult,
    IntrinsicGoalsExperiment,
    IntrinsicGoalsExperimentConfig,
    ReplicateResult,
    TRACKED_ACTIONS,
    _apply_control_arm,
    assign_shared_goal,
    assign_unique_goals,
    sample_goal_chromosome,
)
from farm.runners.replication import MIN_RECOMMENDED_REPLICATES

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_SCRIPT_PATH = os.path.join(_REPO_ROOT, "scripts")
for _path in (_REPO_ROOT, _SCRIPT_PATH):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import run_intrinsic_goals_experiment as intrinsic_goals_cli  # noqa: E402


def test_sample_goal_chromosome_randomizes_only_goal_genes():
    base = default_hyperparameter_chromosome()
    rng = random.Random(0)
    sampled = sample_goal_chromosome(base, rng)

    # Non-goal genes untouched.
    assert sampled.get_value("learning_rate") == base.get_value("learning_rate")
    assert sampled.get_value("move_weight") == base.get_value("move_weight")

    # At least one goal gene changed and all stay within bounds.
    changed = False
    for name in INTRINSIC_REWARD_GENE_NAMES:
        gene = sampled.get_gene(name)
        assert gene.min_value <= gene.value <= gene.max_value
        if gene.value != base.get_value(name):
            changed = True
    assert changed


def test_sample_goal_chromosome_is_deterministic_for_seed():
    base = default_hyperparameter_chromosome()
    a = sample_goal_chromosome(base, random.Random(123))
    b = sample_goal_chromosome(base, random.Random(123))
    for name in INTRINSIC_REWARD_GENE_NAMES:
        assert a.get_value(name) == b.get_value(name)


def test_assign_unique_goals_gives_each_agent_a_distinct_goal():
    agents = [
        SimpleNamespace(
            agent_id=f"a{i}",
            hyperparameter_chromosome=default_hyperparameter_chromosome(),
        )
        for i in range(8)
    ]
    env = SimpleNamespace(alive_agent_objects=agents)

    n = assign_unique_goals(env, random.Random(7))
    assert n == 8

    # Collect each agent's share-bonus gene; with random sampling across [0,2]
    # they should not all be identical.
    share_values = {
        a.hyperparameter_chromosome.get_value("reward_share_bonus") for a in agents
    }
    assert len(share_values) > 1


def test_assign_shared_goal_gives_every_agent_the_same_nondefault_goal():
    base = default_hyperparameter_chromosome()
    agents = [
        SimpleNamespace(agent_id=f"a{i}", hyperparameter_chromosome=base)
        for i in range(6)
    ]
    env = SimpleNamespace(alive_agent_objects=agents)

    n = assign_shared_goal(env, random.Random(7))
    assert n == 6

    # Every agent shares one identical goal across all goal genes...
    for name in INTRINSIC_REWARD_GENE_NAMES:
        values = {a.hyperparameter_chromosome.get_value(name) for a in agents}
        assert len(values) == 1

    # ...and that shared goal is shifted off the default (with very high
    # probability for a uniform draw across the full gene ranges).
    changed = any(
        agents[0].hyperparameter_chromosome.get_value(name) != base.get_value(name)
        for name in INTRINSIC_REWARD_GENE_NAMES
    )
    assert changed


class _FakeAgent:
    def __init__(self, agent_id: str, *, last_action: str | None = "move") -> None:
        self.agent_id = agent_id
        self.alive = True
        self.hyperparameter_chromosome = default_hyperparameter_chromosome()
        self.last_action_name = last_action


class _FakeEnvironment:
    def __init__(self, agents: list[_FakeAgent]) -> None:
        self._agents = list(agents)
        self.intrinsic_evolution_policy = None
        self.intrinsic_evolution_rng = None

    @property
    def alive_agent_objects(self) -> list[_FakeAgent]:
        return [a for a in self._agents if a.alive]


class TestIntrinsicGoalsExperimentConfig(unittest.TestCase):
    def test_rejects_non_positive_steps(self) -> None:
        with self.assertRaises(ValueError):
            IntrinsicGoalsExperimentConfig(num_steps=0)

    def test_rejects_non_positive_record_interval(self) -> None:
        with self.assertRaises(ValueError):
            IntrinsicGoalsExperimentConfig(record_interval=0)

    def test_rejects_non_positive_replicates(self) -> None:
        with self.assertRaises(ValueError):
            IntrinsicGoalsExperimentConfig(num_replicates=0)

    def test_rejects_unknown_control_arm(self) -> None:
        with self.assertRaises(ValueError):
            IntrinsicGoalsExperimentConfig(control_arms=("unknown",))

    def test_default_num_replicates_matches_recommended_minimum(self) -> None:
        self.assertEqual(
            IntrinsicGoalsExperimentConfig().num_replicates,
            MIN_RECOMMENDED_REPLICATES,
        )
        self.assertEqual(MIN_RECOMMENDED_REPLICATES, 5)
        self.assertFalse(IntrinsicGoalsExperimentConfig().require_min_replicates)


class TestArmResult(unittest.TestCase):
    def test_summary_serializes_telemetry(self) -> None:
        arm = ArmResult(arm="unique")
        arm.population = [4, 6]
        arm.births = [1, 0]
        arm.deaths = [0, 1]
        arm.action_mix = {"move": [0.5, 0.25]}
        arm.gene_means = {"reward_share_bonus": [0.1, 0.2]}
        arm.final_population = 6
        arm.goal_diversity_start = {"reward_share_bonus": 0.3}
        arm.goal_diversity_end = {"reward_share_bonus": 0.1}

        payload = arm.summary()
        self.assertEqual(payload["arm"], "unique")
        self.assertEqual(payload["final_population"], 6)
        self.assertEqual(payload["mean_population"], 5.0)
        self.assertEqual(payload["peak_population"], 6)
        self.assertEqual(payload["total_births"], 1)
        self.assertEqual(payload["total_deaths"], 1)
        self.assertAlmostEqual(payload["mean_action_share"]["move"], 0.375)
        self.assertEqual(payload["goal_gene_mean_start"]["reward_share_bonus"], 0.1)
        self.assertEqual(payload["goal_gene_mean_end"]["reward_share_bonus"], 0.2)


class TestIntrinsicGoalsRunnerHelpers(unittest.TestCase):
    def test_control_arms_install_random_and_no_learning_behaviors(self) -> None:
        decision_module = SimpleNamespace(train_if_ready=lambda: True)
        behavior = SimpleNamespace(decision_module=decision_module)
        agent = SimpleNamespace(behavior=behavior, actions=["move", "gather"])
        environment = SimpleNamespace(alive_agent_objects=[agent])

        _apply_control_arm(environment, "no_learning", seed=3)
        self.assertFalse(decision_module.train_if_ready())

        _apply_control_arm(environment, "random", seed=3)
        self.assertIn(
            behavior.decide_action(agent, None, ["legal_action"]),
            ["legal_action"],
        )

    def test_record_action_mix_ignores_untracked_actions(self) -> None:
        arm = ArmResult(arm="unique")
        for action in TRACKED_ACTIONS:
            arm.action_mix[action] = []
        alive = [
            _FakeAgent("a0", last_action="move"),
            _FakeAgent("a1", last_action="custom_action"),
            _FakeAgent("a2", last_action=None),
        ]
        IntrinsicGoalsExperiment._record_action_mix(arm, alive)
        # Only agents with a tracked last_action_name count toward the mix.
        self.assertEqual(arm.action_mix["move"][-1], 0.5)
        self.assertEqual(arm.action_mix["gather"][-1], 0.0)

    def test_goal_diversity_is_zero_for_monoculture(self) -> None:
        agents = [_FakeAgent(f"a{i}") for i in range(3)]
        env = _FakeEnvironment(agents)
        experiment = IntrinsicGoalsExperiment(SimulationConfig())
        diversity = experiment._goal_diversity(env)
        for gene in INTRINSIC_REWARD_GENE_NAMES:
            self.assertEqual(diversity[gene], 0.0)

    def test_build_comparison_reports_unique_minus_uniform_deltas(self) -> None:
        uniform = ArmResult(arm="uniform")
        unique = ArmResult(arm="unique")
        uniform.population = [5, 5]
        unique.population = [5, 8]
        uniform.action_mix = {"move": [1.0, 1.0]}
        unique.action_mix = {"move": [0.5, 0.5]}
        uniform.goal_diversity_start = {"reward_share_bonus": 0.0}
        unique.goal_diversity_start = {"reward_share_bonus": 0.4}
        uniform.goal_diversity_end = {"reward_share_bonus": 0.0}
        unique.goal_diversity_end = {"reward_share_bonus": 0.2}
        uniform.final_population = 5
        unique.final_population = 8

        comparison = IntrinsicGoalsExperiment(SimulationConfig())._build_comparison(
            uniform, unique
        )
        self.assertEqual(comparison["baseline"], "uniform")
        self.assertEqual(comparison["treatment"], "unique")
        self.assertEqual(comparison["final_population_delta"], 3)
        self.assertAlmostEqual(comparison["mean_population_delta"], 1.5)
        self.assertAlmostEqual(
            comparison["action_share_delta_treatment_minus_baseline"]["move"], -0.5
        )
        self.assertEqual(
            comparison["start_goal_diversity"]["unique"]["reward_share_bonus"], 0.4
        )


class TestIntrinsicGoalsRunnerOrchestration(unittest.TestCase):
    def _stub_run_simulation(self, *, num_agents: int = 3, num_steps: int = 4):
        agents = [_FakeAgent(f"a{i}", last_action=TRACKED_ACTIONS[i % len(TRACKED_ACTIONS)]) for i in range(num_agents)]
        env = _FakeEnvironment(agents)

        def _side_effect(*_args, **_kwargs):
            on_ready = _kwargs.get("on_environment_ready")
            on_step_end = _kwargs.get("on_step_end")
            if on_ready is not None:
                on_ready(env)
            for step in range(num_steps):
                if on_step_end is not None:
                    on_step_end(env, step)
            return env

        return _side_effect, env

    def test_run_writes_summary_and_comparison_for_single_replicate(self) -> None:
        side_effect, _env = self._stub_run_simulation(num_agents=2, num_steps=3)
        with tempfile.TemporaryDirectory() as output_dir, patch(
            "farm.runners.intrinsic_goals_experiment.run_simulation",
            side_effect=side_effect,
        ) as run_mock:
            cfg = IntrinsicGoalsExperimentConfig(
                num_steps=3,
                seed=9,
                num_replicates=1,
                output_dir=output_dir,
                record_interval=1,
                selection_pressure="none",
            )
            result = IntrinsicGoalsExperiment(SimulationConfig(), cfg).run()

            self.assertEqual(run_mock.call_count, len(ARM_NAMES))
            self.assertEqual(
                [call.kwargs["seed"] for call in run_mock.call_args_list],
                [9] * len(ARM_NAMES),
            )
            self.assertTrue(os.path.exists(result.summary_path))
            with open(result.summary_path, encoding="utf-8") as handle:
                payload = json.load(handle)
            for arm in ARM_NAMES:
                self.assertIn(arm, payload)
            self.assertEqual(payload["config"]["control_arms"], ["random", "no_learning"])
            self.assertIn("comparisons", payload)
            self.assertIn("unique_minus_uniform", payload["comparisons"])
            self.assertIn("shared_minus_uniform", payload["comparisons"])
            self.assertIn("unique_minus_random", payload["comparisons"])
            self.assertIn("unique_minus_no_learning", payload["comparisons"])
            self.assertIsNone(result.aggregate)
            self.assertEqual(len(result.replicates), 1)
            self.assertTrue(result.figure_path and os.path.exists(result.figure_path))
            self.assertIsNotNone(result.low_replication_warning)
            self.assertIn("low_replication_warning", payload)
            self.assertIn("recommended minimum of 5", payload["low_replication_warning"])

    def test_unique_arm_assigns_distinct_goals_on_environment_ready(self) -> None:
        captured: dict[str, list[float]] = {"share_values": []}

        def _side_effect(*_args, **_kwargs):
            on_ready = _kwargs.get("on_environment_ready")
            on_step_end = _kwargs.get("on_step_end")
            agents = [_FakeAgent(f"a{i}") for i in range(4)]
            env = _FakeEnvironment(agents)
            if on_ready is not None:
                on_ready(env)
            if os.path.basename(_kwargs.get("path", "")) == "unique":
                captured["share_values"] = [
                    a.hyperparameter_chromosome.get_value("reward_share_bonus")
                    for a in env.alive_agent_objects
                ]
            if on_step_end is not None:
                on_step_end(env, 0)
            return env

        with tempfile.TemporaryDirectory() as output_dir, patch(
            "farm.runners.intrinsic_goals_experiment.run_simulation",
            side_effect=_side_effect,
        ):
            cfg = IntrinsicGoalsExperimentConfig(
                num_steps=1,
                seed=3,
                num_replicates=1,
                output_dir=output_dir,
                selection_pressure="none",
            )
            IntrinsicGoalsExperiment(SimulationConfig(), cfg).run()

        self.assertGreater(len(set(captured["share_values"])), 1)

    def test_multi_replicate_run_populates_aggregate_statistics(self) -> None:
        side_effect, _env = self._stub_run_simulation(num_agents=2, num_steps=2)

        def _varying_side_effect(*_args, **_kwargs):
            on_ready = _kwargs.get("on_environment_ready")
            on_step_end = _kwargs.get("on_step_end")
            seed = _kwargs.get("seed", 0)
            agents = [
                _FakeAgent(
                    f"a{i}-s{seed}",
                    last_action=TRACKED_ACTIONS[(i + seed) % len(TRACKED_ACTIONS)],
                )
                for i in range(2)
            ]
            env = _FakeEnvironment(agents)
            if on_ready is not None:
                on_ready(env)
            for step in range(2):
                if on_step_end is not None:
                    on_step_end(env, step)
            return env

        with tempfile.TemporaryDirectory() as output_dir, patch(
            "farm.runners.intrinsic_goals_experiment.run_simulation",
            side_effect=_varying_side_effect,
        ):
            cfg = IntrinsicGoalsExperimentConfig(
                num_steps=2,
                seed=11,
                num_replicates=3,
                output_dir=output_dir,
                selection_pressure="none",
            )
            result = IntrinsicGoalsExperiment(SimulationConfig(), cfg).run()

            self.assertIsNotNone(result.aggregate)
            assert result.aggregate is not None
            self.assertEqual(result.aggregate["num_replicates"], 3)
            self.assertIn("paired_deltas", result.aggregate)
            paired = result.aggregate["paired_deltas"]
            for contrast in ARM_CONTRASTS:
                self.assertIn(contrast, paired)
                self.assertIn("mean_population", paired[contrast])
                self.assertIn("ci95", paired[contrast]["mean_population"])
            for arm in ARM_NAMES:
                self.assertIn(arm, result.aggregate["per_arm"])
            self.assertTrue(
                result.figure_path
                and result.figure_path.endswith("intrinsic_goals_aggregate.png")
            )
            self.assertIsNotNone(result.low_replication_warning)
            self.assertIn("low_replication_warning", result.aggregate)

    def test_build_run_config_disables_startup_diversity(self) -> None:
        experiment = IntrinsicGoalsExperiment(SimulationConfig())
        run_config = experiment._build_run_config()
        self.assertEqual(run_config.initial_diversity.mode.value, "none")
        self.assertEqual(run_config.agent_behavior.initial_resource_level, 12.0)
        self.assertEqual(run_config.resources.initial_resources, 60)


class TestIntrinsicGoalsReplicationPolicy(unittest.TestCase):
    def _stub_run_simulation(self, *, num_agents: int = 2, num_steps: int = 2):
        def _side_effect(*_args, **_kwargs):
            on_ready = _kwargs.get("on_environment_ready")
            on_step_end = _kwargs.get("on_step_end")
            seed = _kwargs.get("seed", 0)
            agents = [
                _FakeAgent(
                    f"a{i}-s{seed}",
                    last_action=TRACKED_ACTIONS[(i + seed) % len(TRACKED_ACTIONS)],
                )
                for i in range(num_agents)
            ]
            env = _FakeEnvironment(agents)
            if on_ready is not None:
                on_ready(env)
            for step in range(num_steps):
                if on_step_end is not None:
                    on_step_end(env, step)
            return env

        return _side_effect

    def _run(self, output_dir: str, **cfg_kwargs):
        cfg = IntrinsicGoalsExperimentConfig(
            num_steps=2,
            seed=11,
            output_dir=output_dir,
            selection_pressure="none",
            **cfg_kwargs,
        )
        with patch(
            "farm.runners.intrinsic_goals_experiment.run_simulation",
            side_effect=self._stub_run_simulation(),
        ):
            return IntrinsicGoalsExperiment(SimulationConfig(), cfg).run()

    def test_low_replicate_counts_warn_and_record_summary_field(self) -> None:
        for count in (1, 3):
            with self.subTest(num_replicates=count), tempfile.TemporaryDirectory() as output_dir:
                with patch("farm.runners.replication.logger") as mock_logger:
                    result = self._run(output_dir, num_replicates=count)
                mock_logger.warning.assert_called()
                warning_kwargs = mock_logger.warning.call_args.kwargs
                self.assertEqual(warning_kwargs["count"], count)
                self.assertEqual(warning_kwargs["min_recommended"], 5)
                self.assertIsNotNone(result.low_replication_warning)
                with open(result.summary_path, encoding="utf-8") as handle:
                    payload = json.load(handle)
                self.assertIn("low_replication_warning", payload)
                self.assertIn("recommended minimum of 5", payload["low_replication_warning"])
                if count == 1:
                    self.assertIsNone(payload["aggregate"])
                else:
                    self.assertIn("low_replication_warning", payload["aggregate"])

    def test_recommended_replicate_count_omits_warning(self) -> None:
        with tempfile.TemporaryDirectory() as output_dir:
            with patch("farm.runners.replication.logger") as mock_logger:
                result = self._run(output_dir, num_replicates=MIN_RECOMMENDED_REPLICATES)
            mock_logger.warning.assert_not_called()
            self.assertIsNone(result.low_replication_warning)
            self.assertIsNotNone(result.aggregate)
            assert result.aggregate is not None
            self.assertNotIn("low_replication_warning", result.aggregate)
            with open(result.summary_path, encoding="utf-8") as handle:
                payload = json.load(handle)
            self.assertNotIn("low_replication_warning", payload)

    def test_require_min_replicates_rejects_low_counts(self) -> None:
        with tempfile.TemporaryDirectory() as output_dir:
            with self.assertRaises(ValueError):
                self._run(
                    output_dir,
                    num_replicates=3,
                    require_min_replicates=True,
                )

    def test_require_min_replicates_allows_recommended_count(self) -> None:
        with tempfile.TemporaryDirectory() as output_dir:
            result = self._run(
                output_dir,
                num_replicates=MIN_RECOMMENDED_REPLICATES,
                require_min_replicates=True,
            )
        self.assertEqual(len(result.replicates), MIN_RECOMMENDED_REPLICATES)
        self.assertIsNone(result.low_replication_warning)


class TestIntrinsicGoalsCLIDefaults(unittest.TestCase):
    def test_parser_num_replicates_default_is_five(self) -> None:
        args = intrinsic_goals_cli._build_parser().parse_args([])
        self.assertEqual(args.num_replicates, MIN_RECOMMENDED_REPLICATES)
        self.assertFalse(args.require_min_replicates)

    def test_parser_require_min_replicates_flag(self) -> None:
        args = intrinsic_goals_cli._build_parser().parse_args(["--require-min-replicates"])
        self.assertTrue(args.require_min_replicates)

    def test_cli_require_min_replicates_fails_below_minimum(self) -> None:
        with tempfile.TemporaryDirectory() as output_dir:
            argv = [
                "run_intrinsic_goals_experiment.py",
                "--num-steps",
                "1",
                "--num-replicates",
                "1",
                "--require-min-replicates",
                "--output-dir",
                output_dir,
            ]
            with patch.object(sys, "argv", argv):
                self.assertEqual(intrinsic_goals_cli.main(), 1)


@pytest.mark.integration
def test_short_experiment_runs_and_writes_artifacts(tmp_path):
    base_config = SimulationConfig.from_centralized_config(environment="development")
    # Keep the smoke run tiny but non-trivial.
    base_config.population.system_agents = 4
    base_config.population.independent_agents = 4
    base_config.population.control_agents = 0

    config = IntrinsicGoalsExperimentConfig(
        num_steps=12,
        seed=5,
        num_replicates=1,
        output_dir=str(tmp_path / "goals"),
        selection_pressure="none",
    )
    result = IntrinsicGoalsExperiment(base_config, config).run()

    assert os.path.exists(result.summary_path)
    with open(result.summary_path, encoding="utf-8") as handle:
        payload = json.load(handle)
    assert "uniform" in payload and "shared" in payload and "unique" in payload
    assert "comparisons" in payload

    # The unique arm should start with strictly more goal diversity than the
    # uniform arm (which starts as a goal monoculture).
    start_div_unique = sum(
        result.unique.goal_diversity_start.get(g, 0.0)
        for g in INTRINSIC_REWARD_GENE_NAMES
    )
    start_div_uniform = sum(
        result.uniform.goal_diversity_start.get(g, 0.0)
        for g in INTRINSIC_REWARD_GENE_NAMES
    )
    assert start_div_uniform == pytest.approx(0.0)
    assert start_div_unique > 0.0

    # Per-step telemetry was recorded.
    assert len(result.uniform.population) > 0
    assert len(result.unique.population) > 0
