"""Tests for farm/runners/experiment_runner.py.

Mocks the heavy simulation execution (run_simulation) to keep tests fast.
Acceptance checks for issue #1067 run short real simulations.
"""

import hashlib
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

from farm.config import SimulationConfig
from farm.core.observations import ObservationConfig
from farm.runners.experiment_runner import ExperimentRunner


def _make_config():
    """Return a minimal default SimulationConfig."""
    return SimulationConfig()


def _make_mock_env():
    """Return a minimal mock environment returned by run_simulation."""
    mock_env = Mock()
    mock_env.db = Mock()
    mock_env.db.logger = Mock()
    mock_env.db.logger.flush_all_buffers = Mock()
    mock_env.agents = [Mock(), Mock()]
    return mock_env


class TestExperimentRunnerInit(unittest.TestCase):
    """Tests for ExperimentRunner initialisation."""

    def test_init_creates_directories(self):
        with patch("farm.runners.experiment_runner.os.makedirs") as mock_mkdirs:
            runner = ExperimentRunner(
                base_config=_make_config(),
                experiment_name="test_exp",
            )
            self.assertEqual(runner.experiment_name, "test_exp")
            mock_mkdirs.assert_called()

    def test_init_stores_base_config(self):
        config = _make_config()
        with patch("farm.runners.experiment_runner.os.makedirs"):
            runner = ExperimentRunner(base_config=config, experiment_name="exp_x")
            self.assertIs(runner.base_config, config)

    def test_init_default_results_empty(self):
        with patch("farm.runners.experiment_runner.os.makedirs"):
            runner = ExperimentRunner(base_config=_make_config(), experiment_name="exp_y")
            self.assertEqual(runner.results, [])


class TestExperimentRunnerCreateIterationConfig(unittest.TestCase):
    """Tests for _create_iteration_config."""

    def setUp(self):
        self.config = _make_config()
        with patch("farm.runners.experiment_runner.os.makedirs"):
            self.runner = ExperimentRunner(
                base_config=self.config, experiment_name="iter_cfg_test"
            )

    def test_no_variations_returns_copy(self):
        cfg = self.runner._create_iteration_config(0, variations=None)
        self.assertIsNotNone(cfg)
        self.assertEqual(cfg.seed, self.config.seed)

    def test_variation_applied(self):
        variations = [{"max_steps": 999}]
        cfg = self.runner._create_iteration_config(0, variations=variations)
        self.assertEqual(cfg.max_steps, 999)

    def test_nested_variation_applied(self):
        variations = [{"population.system_agents": 9}]
        cfg = self.runner._create_iteration_config(0, variations=variations)
        self.assertEqual(cfg.population.system_agents, 9)
        self.assertFalse(hasattr(cfg, "population.system_agents"))

    def test_nested_variation_preserves_unflattened_parents(self):
        self.config.visualization.padding = 7
        self.config.redis.db = 4
        self.config.observation = ObservationConfig(R=6)
        cfg = self.runner._create_iteration_config(
            0,
            variations=[
                {
                    "visualization.padding": 11,
                    "redis.db": 8,
                    "observation.R": 9,
                    "initial_diversity.mutation_rate": 0.75,
                }
            ],
        )
        self.assertEqual(cfg.visualization.padding, 11)
        self.assertEqual(cfg.redis.db, 8)
        self.assertEqual(cfg.observation.R, 9)
        self.assertEqual(cfg.initial_diversity.mutation_rate, 0.75)
        self.assertEqual(
            cfg.initial_diversity.mutation_scale,
            self.config.initial_diversity.mutation_scale,
        )

    def test_analysis_nested_variation_preserves_siblings(self):
        self.config.spatial_analysis.gathering_range = 99.0
        cfg = self.runner._create_iteration_config(
            0,
            variations=[{"spatial_analysis.resource_clustering_threshold": 21.0}],
        )
        self.assertEqual(cfg.spatial_analysis.resource_clustering_threshold, 21.0)
        self.assertEqual(cfg.spatial_analysis.gathering_range, 99.0)

    def test_iteration_seed_increments_from_base(self):
        first = self.runner._create_iteration_config(0, variations=None)
        second = self.runner._create_iteration_config(1, variations=None)
        self.assertEqual(first.seed, self.config.seed)
        self.assertEqual(second.seed, self.config.seed + 1)

    def test_none_base_seed_starts_at_zero(self):
        self.config.seed = None
        cfg = self.runner._create_iteration_config(2, variations=None)
        self.assertEqual(cfg.seed, 2)

    def test_variation_beyond_list_uses_base(self):
        variations = [{"max_steps": 999}]
        cfg = self.runner._create_iteration_config(5, variations=variations)
        # iteration 5 has no variation – falls back to base config value
        self.assertEqual(cfg.max_steps, self.config.max_steps)
        self.assertEqual(cfg.seed, self.config.seed + 5)


class TestExperimentRunnerRunIterations(unittest.TestCase):
    """Tests for run_iterations with mocked run_simulation."""

    def setUp(self):
        self.config = _make_config()
        self._tmpdir = tempfile.TemporaryDirectory()
        self._previous_cwd = os.getcwd()
        os.chdir(self._tmpdir.name)
        with patch("farm.runners.experiment_runner.os.makedirs"):
            self.runner = ExperimentRunner(
                base_config=self.config, experiment_name="run_iter_test"
            )

    def tearDown(self):
        os.chdir(self._previous_cwd)
        self._tmpdir.cleanup()

    @patch("farm.runners.experiment_runner.run_simulation")
    def test_run_single_iteration(self, mock_run):
        mock_run.return_value = _make_mock_env()
        with patch("farm.runners.experiment_runner.os.makedirs"):
            self.runner.run_iterations(num_iterations=1, run_analysis=False)
        mock_run.assert_called_once()

    @patch("farm.runners.experiment_runner.run_simulation")
    def test_run_multiple_iterations_calls_run_n_times(self, mock_run):
        mock_run.return_value = _make_mock_env()
        with patch("farm.runners.experiment_runner.os.makedirs"):
            self.runner.run_iterations(num_iterations=3, run_analysis=False)
        self.assertEqual(mock_run.call_count, 3)

    @patch("farm.runners.experiment_runner.run_simulation")
    def test_run_with_path(self, mock_run):
        mock_run.return_value = _make_mock_env()
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "experiment"
            with patch("farm.runners.experiment_runner.os.makedirs"):
                self.runner.run_iterations(
                    num_iterations=1,
                    path=out_path,
                    run_analysis=False,
                )
        mock_run.assert_called_once()

    @patch("farm.runners.experiment_runner.run_simulation")
    def test_failed_iteration_continues(self, mock_run):
        """A failing iteration should be caught and the loop should continue."""
        mock_run.side_effect = [RuntimeError("oops"), _make_mock_env()]
        with patch("farm.runners.experiment_runner.os.makedirs"):
            # Should not raise even though first iteration fails
            self.runner.run_iterations(num_iterations=2, run_analysis=False)

    @patch("farm.runners.experiment_runner.run_simulation")
    def test_config_variations_applied(self, mock_run):
        """Verify config variation is passed to each simulation call."""
        mock_run.return_value = _make_mock_env()
        variations = [{"max_steps": 150}, {"max_steps": 250}]
        with patch("farm.runners.experiment_runner.os.makedirs"):
            self.runner.run_iterations(
                num_iterations=2,
                config_variations=variations,
                run_analysis=False,
            )
        self.assertEqual(mock_run.call_count, 2)
        # First call config should have max_steps=150
        first_call_config = (
            mock_run.call_args_list[0][1].get("config")
            or mock_run.call_args_list[0][0][1]
        )
        self.assertEqual(first_call_config.max_steps, 150)

    @patch("farm.runners.experiment_runner.run_simulation")
    def test_run_passes_incrementing_seeds(self, mock_run):
        mock_run.return_value = _make_mock_env()
        with patch("farm.runners.experiment_runner.os.makedirs"):
            self.runner.run_iterations(num_iterations=2, run_analysis=False)
        seeds = [call.kwargs["seed"] for call in mock_run.call_args_list]
        self.assertEqual(seeds, [self.config.seed, self.config.seed + 1])

    @patch("farm.runners.experiment_runner.run_simulation")
    def test_nested_variation_passed_to_simulation(self, mock_run):
        mock_run.return_value = _make_mock_env()
        with patch("farm.runners.experiment_runner.os.makedirs"):
            self.runner.run_iterations(
                num_iterations=1,
                config_variations=[{"population.system_agents": 9}],
                run_analysis=False,
            )
        passed_config = mock_run.call_args.kwargs["config"]
        self.assertEqual(passed_config.population.system_agents, 9)

    def test_resolve_db_path_ignores_unrelated_simulation_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            iteration_path = Path(tmpdir)
            (iteration_path / "simulation_old.db").write_text("stale", encoding="utf-8")
            env = Mock()
            env.db = Mock()
            env.db.db_path = ":memory:"
            env.simulation_id = "current"
            resolved = self.runner._resolve_iteration_db_path(env, iteration_path)
            self.assertIsNone(resolved)

            current = iteration_path / "simulation_current.db"
            current.write_text("current", encoding="utf-8")
            resolved = self.runner._resolve_iteration_db_path(env, iteration_path)
            self.assertEqual(resolved, current)


def _disk_testing_config() -> SimulationConfig:
    config = SimulationConfig.from_centralized_config(environment="testing")
    config.database.use_in_memory_db = False
    config.database.persist_db_on_completion = True
    config.seed = 11
    return config


def _iteration_db(iteration_path: Path) -> Path:
    matches = sorted(iteration_path.glob("simulation_*.db"))
    if not matches:
        raise AssertionError(f"No simulation database in {iteration_path}")
    return matches[0]


def _step_digest(db_path: Path) -> str:
    with closing(sqlite3.connect(db_path)) as conn:
        rows = conn.execute(
            "SELECT step_number, agent_id, position_x, position_y, resource_level, current_health "
            "FROM agent_states ORDER BY step_number, agent_id"
        ).fetchall()
    return hashlib.sha256(repr(rows).encode("utf-8")).hexdigest()


def _initial_agent_count(db_path: Path) -> int:
    with closing(sqlite3.connect(db_path)) as conn:
        row = conn.execute(
            "SELECT COUNT(DISTINCT agent_id) FROM agent_states "
            "WHERE step_number = (SELECT MIN(step_number) FROM agent_states)"
        ).fetchone()
    return int(row[0])


class TestExperimentRunnerAcceptance(unittest.TestCase):
    """Issue #1067 acceptance: distinct iteration trajectories, nested variations, analysis output."""

    def test_two_iterations_diverge_and_write_analysis(self):
        config = _disk_testing_config()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            previous_cwd = os.getcwd()
            os.chdir(tmp_path)
            try:
                runner = ExperimentRunner(
                    base_config=config,
                    experiment_name="accept_seeds",
                )
                out_path = tmp_path / "run"
                runner.run_iterations(
                    num_iterations=2,
                    num_steps=8,
                    path=out_path,
                    run_analysis=True,
                )
            finally:
                os.chdir(previous_cwd)

            first_dir = out_path / "iteration_1"
            second_dir = out_path / "iteration_2"
            first_digest = _step_digest(_iteration_db(first_dir))
            second_digest = _step_digest(_iteration_db(second_dir))
            self.assertNotEqual(first_digest, second_digest)
            self.assertTrue((first_dir / "analysis" / "significant_events.json").exists())
            self.assertTrue((second_dir / "analysis" / "significant_events.json").exists())
            self.assertFalse((first_dir / "simulation.db").exists())

    def test_population_variation_changes_initial_population(self):
        base = _disk_testing_config()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            previous_cwd = os.getcwd()
            os.chdir(tmp_path)
            try:
                runner = ExperimentRunner(
                    base_config=base,
                    experiment_name="accept_population",
                )
                out_path = tmp_path / "run"
                runner.run_iterations(
                    num_iterations=1,
                    config_variations=[{"population.system_agents": 4}],
                    num_steps=2,
                    path=out_path,
                    run_analysis=False,
                )
            finally:
                os.chdir(previous_cwd)

            db_path = _iteration_db(out_path / "iteration_1")
            baseline_population = (
                base.population.system_agents
                + base.population.independent_agents
                + base.population.control_agents
            )
            varied_population = 4 + base.population.independent_agents + base.population.control_agents
            self.assertEqual(_initial_agent_count(db_path), varied_population)
            self.assertNotEqual(varied_population, baseline_population)


if __name__ == "__main__":
    unittest.main()
