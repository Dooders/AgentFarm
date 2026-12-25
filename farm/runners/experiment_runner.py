"""
ExperimentRunner: Module for running multiple simulation experiments and analyzing results.

This module provides functionality to:
- Run multiple simulation iterations with different parameters
- Extract and store statistics from each run
- Compare results across iterations
- Generate summary reports
"""

import dataclasses
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from pydantic import BaseModel
from tqdm import tqdm

from farm.analysis.common.context import AnalysisContext
from farm.analysis.significant_events import analyze_significant_events
from farm.config import SimulationConfig
from farm.core.interfaces import ChartAnalyzerProtocol
from farm.core.simulation import run_simulation
from farm.database.database import SimulationDatabase
from farm.provenance.preregistration import record_preregistration
from farm.utils.logging import get_logger, log_experiment

DEFAULT_NUM_STEPS = 1000


def _get_config_child(obj: Any, name: str) -> Any:
    """Return a nested config object, dict entry, or attribute."""
    if isinstance(obj, dict):
        if name not in obj:
            raise KeyError(name)
        return obj[name]
    if not hasattr(obj, name):
        raise AttributeError(f"{type(obj).__name__} has no attribute {name!r}")
    return getattr(obj, name)


def _set_config_child(obj: Any, name: str, value: Any) -> Any:
    """Assign a nested config value, replacing frozen or pydantic parents."""
    if isinstance(obj, dict):
        obj[name] = value
        return obj
    if dataclasses.is_dataclass(obj) and obj.__dataclass_params__.frozen:
        return dataclasses.replace(obj, **{name: value})
    if isinstance(obj, BaseModel):
        return obj.model_copy(update={name: value})
    setattr(obj, name, value)
    return obj


def apply_config_variation(config: Any, path: str, value: Any) -> Any:
    """Apply one config variation, including dotted nested keys."""
    if "." not in path:
        child = getattr(config, path, None) if hasattr(config, path) else None
        if isinstance(value, dict) and child is not None and not isinstance(child, dict):
            updated = child
            for child_key, child_value in value.items():
                updated = apply_config_variation(updated, child_key, child_value)
            return _set_config_child(config, path, updated)
        if not hasattr(config, path) and not isinstance(config, dict):
            raise AttributeError(f"{type(config).__name__} has no attribute {path!r}")
        return _set_config_child(config, path, value)

    head, rest = path.split(".", 1)
    child = _get_config_child(config, head)
    if child is None:
        raise AttributeError(f"Cannot apply {path!r}: {head!r} is None")
    updated_child = apply_config_variation(child, rest, value)
    return _set_config_child(config, head, updated_child)


class ExperimentRunner:
    """Manages multiple simulation runs and result analysis."""

    def __init__(
        self,
        base_config: SimulationConfig,
        experiment_name: str,
        db_path: Optional[Path] = None,
        chart_analyzer: Optional[ChartAnalyzerProtocol] = None,
    ):
        """
        Initialize experiment runner.

        Parameters
        ----------
        base_config : SimulationConfig
            Base configuration for simulations
        experiment_name : str
            Name of the experiment for organizing results
        db_path : Optional[Path]
            Explicit path for the simulation database. If None, uses default location.
        chart_analyzer : Optional[ChartAnalyzerProtocol]
            Optional chart analyzer for post-run analysis. If None, analysis is skipped.
        """
        self.base_config = base_config
        self.experiment_name = experiment_name
        self.results: List[Dict] = []
        self.chart_analyzer = chart_analyzer

        # Setup experiment directories
        self.experiment_dir = os.path.join("experiments", experiment_name)
        self.db_dir = (
            os.path.dirname(str(db_path))
            if db_path
            else os.path.join(self.experiment_dir, "databases")
        )
        self.results_dir = os.path.join(self.experiment_dir, "results")

        # Create directories
        os.makedirs(self.experiment_dir, exist_ok=True)
        os.makedirs(self.db_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)

        # Store the database path
        self.db_path = db_path

        # Setup logging
        self._setup_logging()

    def _setup_logging(self):
        """Configure experiment-specific logging."""
        # Use structured logging with experiment context
        self.logger = get_logger(f"experiment.{self.experiment_name}").bind(
            experiment_name=self.experiment_name,
            experiment_dir=self.experiment_dir,
        )

    def run_iterations(
        self,
        num_iterations: int,
        config_variations: Optional[List[Dict]] = None,
        num_steps: int = DEFAULT_NUM_STEPS,
        path: Optional[Path] = None,
        run_analysis: bool = True,
        primary_endpoint: Optional[Any] = None,
        planned_analysis: Optional[str] = None,
        correction_method: Optional[str] = None,
    ) -> None:
        """Run multiple iterations of the simulation.

        Parameters
        ----------
        num_iterations : int
            Number of simulation iterations to run
        config_variations : Optional[List[Dict]]
            List of configuration variations to apply to each iteration
        num_steps : int
            Number of simulation steps per iteration
        path : Optional[Path]
            Base path for storing simulation results
        run_analysis : bool
            Whether to run analysis after each iteration
        primary_endpoint : Optional[Any]
            Pre-registered primary endpoint. ``None`` records JSON null.
        planned_analysis : Optional[str]
            Pre-registered analysis method name, typically a ``farm.stats`` helper.
        correction_method : Optional[str]
            Pre-registered multiple-comparison correction, typically a ``farm.stats`` helper.
        """
        seeds = [
            self._create_iteration_config(i, config_variations).seed
            for i in range(num_iterations)
        ]
        record_preregistration(
            path if path is not None else self.results_dir,
            runner="ExperimentRunner",
            arms=config_variations if config_variations else ["default"],
            seeds=seeds,
            primary_endpoint=primary_endpoint,
            planned_analysis=planned_analysis,
            correction_method=correction_method,
            parameters={
                "experiment_name": self.experiment_name,
                "num_iterations": num_iterations,
                "num_steps": num_steps,
            },
        )

        self.logger.info(
            "experiment_starting",
            num_iterations=num_iterations,
            num_steps=num_steps,
            run_analysis=run_analysis,
        )

        # Check if in-memory database is enabled in base config
        using_in_memory = self.base_config.database.use_in_memory_db
        if using_in_memory:
            memory_limit = self.base_config.database.in_memory_db_memory_limit_mb
            self.logger.info(
                "using_in_memory_database",
                memory_limit_mb=memory_limit,
            )

        # Ensure path is a Path object
        if path and not isinstance(path, Path):
            path = Path(path)

        # Create progress bar for iterations
        progress_bar = tqdm(
            range(num_iterations),
            desc=f"Running {self.experiment_name}",
            unit="iteration",
        )

        for i in progress_bar:
            progress_bar.set_description(f"Running iteration {i + 1}/{num_iterations}")
            self.logger.info(
                "iteration_starting",
                iteration=i + 1,
                total_iterations=num_iterations,
            )
            iteration_config = self._create_iteration_config(i, config_variations)
            iteration_path = path / f"iteration_{i + 1}" if path else None

            try:
                if iteration_path:
                    iteration_path.mkdir(parents=True, exist_ok=True)

                # Run simulation
                env = run_simulation(
                    num_steps=num_steps,
                    config=iteration_config,
                    path=str(iteration_path) if iteration_path else None,
                    seed=iteration_config.seed,
                )

                # Ensure all data is flushed
                if env.db:
                    env.db.logger.flush_all_buffers()

                self.logger.info("iteration_completed", iteration=i + 1)

                if run_analysis and iteration_path:
                    try:
                        self._analyze_iteration(
                            env=env,
                            iteration_config=iteration_config,
                            iteration_path=iteration_path,
                            num_steps=num_steps,
                            iteration=i + 1,
                        )
                    except Exception as e:
                        self.logger.error(
                            "analysis_failed",
                            iteration=i + 1,
                            error_type=type(e).__name__,
                            error_message=str(e),
                        )

            except Exception as e:
                self.logger.error(
                    "iteration_failed",
                    iteration=i + 1,
                    error_type=type(e).__name__,
                    error_message=str(e),
                )
                continue

    def _create_iteration_config(
        self, iteration: int, variations: Optional[List[Dict]] = None
    ) -> SimulationConfig:
        """Create configuration for specific iteration.

        Iteration ``i`` uses ``base_seed + i``. Nested keys such as
        ``population.system_agents`` are applied on the copied config objects.
        """
        config = self.base_config.copy()

        if variations and iteration < len(variations):
            for key, value in variations[iteration].items():
                config = apply_config_variation(config, key, value)

        base_seed = 0 if self.base_config.seed is None else int(self.base_config.seed)
        config.seed = base_seed + iteration
        return config

    def _analyze_iteration(
        self,
        env,
        iteration_config: SimulationConfig,
        iteration_path: Path,
        num_steps: int,
        iteration: int,
    ) -> None:
        """Analyse the database written by one completed iteration."""
        skip_unpersisted_memory = (
            iteration_config.database.use_in_memory_db
            and not iteration_config.database.persist_db_on_completion
        )
        if skip_unpersisted_memory:
            self.logger.warning(
                "analysis_skipped",
                iteration=iteration,
                reason="in_memory_db_without_persistence",
            )
            return

        db_path = self._resolve_iteration_db_path(env, iteration_path)
        if db_path is None or not os.path.exists(db_path):
            self.logger.warning(
                "analysis_skipped",
                iteration=iteration,
                reason="database_file_not_found",
                db_path=str(db_path) if db_path is not None else None,
            )
            return

        simulation_id = getattr(env, "simulation_id", None)
        analysis_db = SimulationDatabase(str(db_path), simulation_id=simulation_id)
        try:
            if self.chart_analyzer is not None:
                self.chart_analyzer.analyze_all_charts(str(iteration_path), analysis_db)

            self._run_significant_events_analysis(
                analysis_db=analysis_db,
                iteration_path=iteration_path,
                num_steps=num_steps,
                iteration=iteration,
            )
        finally:
            analysis_db.close()

    def _resolve_iteration_db_path(self, env, iteration_path: Path) -> Path | None:
        """Return the database file written by this iteration, if it exists."""
        db = getattr(env, "db", None)
        db_path = getattr(db, "db_path", None) if db is not None else None
        if db_path and db_path != ":memory:":
            candidate = Path(db_path)
            if candidate.exists():
                return candidate

        simulation_id = getattr(env, "simulation_id", None)
        if simulation_id:
            candidate = iteration_path / f"simulation_{simulation_id}.db"
            if candidate.exists():
                return candidate
        return None

    def _run_significant_events_analysis(
        self,
        analysis_db: SimulationDatabase,
        iteration_path: Path,
        num_steps: int,
        iteration: int,
    ) -> None:
        """Write significant-events analysis for the database this iteration wrote."""
        output_path = iteration_path / "analysis"
        ctx = AnalysisContext(output_path=output_path)
        session_manager = getattr(analysis_db, "session_manager", analysis_db)
        try:
            analyze_significant_events(
                ctx,
                db_connection=session_manager,
                start_step=0,
                end_step=num_steps,
                min_severity=0.3,
            )
            self.logger.info(
                "significant_events_analysis_completed",
                iteration=iteration,
                output_path=str(output_path),
            )
        except Exception as e:
            self.logger.error(
                "significant_events_analysis_failed",
                iteration=iteration,
                error_type=type(e).__name__,
                error_message=str(e),
            )

    # def _analyze_iteration(self, db_path: str) -> Dict:
    #     """
    #     Extract relevant statistics from simulation database.

    #     Parameters
    #     ----------
    #     db_path : str
    #         Path to simulation database

    #     Returns
    #     -------
    #     Dict
    #         Dictionary containing extracted metrics
    #     """
    #     analyzer = SimulationAnalyzer(db_path)

    #     # Get survival rates
    #     survival_data = analyzer.calculate_survival_rates()
    #     final_survival = survival_data.iloc[-1]

    #     # Get resource distribution
    #     resource_data = analyzer.analyze_resource_distribution()
    #     final_resources = resource_data.groupby("agent_type").last()

    #     # Compile results
    #     results = {
    #         "final_system_agents": final_survival["system_alive"],
    #         "final_independent_agents": final_survival["independent_alive"],
    #         "timestamp": datetime.now().isoformat(),
    #     }

    #     # Add resource metrics
    #     for agent_type in final_resources.index:
    #         results[f"{agent_type.lower()}_avg_resources"] = final_resources.loc[
    #             agent_type, "avg_resources"
    #         ]

    #     return results

    # def generate_report(self) -> None:
    #     """Generate summary report of experiment results."""
    #     if not self.results:
    #         self.logger.warning("No results to generate report from")
    #         return

    #     # Convert results to DataFrame
    #     df = pd.DataFrame(self.results)

    #     # Save detailed results
    #     results_file = os.path.join(
    #         self.results_dir, f"{self.experiment_name}_results.csv"
    #     )
    #     df.to_csv(results_file, index=False)

    #     # Generate summary statistics
    #     summary = df.describe()
    #     summary_file = os.path.join(
    #         self.results_dir, f"{self.experiment_name}_summary.csv"
    #     )
    #     summary.to_csv(summary_file)

    #     self.logger.info(f"Report generated: {results_file}")
