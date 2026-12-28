"""Multi-seed cohort runner for statistically-robust evolution experiments.

Runs the same :class:`~farm.runners.EvolutionExperiment` configuration
over *N* different random seeds and aggregates the per-seed results into a
single :class:`CohortAggregateResult`.  This lets callers compare
strategies with appropriate statistical confidence rather than relying on
a single run.

Typical usage::

    from farm.config import SimulationConfig
    from farm.runners import EvolutionExperimentConfig, EvolutionFitnessMetric
    from farm.runners.cohort_runner import CohortRunner

    base_config = SimulationConfig.from_centralized_config(environment="development")
    template = EvolutionExperimentConfig(
        num_generations=8,
        population_size=10,
        num_steps_per_candidate=80,
        seed=None,  # overridden per seed by CohortRunner
    )
    runner = CohortRunner(
        base_config=base_config,
        experiment_config_template=template,
        seeds=[1, 2, 3, 4, 5],
        output_dir="experiments/cohort_run",
    )
    aggregate = runner.run()
    print(aggregate.best_fitness_mean, aggregate.best_fitness_std)
"""

from __future__ import annotations

import csv
import enum
import json
import os
import random
import time
import zlib
from dataclasses import asdict, dataclass, field
from types import MethodType
from typing import Any, Dict, List, Optional, Sequence

from farm.config import SimulationConfig
from farm.core.hyperparameter_chromosome import (
    chromosome_from_learning_config,
    default_hyperparameter_chromosome,
    observation_num_channels_from_sources,
    observation_radius_from_sources,
)
from farm.core.simulation import run_simulation
from farm.provenance.preregistration import record_preregistration
from farm.runners.evolution_experiment import (
    EvolutionExperiment,
    EvolutionExperimentConfig,
    EvolutionExperimentResult,
)
from farm.runners.replication import check_replication
from farm.stats import paired_ttest
from farm.utils.logging import get_logger

logger = get_logger(__name__)

CONTROL_ARM_NAMES = ("random", "no_learning")


@dataclass
class CohortSeedResult:
    """Per-seed result captured within a cohort run.

    Attributes
    ----------
    seed:
        The random seed used for this run.
    best_fitness:
        Best fitness value observed across all generations.
    num_generations_completed:
        Number of generations that ran (may be less than the budget when
        ``early_stop`` is active).
    converged:
        ``True`` when a convergence criterion was satisfied.
    convergence_reason:
        String value from :class:`~farm.runners.ConvergenceReason`, or
        ``None`` when convergence checking was disabled.
    generation_of_convergence:
        0-based generation index at which convergence was declared (or the
        last generation when the budget was exhausted with checking enabled).
        ``None`` when convergence checking was disabled.
    elapsed_seconds:
        Wall-clock seconds for this seed's run.
    lower_bound_occupancy:
        Fraction of generations in which the best chromosome's
        ``learning_rate`` gene was at (or within 1 % of) its minimum
        boundary.  ``None`` when no generation summaries were recorded.
    """

    seed: int
    best_fitness: float
    num_generations_completed: int
    converged: bool
    convergence_reason: Optional[str]
    generation_of_convergence: Optional[int]
    elapsed_seconds: float
    lower_bound_occupancy: Optional[float]


@dataclass
class CohortAggregateResult:
    """Aggregated statistics from a multi-seed cohort run.

    Schema
    ------
    The following keys appear in both the JSON and CSV artifacts produced by
    :meth:`CohortRunner._persist`:

    ``num_seeds``
        Total number of seeds executed.
    ``seeds``
        Ordered list of seed values used.
    ``best_fitness_mean``, ``best_fitness_std``, ``best_fitness_min``, ``best_fitness_max``
        Cross-seed statistics for the per-run best fitness.
    ``convergence_rate``
        Fraction (0–1) of seed runs that satisfied a convergence criterion.
    ``convergence_reason_counts``
        Mapping of convergence reason → count across seeds.
    ``mean_generation_of_convergence``
        Mean 0-based generation index at which convergence was first
        declared (only across runs where ``converged`` is ``True``).
        ``None`` when no run converged.
    ``std_generation_of_convergence``
        Standard deviation of the same (``None`` for 0 or 1 converged
        runs).
    ``lower_bound_occupancy_mean``, ``lower_bound_occupancy_std``
        Cross-seed mean/std of per-seed lower-bound occupancy.  ``None``
        when no seed produced generation summaries.
    ``mean_elapsed_seconds``
        Average wall-clock time per seed.
    ``total_elapsed_seconds``
        Total wall-clock time for the whole cohort.
    ``seed_results``
        Per-seed detail as a list of :class:`CohortSeedResult` mappings.
    ``control_arm_results``
        Per-seed detail for each configured policy-control arm.
    ``control_comparisons``
        Paired ``evolution - control`` fitness mean differences and 95 % CIs.
    ``config``
        Serialised :class:`~farm.runners.EvolutionExperimentConfig`
        template (seed field reflects the template value, *not* individual
        overrides).
    ``low_replication_warning``
        Caveat string when fewer than the recommended minimum of seeds
        were run; ``None`` when the cohort meets that floor.
    """

    config: Dict[str, Any]
    num_seeds: int
    seeds: List[int]
    seed_results: List[CohortSeedResult]

    # Cross-seed fitness statistics
    best_fitness_mean: float
    best_fitness_std: float
    best_fitness_min: float
    best_fitness_max: float

    # Convergence statistics
    convergence_rate: float
    convergence_reason_counts: Dict[str, int]
    mean_generation_of_convergence: Optional[float]
    std_generation_of_convergence: Optional[float]

    # Lower-bound occupancy
    lower_bound_occupancy_mean: Optional[float]
    lower_bound_occupancy_std: Optional[float]

    # Timing
    mean_elapsed_seconds: float
    total_elapsed_seconds: float

    # Per-control seed results and paired treatment-minus-control comparisons.
    control_arm_results: Dict[str, List[CohortSeedResult]] = field(default_factory=dict)
    control_comparisons: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    low_replication_warning: Optional[str] = None


def _lower_bound_occupancy(
    result: EvolutionExperimentResult,
    *,
    learning_rate_lower_bound: Optional[float],
) -> Optional[float]:
    """Return fraction of generations where the best chromosome hit the lower boundary.

    A generation is considered to have *lower-bound occupancy* when the
    best candidate's ``learning_rate`` gene value is within 1 % of the
    configured lower boundary.  The 1 % tolerance handles floating-point
    noise near the exact boundary value.

    Returns ``None`` when no generation summaries are available or when the
    learning-rate lower boundary is unavailable.
    """
    if learning_rate_lower_bound is None:
        return None

    summaries = result.generation_summaries
    if not summaries:
        return None

    count = 0
    for summary in summaries:
        lr_stats = summary.gene_statistics.get("learning_rate")
        if lr_stats is None:
            continue
        best_lr = summary.best_chromosome.get("learning_rate")
        if best_lr is None:
            continue
        # Use a small relative tolerance around the configured lower bound.
        threshold = max(abs(learning_rate_lower_bound) * 0.01, 1e-9)
        if abs(best_lr - learning_rate_lower_bound) <= threshold:
            count += 1

    return count / len(summaries)


def _resolve_learning_rate_lower_bound(base_config: SimulationConfig) -> Optional[float]:
    """Resolve configured learning-rate lower bound from simulation config."""
    observation_radius = observation_radius_from_sources(config=base_config)
    observation_channels = observation_num_channels_from_sources(config=base_config)
    chromosome = default_hyperparameter_chromosome(
        observation_radius=observation_radius, num_channels=observation_channels
    )
    learning_config = getattr(base_config, "learning", None)
    if learning_config is not None:
        try:
            chromosome = chromosome_from_learning_config(
                learning_config,
                observation_radius=observation_radius,
                num_channels=observation_channels,
            )
        except (TypeError, ValueError):
            # Fallback keeps test doubles and partial configs robust.
            chromosome = default_hyperparameter_chromosome(
                observation_radius=observation_radius, num_channels=observation_channels
            )
    gene = chromosome.get_gene("learning_rate")
    if gene is None:
        return None
    return gene.min_value


def _safe_stdev(values: List[float]) -> Optional[float]:
    """Return population standard deviation, or ``None`` for fewer than 2 values."""
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / len(values)
    return variance ** 0.5


class CohortRunner:
    """Run an :class:`~farm.runners.EvolutionExperiment` over multiple seeds.

    Parameters
    ----------
    base_config:
        Simulation configuration shared by all seed runs.
    experiment_config_template:
        Experiment configuration template.  The ``seed`` field is
        overridden for each run; all other fields are shared.
    seeds:
        Explicit list of integer seeds to use.  Must be non-empty.
    output_dir:
        Root directory for artifacts.  A ``seed_<N>/`` sub-directory is
        created for each run, and the aggregate artifacts are written to
        the root.  When ``None`` no artifacts are persisted.
    control_arms:
        Policy controls to run on the same candidate seeds as evolution.
        Supported values are ``"random"`` and ``"no_learning"``.
    require_min_replicates:
        When ``True``, refuse to run if fewer than the recommended minimum
        of seeds are configured.  The default warns and continues.
    """

    def __init__(
        self,
        base_config: SimulationConfig,
        experiment_config_template: EvolutionExperimentConfig,
        seeds: List[int],
        output_dir: Optional[str] = None,
        primary_endpoint: Optional[str] = None,
        planned_analysis: Optional[str] = None,
        correction_method: Optional[str] = None,
        control_arms: Sequence[str] = CONTROL_ARM_NAMES,
        require_min_replicates: bool = False,
    ) -> None:
        if not seeds:
            raise ValueError("seeds must be a non-empty list.")
        if len(set(control_arms)) != len(control_arms):
            raise ValueError("control_arms must not contain duplicates.")
        invalid_control_arms = set(control_arms) - set(CONTROL_ARM_NAMES)
        if invalid_control_arms:
            raise ValueError(
                f"Unsupported control arms: {sorted(invalid_control_arms)}. "
                f"Choose from {list(CONTROL_ARM_NAMES)}."
            )
        self.base_config = base_config
        self.experiment_config_template = experiment_config_template
        self.seeds = list(seeds)
        self.output_dir = output_dir
        self.primary_endpoint = primary_endpoint
        self.planned_analysis = planned_analysis
        self.correction_method = correction_method
        self.control_arms = tuple(control_arms)
        self.require_min_replicates = require_min_replicates

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> CohortAggregateResult:
        """Execute one evolution run per seed and return aggregated results.

        Each seed run writes its per-generation and lineage artifacts to
        ``<output_dir>/seed_<N>/`` (when *output_dir* is set).  The
        cohort-level JSON and CSV summaries are written to *output_dir*
        after all seeds complete.
        """
        low_replication_warning = check_replication(
            len(self.seeds),
            require_min_replicates=self.require_min_replicates,
            unit="seeds",
        )
        logger.info(
            "cohort_run_start",
            num_seeds=len(self.seeds),
            seeds=self.seeds,
            output_dir=self.output_dir,
        )

        fitness_metric = self.experiment_config_template.fitness_metric
        record_preregistration(
            self.output_dir,
            runner="CohortRunner",
            arms=["evolution", *self.control_arms],
            seeds=self.seeds,
            primary_endpoint=self.primary_endpoint or getattr(fitness_metric, "value", fitness_metric),
            planned_analysis=self.planned_analysis,
            correction_method=self.correction_method,
            parameters={
                "num_generations": self.experiment_config_template.num_generations,
                "population_size": self.experiment_config_template.population_size,
                "num_steps_per_candidate": self.experiment_config_template.num_steps_per_candidate,
                "fitness_metric": getattr(fitness_metric, "value", fitness_metric),
            },
        )

        cohort_start = time.time()
        seed_results: List[CohortSeedResult] = []
        control_arm_results: Dict[str, List[CohortSeedResult]] = {
            arm: [] for arm in self.control_arms
        }
        learning_rate_lower_bound = _resolve_learning_rate_lower_bound(self.base_config)

        for seed in self.seeds:
            seed_output_dir = (
                os.path.join(self.output_dir, f"seed_{seed}")
                if self.output_dir
                else None
            )
            seed_config = _replace_seed(self.experiment_config_template, seed, seed_output_dir)

            logger.info("cohort_seed_start", seed=seed, output_dir=seed_output_dir)
            seed_start = time.time()
            result = EvolutionExperiment(self.base_config, seed_config).run(
                primary_endpoint=self.primary_endpoint,
                planned_analysis=self.planned_analysis,
                correction_method=self.correction_method,
            )
            elapsed = time.time() - seed_start

            seed_result = self._seed_result(
                seed,
                result,
                elapsed,
                learning_rate_lower_bound,
            )
            seed_results.append(seed_result)
            logger.info(
                "cohort_seed_complete",
                seed=seed,
                best_fitness=seed_result.best_fitness,
                converged=result.converged,
                convergence_reason=result.convergence_reason,
                elapsed_seconds=seed_result.elapsed_seconds,
            )

            for arm in self.control_arms:
                arm_output_dir = (
                    os.path.join(self.output_dir, f"seed_{seed}", arm)
                    if self.output_dir
                    else None
                )
                arm_config = _replace_seed(
                    self.experiment_config_template, seed, arm_output_dir
                )
                experiment = EvolutionExperiment(self.base_config, arm_config)
                seed_start = time.time()
                control_result = experiment.run(
                    fitness_evaluator=self._control_fitness_evaluator(experiment, arm, seed),
                    primary_endpoint=self.primary_endpoint,
                    planned_analysis=self.planned_analysis,
                    correction_method=self.correction_method,
                )
                control_elapsed = time.time() - seed_start
                control_seed_result = self._seed_result(
                    seed,
                    control_result,
                    control_elapsed,
                    learning_rate_lower_bound,
                )
                control_arm_results[arm].append(control_seed_result)
                logger.info(
                    "cohort_control_arm_complete",
                    seed=seed,
                    arm=arm,
                    best_fitness=control_seed_result.best_fitness,
                    elapsed_seconds=control_seed_result.elapsed_seconds,
                )

        total_elapsed = time.time() - cohort_start
        aggregate = self._aggregate(seed_results, total_elapsed, control_arm_results)
        aggregate.low_replication_warning = low_replication_warning

        if self.output_dir:
            os.makedirs(self.output_dir, exist_ok=True)
            self._persist(aggregate)

        logger.info(
            "cohort_run_complete",
            num_seeds=len(self.seeds),
            best_fitness_mean=aggregate.best_fitness_mean,
            best_fitness_std=aggregate.best_fitness_std,
            convergence_rate=aggregate.convergence_rate,
            total_elapsed_seconds=round(total_elapsed, 3),
        )
        return aggregate

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _seed_result(
        seed: int,
        result: EvolutionExperimentResult,
        elapsed: float,
        learning_rate_lower_bound: Optional[float],
    ) -> CohortSeedResult:
        return CohortSeedResult(
            seed=seed,
            best_fitness=result.best_candidate.fitness,
            num_generations_completed=len(result.generation_summaries),
            converged=result.converged,
            convergence_reason=result.convergence_reason,
            generation_of_convergence=result.generation_of_convergence,
            elapsed_seconds=round(elapsed, 3),
            lower_bound_occupancy=_lower_bound_occupancy(
                result,
                learning_rate_lower_bound=learning_rate_lower_bound,
            ),
        )

    def _control_fitness_evaluator(
        self,
        experiment: EvolutionExperiment,
        arm: str,
        cohort_seed: int,
    ):
        """Return the standard fitness evaluator with a per-simulation control."""

        def evaluate(candidate, candidate_config, generation, member_index):
            simulation_seed = (
                cohort_seed
                + generation * self.experiment_config_template.population_size
                + member_index
            )
            run_dir = experiment.config.output_dir
            if run_dir:
                run_dir = os.path.join(
                    run_dir, f"generation_{generation}", candidate.candidate_id
                )
            environment = run_simulation(
                num_steps=self.experiment_config_template.num_steps_per_candidate,
                config=candidate_config,
                path=run_dir,
                save_config=False,
                seed=simulation_seed,
                on_environment_ready=lambda env: _apply_control_arm(
                    env, arm, simulation_seed
                ),
                on_step_end=lambda env, _step: _apply_control_arm(
                    env, arm, simulation_seed
                ),
            )
            fitness, metadata = experiment._fitness_from_environment(environment)
            metadata["chromosome"] = candidate.chromosome
            return fitness, metadata

        return evaluate

    def _aggregate(
        self,
        seed_results: List[CohortSeedResult],
        total_elapsed: float,
        control_arm_results: Optional[Dict[str, List[CohortSeedResult]]] = None,
    ) -> CohortAggregateResult:
        fitnesses = [sr.best_fitness for sr in seed_results]
        n = len(fitnesses)
        mean_fitness = sum(fitnesses) / n
        std_fitness = _safe_stdev(fitnesses) or 0.0

        convergence_reason_counts: Dict[str, int] = {}
        gen_of_convergence_values: List[float] = []
        for sr in seed_results:
            if sr.convergence_reason:
                convergence_reason_counts[sr.convergence_reason] = (
                    convergence_reason_counts.get(sr.convergence_reason, 0) + 1
                )
            if sr.converged and sr.generation_of_convergence is not None:
                gen_of_convergence_values.append(float(sr.generation_of_convergence))

        convergence_rate = sum(1 for sr in seed_results if sr.converged) / n

        mean_gen_convergence: Optional[float] = None
        std_gen_convergence: Optional[float] = None
        if gen_of_convergence_values:
            mean_gen_convergence = sum(gen_of_convergence_values) / len(gen_of_convergence_values)
            std_gen_convergence = _safe_stdev(gen_of_convergence_values)

        lb_occ_values = [sr.lower_bound_occupancy for sr in seed_results if sr.lower_bound_occupancy is not None]
        lb_occ_mean: Optional[float] = (
            sum(lb_occ_values) / len(lb_occ_values) if lb_occ_values else None
        )
        lb_occ_std: Optional[float] = _safe_stdev(lb_occ_values) if lb_occ_values else None

        elapsed_values = [sr.elapsed_seconds for sr in seed_results]
        mean_elapsed = sum(elapsed_values) / len(elapsed_values)

        control_arm_results = control_arm_results or {}
        control_comparisons = {
            arm: _paired_fitness_comparison(seed_results, arm_results)
            for arm, arm_results in control_arm_results.items()
        }

        return CohortAggregateResult(
            config=_serialize_experiment_config(self.experiment_config_template),
            num_seeds=n,
            seeds=list(self.seeds),
            seed_results=seed_results,
            best_fitness_mean=round(mean_fitness, 6),
            best_fitness_std=round(std_fitness, 6),
            best_fitness_min=round(min(fitnesses), 6),
            best_fitness_max=round(max(fitnesses), 6),
            convergence_rate=round(convergence_rate, 4),
            convergence_reason_counts=convergence_reason_counts,
            mean_generation_of_convergence=(
                round(mean_gen_convergence, 3) if mean_gen_convergence is not None else None
            ),
            std_generation_of_convergence=(
                round(std_gen_convergence, 3) if std_gen_convergence is not None else None
            ),
            lower_bound_occupancy_mean=(
                round(lb_occ_mean, 4) if lb_occ_mean is not None else None
            ),
            lower_bound_occupancy_std=(
                round(lb_occ_std, 4) if lb_occ_std is not None else None
            ),
            mean_elapsed_seconds=round(mean_elapsed, 3),
            total_elapsed_seconds=round(total_elapsed, 3),
            control_arm_results=control_arm_results,
            control_comparisons=control_comparisons,
        )

    def _persist(self, aggregate: CohortAggregateResult) -> None:
        """Write JSON and CSV aggregate artifacts to *output_dir*."""
        assert self.output_dir is not None  # guarded by caller

        json_path = os.path.join(self.output_dir, "cohort_aggregate.json")
        csv_path = os.path.join(self.output_dir, "cohort_aggregate.csv")

        # --- JSON artifact ---
        payload: Dict[str, Any] = {
            "config": aggregate.config,
            "num_seeds": aggregate.num_seeds,
            "seeds": aggregate.seeds,
            "best_fitness_mean": aggregate.best_fitness_mean,
            "best_fitness_std": aggregate.best_fitness_std,
            "best_fitness_min": aggregate.best_fitness_min,
            "best_fitness_max": aggregate.best_fitness_max,
            "convergence_rate": aggregate.convergence_rate,
            "convergence_reason_counts": aggregate.convergence_reason_counts,
            "mean_generation_of_convergence": aggregate.mean_generation_of_convergence,
            "std_generation_of_convergence": aggregate.std_generation_of_convergence,
            "lower_bound_occupancy_mean": aggregate.lower_bound_occupancy_mean,
            "lower_bound_occupancy_std": aggregate.lower_bound_occupancy_std,
            "mean_elapsed_seconds": aggregate.mean_elapsed_seconds,
            "total_elapsed_seconds": aggregate.total_elapsed_seconds,
            "seed_results": [asdict(sr) for sr in aggregate.seed_results],
            "control_arms": list(aggregate.control_arm_results),
            "control_arm_results": {
                arm: [asdict(sr) for sr in results]
                for arm, results in aggregate.control_arm_results.items()
            },
            "control_comparisons": aggregate.control_comparisons,
            "low_replication_warning": aggregate.low_replication_warning,
        }
        with open(json_path, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, indent=2)

        # --- CSV artifact (one row per seed) ---
        fieldnames = [
            "seed",
            "best_fitness",
            "num_generations_completed",
            "converged",
            "convergence_reason",
            "generation_of_convergence",
            "elapsed_seconds",
            "lower_bound_occupancy",
        ]
        with open(csv_path, "w", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=fieldnames)
            writer.writeheader()
            for sr in aggregate.seed_results:
                writer.writerow(asdict(sr))

        arm_csv_path = os.path.join(self.output_dir, "cohort_arm_results.csv")
        with open(arm_csv_path, "w", newline="", encoding="utf-8") as fp:
            fieldnames = ["arm", *CohortSeedResult.__dataclass_fields__]
            writer = csv.DictWriter(fp, fieldnames=fieldnames)
            writer.writeheader()
            for arm, results in (
                ("evolution", aggregate.seed_results),
                *aggregate.control_arm_results.items(),
            ):
                for result in results:
                    writer.writerow({"arm": arm, **asdict(result)})

        logger.info(
            "cohort_aggregate_persisted",
            output_dir=self.output_dir,
            json_path=json_path,
            csv_path=csv_path,
            arm_csv_path=arm_csv_path,
            num_seeds=aggregate.num_seeds,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _replace_seed(
    template: EvolutionExperimentConfig,
    seed: int,
    output_dir: Optional[str],
) -> EvolutionExperimentConfig:
    """Return a copy of *template* with ``seed`` and ``output_dir`` replaced."""
    # EvolutionExperimentConfig is a frozen dataclass; use keyword reconstruction.
    import dataclasses

    return dataclasses.replace(template, seed=seed, output_dir=output_dir)


def control_arm_rng_seed(seed: int, agent_id: Any) -> int:
    """Return a stable RNG seed for one ``control_arm="random"`` agent.

    The seed depends on the run seed and the agent ID, so founders and
    newborns keep independent streams even when they join at the same
    population size.
    """
    return zlib.crc32(f"{seed}:{agent_id}".encode("utf-8"))


def _control_arm_rng_for_agent(agent: Any, seed: int) -> random.Random:
    """Build this agent's random-arm RNG, restoring a checkpointed state if present."""
    rng = random.Random(control_arm_rng_seed(seed, getattr(agent, "agent_id", "")))
    saved_state = getattr(agent, "_control_arm_rng_state", None)
    if saved_state is not None:
        rng.setstate(saved_state)
        delattr(agent, "_control_arm_rng_state")
    return rng


def _apply_control_arm(environment: Any, arm: str, seed: int) -> None:
    """Install the requested policy control on every agent in an environment."""
    if arm == "random":
        for agent in list(environment.alive_agent_objects):
            behavior = getattr(agent, "behavior", None)
            if behavior is None:
                continue
            if getattr(behavior, "_control_arm", None) != arm:
                rng = _control_arm_rng_for_agent(agent, seed)

                def _random_action(
                    _behavior, core, _state, enabled_actions=None, _rng=rng
                ):
                    available = enabled_actions or core.actions
                    return _rng.choice(available)

                behavior.decide_action = MethodType(_random_action, behavior)
                behavior._control_arm = arm
                behavior._control_arm_rng = rng
            _disable_learning(agent)
    elif arm == "no_learning":
        for agent in list(environment.alive_agent_objects):
            _disable_learning(agent)


def _disable_learning(agent: Any) -> None:
    behavior = getattr(agent, "behavior", None)
    decision_module = getattr(behavior, "decision_module", None)
    if decision_module is not None and not getattr(
        decision_module, "_control_learning_disabled", False
    ):
        decision_module.train_if_ready = lambda: False
        # An agent's last update, made as it dies, skips train_if_ready and
        # checks this flag instead.
        algorithm = getattr(decision_module, "algorithm", None)
        if algorithm is not None:
            algorithm.training_enabled = False
        decision_module._control_learning_disabled = True


def _paired_fitness_comparison(
    treatment_results: Sequence[CohortSeedResult],
    control_results: Sequence[CohortSeedResult],
) -> Dict[str, Any]:
    """Summarize paired treatment-minus-control fitness differences."""
    deltas = [
        treatment.best_fitness - control.best_fitness
        for treatment, control in zip(treatment_results, control_results)
    ]
    if not deltas:
        return {"delta_mean": 0.0, "ci95": [0.0, 0.0], "n": 0}

    mean_delta = sum(deltas) / len(deltas)
    if len(deltas) > 1:
        test = paired_ttest(
            [result.best_fitness for result in treatment_results],
            [result.best_fitness for result in control_results],
        )
        ci95 = [float(test.ci_low), float(test.ci_high)]
    else:
        ci95 = [mean_delta, mean_delta]
    return {
        "delta_mean": mean_delta,
        "ci95": ci95,
        "n": len(deltas),
    }


def _serialize_experiment_config(config: EvolutionExperimentConfig) -> Dict[str, Any]:
    """Return a JSON-serialisable dict from an :class:`EvolutionExperimentConfig`.

    Uses a recursive field walk instead of ``dataclasses.asdict`` to avoid
    deep-copy failures on ``MappingProxyType`` members inside
    :class:`~farm.runners.AdaptiveMutationConfig`.
    """
    import dataclasses

    def _coerce(obj: Any) -> Any:
        # Enum → its .value string (only for real Enum instances, not arbitrary
        # objects that happen to expose a `.value` attribute).
        if isinstance(obj, enum.Enum):
            return obj.value
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            return {f.name: _coerce(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
        if hasattr(obj, "items"):
            # dict-like (including MappingProxyType)
            return {k: _coerce(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_coerce(v) for v in obj]
        return obj

    return _coerce(config)
