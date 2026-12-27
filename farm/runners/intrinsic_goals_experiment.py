"""Intrinsic-goals experiment runner.

This runner explores a specific question *inside* the intrinsic-evolution
framework:

    **What happens to a simulation when every agent has a different
    reinforcement-learning goal (loss/reward function)?**

Each agent's per-step RL reward is parameterized by the *Chromosome C* genes
(``reward_*``) defined in :mod:`farm.core.hyperparameter_chromosome` and consumed
by :meth:`farm.core.agent.core.AgentCore._calculate_reward`.  Those genes are
heritable and mutate on reproduction just like every other gene, so a diverse
set of goals seeded at *t=0* co-evolves with survival.

The experiment runs three goal arms with *identical* seeds and configuration:

- ``uniform``  — every agent shares the default reward function (the historical
  AgentFarm reward).  This is the control.
- ``shared``   — every agent shares one sampled reward function.
- ``unique``   — every initial agent is given an independently sampled reward
  function, so each one optimizes for a genuinely different goal.  Offspring
  inherit and mutate their parent's goal.

By default, each replicate also runs ``random`` and ``no_learning`` policy
controls with the same seed.  The random control chooses uniformly among
enabled actions; both controls disable policy-learning updates.

For each arm the runner records per-step population, action-mix, and goal-gene
trajectories, then writes a JSON summary and (when matplotlib is available) a
comparison figure so the behavioural divergence is easy to see.

Compare with :mod:`farm.runners.intrinsic_evolution_experiment`, which evolves
*all* genes (learning hyperparameters + action priors + goals) at once; this
runner isolates the goal genes to make their effect legible.
"""

from __future__ import annotations

import json
import os
import random
import statistics
from collections import Counter
from dataclasses import dataclass, field
from types import MethodType
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from farm.config import SimulationConfig
from farm.core.hyperparameter_chromosome import (
    INTRINSIC_REWARD_GENE_NAMES,
    BoundaryMode,
    HyperparameterChromosome,
    MutationMode,
    reward_weights_from_chromosome,
)
from farm.core.initial_diversity import InitialDiversityConfig, SeedingMode
from farm.core.simulation import run_simulation
from farm.provenance.preregistration import record_preregistration
from farm.runners.intrinsic_evolution_experiment import IntrinsicEvolutionPolicy
from farm.runners.replication import MIN_RECOMMENDED_REPLICATES, check_replication
from farm.stats import cohens_dz, paired_ttest
from farm.utils.logging import get_logger

logger = get_logger(__name__)

# Action names tracked for the behavioural action-mix telemetry. Only these
# actions are emitted in the summary output; any other runtime action names are
# ignored by the action-mix series.
TRACKED_ACTIONS: Tuple[str, ...] = (
    "move",
    "gather",
    "share",
    "attack",
    "reproduce",
    "defend",
    "pass",
)

# The three goal-assignment arms.
#
# - ``uniform`` (control): every agent keeps the default reward function.
# - ``shared``: one goal is sampled once and given to *every* agent, so the
#   population objective is homogeneous but shifted off the tuned default.
# - ``unique``: every agent gets an independently sampled goal (heterogeneous).
#
# Comparing ``shared`` to ``uniform`` isolates the effect of moving the
# population-mean objective off the tuned default (the "mean shift"); comparing
# ``unique`` to ``shared`` isolates pure goal heterogeneity.
BASELINE_ARM: str = "uniform"
GOAL_ARM_NAMES: Tuple[str, ...] = ("uniform", "shared", "unique")
CONTROL_ARM_NAMES: Tuple[str, ...] = ("random", "no_learning")
ARM_NAMES: Tuple[str, ...] = (*GOAL_ARM_NAMES, *CONTROL_ARM_NAMES)

# Paired contrasts computed during aggregation, mapping a contrast name to its
# ``(baseline, treatment)`` arm pair.  Each delta is ``treatment - baseline``.
ARM_CONTRASTS: Dict[str, Tuple[str, str]] = {
    "unique_minus_uniform": ("uniform", "unique"),
    "shared_minus_uniform": ("uniform", "shared"),
    "unique_minus_shared": ("shared", "unique"),
    "unique_minus_random": ("random", "unique"),
    "unique_minus_no_learning": ("no_learning", "unique"),
}


def sample_goal_overrides(
    base_chromosome: HyperparameterChromosome,
    rng: random.Random,
    gene_names: Sequence[str] = INTRINSIC_REWARD_GENE_NAMES,
) -> Dict[str, float]:
    """Draw one randomized value per goal gene, uniformly within its bounds.

    Returns a ``{gene_name: value}`` override mapping suitable for
    :meth:`HyperparameterChromosome.with_overrides`.  Genes absent from
    *base_chromosome* are skipped.
    """
    overrides: Dict[str, float] = {}
    for name in gene_names:
        gene = base_chromosome.get_gene(name)
        if gene is None:
            continue
        overrides[name] = rng.uniform(gene.min_value, gene.max_value)
    return overrides


def sample_goal_chromosome(
    base_chromosome: HyperparameterChromosome,
    rng: random.Random,
    gene_names: Sequence[str] = INTRINSIC_REWARD_GENE_NAMES,
) -> HyperparameterChromosome:
    """Return a copy of *base_chromosome* with randomized intrinsic-goal genes.

    Each named gene is drawn independently and uniformly from its own
    ``[min_value, max_value]`` bounds, yielding a unique reward function while
    leaving every non-goal gene (learning hyperparameters, action priors)
    untouched.
    """
    overrides = sample_goal_overrides(base_chromosome, rng, gene_names)
    if not overrides:
        return base_chromosome
    return base_chromosome.with_overrides(overrides)


def assign_unique_goals(
    environment: Any,
    rng: random.Random,
    gene_names: Sequence[str] = INTRINSIC_REWARD_GENE_NAMES,
) -> int:
    """Give every alive agent in *environment* an independently sampled goal.

    Returns the number of agents whose goal was reassigned.  The reward genes
    are read straight off the chromosome by ``AgentCore._calculate_reward`` and
    are not projected into ``DecisionConfig``, so simply replacing
    ``agent.hyperparameter_chromosome`` is sufficient for the new goal to take
    effect on the next step.
    """
    count = 0
    for agent in list(environment.alive_agent_objects):
        chromosome = getattr(agent, "hyperparameter_chromosome", None)
        if chromosome is None:
            continue
        agent.hyperparameter_chromosome = sample_goal_chromosome(
            chromosome, rng, gene_names
        )
        count += 1
    return count


def assign_shared_goal(
    environment: Any,
    rng: random.Random,
    gene_names: Sequence[str] = INTRINSIC_REWARD_GENE_NAMES,
) -> int:
    """Give every alive agent in *environment* the *same* sampled goal.

    A single goal-gene override mapping is drawn once and applied to every
    agent, producing a homogeneous but off-default population objective.  This
    is the control that separates the mean-shift-off-default effect from the
    goal-heterogeneity effect measured by :func:`assign_unique_goals`.

    Returns the number of agents whose goal was reassigned.
    """
    agents = list(environment.alive_agent_objects)
    overrides: Optional[Dict[str, float]] = None
    count = 0
    for agent in agents:
        chromosome = getattr(agent, "hyperparameter_chromosome", None)
        if chromosome is None:
            continue
        if overrides is None:
            overrides = sample_goal_overrides(chromosome, rng, gene_names)
        if not overrides:
            continue
        agent.hyperparameter_chromosome = chromosome.with_overrides(overrides)
        count += 1
    return count


def _apply_control_arm(environment: Any, arm: str, seed: int) -> None:
    """Install the requested policy control on every agent in an environment."""
    if arm == "random":
        for index, agent in enumerate(list(environment.alive_agent_objects)):
            behavior = getattr(agent, "behavior", None)
            if behavior is None:
                continue
            if getattr(behavior, "_control_arm", None) != arm:
                rng = random.Random(seed + index)

                def _random_action(
                    _behavior, core, _state, enabled_actions=None, _rng=rng
                ):
                    return _rng.choice(enabled_actions or core.actions)

                behavior.decide_action = MethodType(_random_action, behavior)
                behavior._control_arm = arm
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
        decision_module._control_learning_disabled = True


@dataclass(frozen=True)
class IntrinsicGoalsExperimentConfig:
    """Configuration for :class:`IntrinsicGoalsExperiment`."""

    num_steps: int = 600
    seed: int = 42
    output_dir: str = "experiments/intrinsic_goals"
    record_interval: int = 1

    # Number of paired replicates.  Replicate ``r`` runs both arms with
    # ``seed + r`` so the two arms stay matched while the ensemble samples
    # run-to-run stochasticity.  ``num_replicates > 1`` unlocks the aggregate
    # statistics (per-arm mean/std and paired t-tests on the unique-vs-uniform
    # deltas) that are required to actually *assess* the effect.
    # Default matches MIN_RECOMMENDED_REPLICATES; fewer replicates emit a
    # low-replication warning unless ``require_min_replicates`` is set.
    num_replicates: int = MIN_RECOMMENDED_REPLICATES
    require_min_replicates: bool = False

    # Genes that define an agent's goal and are diversified in the ``unique`` arm.
    goal_genes: Tuple[str, ...] = INTRINSIC_REWARD_GENE_NAMES

    # Per-reproduction mutation applied to ALL genes (so goals keep drifting and
    # selection can act on them).  Reflect boundary keeps mutated goals off the
    # absorbing edges of their range.
    mutation_rate: float = 0.1
    mutation_scale: float = 0.1
    mutation_mode: MutationMode = MutationMode.GAUSSIAN
    boundary_mode: BoundaryMode = BoundaryMode.REFLECT

    # Density-dependent reproduction cost preset ("none"/"low"/"medium"/"high"
    # or a float in [0, 1]).  A little pressure makes selection on goals matter.
    selection_pressure: Any = "low"

    # Startup conditions tuned for a population that survives long enough to
    # observe goal-driven divergence (the default dev config is boom/bust).
    initial_agent_resource_level: Optional[float] = 12.0
    initial_resource_count: Optional[int] = 60

    # Optional override for the hard population cap (population.max_population).
    # The development environment caps at 50, which pins both arms against the
    # ceiling and masks the population-suppression effect; raising it restores
    # the boom/bust regime in which that effect was originally characterized.
    max_population: Optional[int] = None
    control_arms: Tuple[str, ...] = CONTROL_ARM_NAMES

    def __post_init__(self) -> None:
        if self.num_steps <= 0:
            raise ValueError("num_steps must be positive.")
        if self.record_interval <= 0:
            raise ValueError("record_interval must be positive.")
        if self.num_replicates <= 0:
            raise ValueError("num_replicates must be positive.")
        if len(set(self.control_arms)) != len(self.control_arms):
            raise ValueError("control_arms must not contain duplicates.")
        invalid_control_arms = set(self.control_arms) - set(CONTROL_ARM_NAMES)
        if invalid_control_arms:
            raise ValueError(
                f"Unsupported control arms: {sorted(invalid_control_arms)}. "
                f"Choose from {list(CONTROL_ARM_NAMES)}."
            )
        object.__setattr__(self, "mutation_mode", MutationMode(self.mutation_mode))
        object.__setattr__(self, "boundary_mode", BoundaryMode(self.boundary_mode))


@dataclass
class ArmResult:
    """Per-arm telemetry collected while running one simulation."""

    arm: str
    steps: List[int] = field(default_factory=list)
    population: List[int] = field(default_factory=list)
    births: List[int] = field(default_factory=list)
    deaths: List[int] = field(default_factory=list)
    # action_mix[action] -> list of per-step fractions of alive agents whose
    # most recent action was `action`.
    action_mix: Dict[str, List[float]] = field(default_factory=dict)
    # gene_means[gene] -> list of per-step population mean of that goal gene.
    gene_means: Dict[str, List[float]] = field(default_factory=dict)
    final_population: int = 0
    goal_diversity_start: Dict[str, float] = field(default_factory=dict)
    goal_diversity_end: Dict[str, float] = field(default_factory=dict)

    def summary(self) -> Dict[str, Any]:
        """Return a JSON-serializable summary of this arm."""
        mean_pop = statistics.mean(self.population) if self.population else 0.0
        peak_pop = max(self.population) if self.population else 0
        action_share = {
            action: (statistics.mean(values) if values else 0.0)
            for action, values in self.action_mix.items()
        }
        return {
            "arm": self.arm,
            "final_population": self.final_population,
            "mean_population": mean_pop,
            "peak_population": peak_pop,
            "total_births": sum(self.births),
            "total_deaths": sum(self.deaths),
            "mean_action_share": action_share,
            "goal_gene_mean_start": {
                gene: (values[0] if values else 0.0)
                for gene, values in self.gene_means.items()
            },
            "goal_gene_mean_end": {
                gene: (values[-1] if values else 0.0)
                for gene, values in self.gene_means.items()
            },
            "goal_diversity_start": self.goal_diversity_start,
            "goal_diversity_end": self.goal_diversity_end,
        }


@dataclass
class ReplicateResult:
    """All arms of a single paired replicate (one shared seed).

    ``arms`` maps each arm name in :data:`ARM_NAMES` to its result;
    ``comparisons`` maps each contrast name in :data:`ARM_CONTRASTS` to the
    ``treatment - baseline`` delta block for that pair.
    """

    index: int
    seed: int
    arms: Dict[str, ArmResult]
    comparisons: Dict[str, Dict[str, Any]]


@dataclass
class IntrinsicGoalsResult:
    """Combined result of the experiment.

    ``arms``/``comparisons`` mirror the first replicate for convenience.
    ``replicates`` holds every paired run and ``aggregate`` holds the
    cross-replicate statistics (present only when ``num_replicates > 1``).
    """

    arms: Dict[str, ArmResult]
    comparisons: Dict[str, Dict[str, Any]]
    replicates: List[ReplicateResult] = field(default_factory=list)
    aggregate: Optional[Dict[str, Any]] = None
    summary_path: Optional[str] = None
    figure_path: Optional[str] = None
    low_replication_warning: Optional[str] = None

    @property
    def uniform(self) -> ArmResult:
        return self.arms["uniform"]

    @property
    def shared(self) -> ArmResult:
        return self.arms["shared"]

    @property
    def unique(self) -> ArmResult:
        return self.arms["unique"]


class IntrinsicGoalsExperiment:
    """Run the uniform-vs-unique-goals comparison and persist artifacts."""

    def __init__(
        self,
        base_config: SimulationConfig,
        config: Optional[IntrinsicGoalsExperimentConfig] = None,
    ) -> None:
        self.base_config = base_config
        self.config = config or IntrinsicGoalsExperimentConfig()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        primary_endpoint: Optional[str] = None,
        planned_analysis: Optional[str] = None,
        correction_method: Optional[str] = None,
    ) -> IntrinsicGoalsResult:
        """Run every paired replicate and write the summary + figure(s)."""
        low_replication_warning = check_replication(
            self.config.num_replicates,
            require_min_replicates=self.config.require_min_replicates,
            unit="replicates",
        )
        os.makedirs(self.config.output_dir, exist_ok=True)
        seeds = [self.config.seed + index for index in range(self.config.num_replicates)]
        arm_names = (*GOAL_ARM_NAMES, *self.config.control_arms)
        contrasts = self._active_contrasts(arm_names)
        record_preregistration(
            self.config.output_dir,
            runner="IntrinsicGoalsExperiment",
            arms=list(arm_names),
            seeds=seeds,
            primary_endpoint=primary_endpoint or "final_population",
            planned_analysis=planned_analysis or "paired_ttest",
            correction_method=correction_method,
            parameters={
                "num_steps": self.config.num_steps,
                "num_replicates": self.config.num_replicates,
                "goal_genes": list(self.config.goal_genes),
                "control_arms": list(self.config.control_arms),
            },
        )

        replicates: List[ReplicateResult] = []
        for index in range(self.config.num_replicates):
            seed = self.config.seed + index
            logger.info(
                "intrinsic_goals_replicate_start",
                replicate=index,
                seed=seed,
                total=self.config.num_replicates,
            )
            replicates.append(self._run_replicate(index, seed, arm_names, contrasts))

        first = replicates[0]
        aggregate = (
            self._aggregate(replicates) if self.config.num_replicates > 1 else None
        )
        if aggregate is not None and low_replication_warning is not None:
            aggregate["low_replication_warning"] = low_replication_warning

        result = IntrinsicGoalsResult(
            arms=first.arms,
            comparisons=first.comparisons,
            replicates=replicates,
            aggregate=aggregate,
            low_replication_warning=low_replication_warning,
        )

        summary_payload = {
            "config": {
                "num_steps": self.config.num_steps,
                "seed": self.config.seed,
                "num_replicates": self.config.num_replicates,
                "arms": list(arm_names),
                "control_arms": list(self.config.control_arms),
                "goal_genes": list(self.config.goal_genes),
                "mutation_rate": self.config.mutation_rate,
                "mutation_scale": self.config.mutation_scale,
                "selection_pressure": self.config.selection_pressure,
                "max_population": self.config.max_population,
            },
            "replicates": [
                {
                    "index": rep.index,
                    "seed": rep.seed,
                    **{arm: rep.arms[arm].summary() for arm in arm_names},
                    "comparisons": rep.comparisons,
                }
                for rep in replicates
            ],
            "aggregate": aggregate,
            # Top-level convenience mirror of the first replicate.
            **{arm: first.arms[arm].summary() for arm in arm_names},
            "comparisons": first.comparisons,
        }
        # Record the caveat even when num_replicates == 1, where aggregate
        # statistics are not computed.
        if low_replication_warning is not None:
            summary_payload["low_replication_warning"] = low_replication_warning
        result.summary_path = os.path.join(
            self.config.output_dir, "intrinsic_goals_summary.json"
        )
        with open(result.summary_path, "w", encoding="utf-8") as handle:
            json.dump(summary_payload, handle, indent=2, default=str)

        if self.config.num_replicates > 1:
            result.figure_path = self._maybe_plot_aggregate(replicates, aggregate)
        else:
            result.figure_path = self._maybe_plot(first.arms)

        logger.info(
            "intrinsic_goals_experiment_complete",
            summary_path=result.summary_path,
            figure_path=result.figure_path,
            num_replicates=self.config.num_replicates,
        )
        return result

    def _run_replicate(
        self,
        index: int,
        seed: int,
        arm_names: Optional[Sequence[str]] = None,
        contrasts: Optional[Dict[str, Tuple[str, str]]] = None,
    ) -> ReplicateResult:
        """Run every arm with a single shared seed and pair their results."""
        if arm_names is None:
            arm_names = (*GOAL_ARM_NAMES, *self.config.control_arms)
        if contrasts is None:
            contrasts = self._active_contrasts(arm_names)
        if self.config.num_replicates > 1:
            rep_dir = os.path.join(self.config.output_dir, f"rep_{index:02d}")
        else:
            rep_dir = self.config.output_dir
        os.makedirs(rep_dir, exist_ok=True)

        arms = {}
        for arm_name in arm_names:
            goal_mode = arm_name if arm_name in GOAL_ARM_NAMES else BASELINE_ARM
            arms[arm_name] = self._run_arm(arm_name, goal_mode, seed, rep_dir)
        comparisons = {
            contrast: self._build_comparison(arms[baseline], arms[treatment])
            for contrast, (baseline, treatment) in contrasts.items()
        }
        return ReplicateResult(
            index=index,
            seed=seed,
            arms=arms,
            comparisons=comparisons,
        )

    @staticmethod
    def _active_contrasts(
        arm_names: Sequence[str],
    ) -> Dict[str, Tuple[str, str]]:
        available = set(arm_names)
        return {
            name: pair
            for name, pair in ARM_CONTRASTS.items()
            if set(pair).issubset(available)
        }

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _build_run_config(self) -> SimulationConfig:
        run_config = self.base_config.copy()
        # Isolate the manipulated variable: do NOT diversify any genes at
        # startup.  In the ``unique`` arm we diversify *only* the goal genes
        # ourselves in the environment-ready hook.
        run_config.initial_diversity = InitialDiversityConfig(mode=SeedingMode.NONE)

        if self.config.initial_agent_resource_level is not None:
            run_config.agent_behavior.initial_resource_level = float(
                self.config.initial_agent_resource_level
            )
        if self.config.initial_resource_count is not None:
            run_config.resources.initial_resources = int(
                self.config.initial_resource_count
            )
        if self.config.max_population is not None:
            run_config.population.max_population = int(self.config.max_population)
        return run_config

    def _make_policy(self, seed: int) -> IntrinsicEvolutionPolicy:
        return IntrinsicEvolutionPolicy(
            enabled=True,
            mutation_rate=self.config.mutation_rate,
            mutation_scale=self.config.mutation_scale,
            mutation_mode=self.config.mutation_mode,
            boundary_mode=self.config.boundary_mode,
            selection_pressure=self.config.selection_pressure,
            seed=seed,
        )

    def _run_arm(
        self, arm_name: str, goal_mode: str, seed: int, out_dir: str
    ) -> ArmResult:
        logger.info(
            "intrinsic_goals_arm_start",
            arm=arm_name,
            goal_mode=goal_mode,
            seed=seed,
        )
        run_config = self._build_run_config()
        policy = self._make_policy(seed)
        # A dedicated RNG for goal sampling keeps the two arms aligned on the
        # shared simulation seed while still giving reproducible goals.
        goal_rng = random.Random(seed + 1)

        arm = ArmResult(arm=arm_name)
        for action in TRACKED_ACTIONS:
            arm.action_mix[action] = []
        for gene in self.config.goal_genes:
            arm.gene_means[gene] = []

        prev_ids: set = set()

        def _on_environment_ready(environment: Any) -> None:
            nonlocal prev_ids
            environment.intrinsic_evolution_policy = policy
            environment.intrinsic_evolution_rng = random.Random(seed)
            if arm_name in CONTROL_ARM_NAMES:
                _apply_control_arm(environment, arm_name, seed)
            if goal_mode == "unique":
                n = assign_unique_goals(environment, goal_rng, self.config.goal_genes)
                logger.info(
                    "intrinsic_goals_assigned", arm=arm_name, agents=n, mode=goal_mode
                )
            elif goal_mode == "shared":
                n = assign_shared_goal(environment, goal_rng, self.config.goal_genes)
                logger.info(
                    "intrinsic_goals_assigned", arm=arm_name, agents=n, mode=goal_mode
                )
            prev_ids = {a.agent_id for a in environment.alive_agent_objects}
            arm.goal_diversity_start = self._goal_diversity(environment)

        def _on_step_end(environment: Any, step: int) -> None:
            nonlocal prev_ids
            if arm_name in CONTROL_ARM_NAMES:
                _apply_control_arm(environment, arm_name, seed)
            if step % self.config.record_interval != 0:
                return
            alive = list(environment.alive_agent_objects)
            current_ids = {a.agent_id for a in alive}
            births = len(current_ids - prev_ids)
            deaths = len(prev_ids - current_ids)
            prev_ids = current_ids

            arm.steps.append(step)
            arm.population.append(len(alive))
            arm.births.append(births)
            arm.deaths.append(deaths)

            self._record_action_mix(arm, alive)
            self._record_gene_means(arm, alive)

        path = os.path.join(out_dir, arm_name)
        os.makedirs(path, exist_ok=True)
        environment = run_simulation(
            num_steps=self.config.num_steps,
            config=run_config,
            path=path,
            save_config=True,
            seed=seed,
            disable_console_logging=True,
            on_environment_ready=_on_environment_ready,
            on_step_end=_on_step_end,
        )

        arm.final_population = len(list(environment.alive_agent_objects))
        arm.goal_diversity_end = self._goal_diversity(environment)
        return arm

    @staticmethod
    def _record_action_mix(arm: ArmResult, alive: Sequence[Any]) -> None:
        counts: Counter = Counter()
        for agent in alive:
            name = getattr(agent, "last_action_name", None)
            if name is None:
                continue
            counts[name] += 1
        denom = float(sum(counts.values())) if counts else 1.0
        for action in arm.action_mix:
            arm.action_mix[action].append(counts.get(action, 0) / denom)

    def _record_gene_means(self, arm: ArmResult, alive: Sequence[Any]) -> None:
        per_gene: Dict[str, List[float]] = {gene: [] for gene in self.config.goal_genes}
        for agent in alive:
            chromosome = getattr(agent, "hyperparameter_chromosome", None)
            if chromosome is None:
                continue
            weights = reward_weights_from_chromosome(chromosome)
            for gene in self.config.goal_genes:
                if gene in weights:
                    per_gene[gene].append(weights[gene])
        for gene in self.config.goal_genes:
            values = per_gene[gene]
            arm.gene_means[gene].append(statistics.mean(values) if values else 0.0)

    def _goal_diversity(self, environment: Any) -> Dict[str, float]:
        """Population standard deviation of each goal gene (a diversity proxy)."""
        per_gene: Dict[str, List[float]] = {gene: [] for gene in self.config.goal_genes}
        for agent in list(environment.alive_agent_objects):
            chromosome = getattr(agent, "hyperparameter_chromosome", None)
            if chromosome is None:
                continue
            weights = reward_weights_from_chromosome(chromosome)
            for gene in self.config.goal_genes:
                if gene in weights:
                    per_gene[gene].append(weights[gene])
        return {
            gene: (statistics.pstdev(values) if len(values) > 1 else 0.0)
            for gene, values in per_gene.items()
        }

    def _build_comparison(
        self, baseline: ArmResult, treatment: ArmResult
    ) -> Dict[str, Any]:
        b_sum = baseline.summary()
        t_sum = treatment.summary()
        action_share_delta = {
            action: t_sum["mean_action_share"].get(action, 0.0)
            - b_sum["mean_action_share"].get(action, 0.0)
            for action in baseline.action_mix
        }
        return {
            "baseline": baseline.arm,
            "treatment": treatment.arm,
            "final_population_delta": t_sum["final_population"]
            - b_sum["final_population"],
            "mean_population_delta": t_sum["mean_population"] - b_sum["mean_population"],
            "total_births_delta": t_sum["total_births"] - b_sum["total_births"],
            "total_deaths_delta": t_sum["total_deaths"] - b_sum["total_deaths"],
            "action_share_delta_treatment_minus_baseline": action_share_delta,
            "start_goal_diversity": {
                baseline.arm: b_sum["goal_diversity_start"],
                treatment.arm: t_sum["goal_diversity_start"],
            },
            "end_goal_diversity": {
                baseline.arm: b_sum["goal_diversity_end"],
                treatment.arm: t_sum["goal_diversity_end"],
            },
        }

    # ------------------------------------------------------------------
    # Aggregation across replicates
    # ------------------------------------------------------------------

    @staticmethod
    def _scalar_metrics(summary: Dict[str, Any]) -> Dict[str, float]:
        """Flatten one arm summary into the scalar metrics we aggregate."""
        metrics: Dict[str, float] = {
            "mean_population": float(summary["mean_population"]),
            "final_population": float(summary["final_population"]),
            "peak_population": float(summary["peak_population"]),
            "total_births": float(summary["total_births"]),
            "total_deaths": float(summary["total_deaths"]),
        }
        for action, share in summary["mean_action_share"].items():
            metrics[f"action_share[{action}]"] = float(share)
        metrics["goal_diversity_end_sum"] = float(
            sum(summary["goal_diversity_end"].values())
        )
        return metrics

    @staticmethod
    def _paired_record(
        baseline_vals: np.ndarray, treatment_vals: np.ndarray, n: int
    ) -> Dict[str, Any]:
        """Paired ``treatment - baseline`` stats for one metric across replicates."""
        deltas = treatment_vals - baseline_vals
        d_mean = float(np.mean(deltas))
        d_std = float(np.std(deltas, ddof=1)) if n > 1 else 0.0
        d_sem = d_std / np.sqrt(n) if n > 1 else 0.0
        if n > 1 and d_sem > 0.0:
            t_res = paired_ttest(treatment_vals, baseline_vals)
            ci = [t_res.ci_low, t_res.ci_high]
            t_stat = float(t_res.statistic)
            p_value = float(t_res.pvalue)
            cohen_dz = cohens_dz(treatment_vals, baseline_vals, zero_var="zero")
        else:
            ci = [d_mean, d_mean]
            t_stat = float("nan")
            p_value = float("nan")
            cohen_dz = 0.0
        return {
            "delta_mean": d_mean,
            "delta_std": d_std,
            "delta_sem": float(d_sem),
            "ci95": ci,
            "t_stat": t_stat,
            "p_value": p_value,
            "cohen_dz": cohen_dz,
            "significant_p05": bool(p_value < 0.05) if not np.isnan(p_value) else False,
            "n": n,
        }

    def _aggregate(self, replicates: Sequence[ReplicateResult]) -> Dict[str, Any]:
        """Compute per-arm descriptive stats and paired contrast tests.

        For every scalar metric we report each arm's mean/std/sem across
        replicates, and — for each contrast in :data:`ARM_CONTRASTS` — a
        *paired* analysis of the per-seed delta (``treatment - baseline``):
        mean, std, sem, a 95% CI, and a two-sided paired t-test
        (:func:`farm.stats.paired_ttest`).  Pairing removes shared seed-level
        variance, which is the whole reason the arms share a seed.

        ``paired_deltas`` is keyed by contrast name, e.g. ``unique_minus_uniform``
        (total effect), ``shared_minus_uniform`` (mean-shift off the tuned
        default), and ``unique_minus_shared`` (pure goal heterogeneity).
        """
        arm_metrics: Dict[str, List[Dict[str, float]]] = {
            arm: [self._scalar_metrics(rep.arms[arm].summary()) for rep in replicates]
            for arm in replicates[0].arms
        }
        metric_names = list(next(iter(arm_metrics.values()))[0].keys())
        n = len(replicates)

        def _describe(values: np.ndarray) -> Dict[str, float]:
            std = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
            sem = std / np.sqrt(values.size) if values.size > 1 else 0.0
            return {
                "mean": float(np.mean(values)),
                "std": std,
                "sem": float(sem),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
            }

        arm_vals: Dict[str, Dict[str, np.ndarray]] = {
            arm: {
                name: np.array([m[name] for m in arm_metrics[arm]], dtype=float)
                for name in metric_names
            }
            for arm in arm_metrics
        }

        per_arm: Dict[str, Dict[str, Any]] = {
            arm: {name: _describe(arm_vals[arm][name]) for name in metric_names}
            for arm in arm_vals
        }

        paired: Dict[str, Dict[str, Any]] = {}
        contrasts = self._active_contrasts(tuple(arm_vals))
        for contrast, (baseline, treatment) in contrasts.items():
            paired[contrast] = {
                name: self._paired_record(
                    arm_vals[baseline][name], arm_vals[treatment][name], n
                )
                for name in metric_names
            }

        return {
            "num_replicates": n,
            "seeds": [rep.seed for rep in replicates],
            "arms": list(arm_vals),
            "contrasts": {c: list(pair) for c, pair in contrasts.items()},
            "per_arm": per_arm,
            "paired_deltas": paired,
        }

    def _maybe_plot(self, arms: Dict[str, ArmResult]) -> Optional[str]:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception as exc:  # pragma: no cover - plotting is optional
            logger.warning("intrinsic_goals_plot_skipped", reason=str(exc))
            return None

        arm_colors = {
            "uniform": "#1f77b4",
            "shared": "#ff7f0e",
            "unique": "#d62728",
            "random": "#2ca02c",
            "no_learning": "#9467bd",
        }
        unique = arms["unique"]
        arm_names = tuple(arms)

        fig, axes = plt.subplots(2, 2, figsize=(13, 9))

        ax = axes[0][0]
        for arm_name in arm_names:
            arm = arms[arm_name]
            ax.plot(
                arm.steps,
                arm.population,
                label=f"{arm_name} goals",
                color=arm_colors[arm_name],
            )
        ax.set_title("Population over time")
        ax.set_xlabel("step")
        ax.set_ylabel("alive agents")
        ax.legend()

        # Mean action share per arm (grouped bar comparison).
        ax = axes[0][1]
        actions = list(TRACKED_ACTIONS)
        x = range(len(actions))
        offsets = {
            arm: (index - (len(arm_names) - 1) / 2) * 0.18
            for index, arm in enumerate(arm_names)
        }
        bar_width = min(0.8 / len(arm_names), 0.25)
        for arm_name in arm_names:
            arm = arms[arm_name]
            share = [
                statistics.mean(arm.action_mix[a]) if arm.action_mix.get(a) else 0.0
                for a in actions
            ]
            ax.bar(
                [i + offsets[arm_name] for i in x],
                share,
                width=bar_width,
                label=arm_name,
                color=arm_colors[arm_name],
            )
        ax.set_xticks(list(x))
        ax.set_xticklabels(actions, rotation=45, ha="right")
        ax.set_title("Mean action mix")
        ax.set_ylabel("fraction of agents")
        ax.legend()

        # Goal-gene drift (unique arm): how the population mean of each goal
        # gene moves under selection.
        ax = axes[1][0]
        for gene in self.config.goal_genes:
            series = unique.gene_means.get(gene, [])
            if series:
                ax.plot(unique.steps, series, label=gene.replace("reward_", ""))
        ax.set_title("Goal-gene population mean (unique arm)")
        ax.set_xlabel("step")
        ax.set_ylabel("mean weight")
        ax.legend(fontsize=7, ncol=2)

        # Goal diversity start vs end (unique arm): std-dev per gene.
        ax = axes[1][1]
        genes = list(self.config.goal_genes)
        start = [unique.goal_diversity_start.get(g, 0.0) for g in genes]
        end = [unique.goal_diversity_end.get(g, 0.0) for g in genes]
        y = range(len(genes))
        ax.barh([i + 0.2 for i in y], start, height=0.4, label="start", color="#2ca02c")
        ax.barh([i - 0.2 for i in y], end, height=0.4, label="end", color="#9467bd")
        ax.set_yticks(list(y))
        ax.set_yticklabels([g.replace("reward_", "") for g in genes], fontsize=7)
        ax.set_title("Goal diversity (std) start vs end (unique arm)")
        ax.set_xlabel("population std of gene")
        ax.legend()

        fig.suptitle("Intrinsic goals: uniform vs shared vs unique reward functions", fontsize=14)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        figure_path = os.path.join(
            self.config.output_dir, "intrinsic_goals_comparison.png"
        )
        fig.savefig(figure_path, dpi=120)
        plt.close(fig)
        return figure_path

    def _maybe_plot_aggregate(
        self, replicates: Sequence[ReplicateResult], aggregate: Dict[str, Any]
    ) -> Optional[str]:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except Exception as exc:  # pragma: no cover - plotting is optional
            logger.warning("intrinsic_goals_plot_skipped", reason=str(exc))
            return None

        arm_colors = {
            "uniform": "#1f77b4",
            "shared": "#ff7f0e",
            "unique": "#d62728",
            "random": "#2ca02c",
            "no_learning": "#9467bd",
        }
        contrast_colors = {
            "unique_minus_uniform": "#d62728",
            "shared_minus_uniform": "#ff7f0e",
            "unique_minus_shared": "#9467bd",
            "unique_minus_random": "#2ca02c",
            "unique_minus_no_learning": "#17becf",
        }

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # 1) Population over time: mean +/- std band across replicates, per arm.
        ax = axes[0][0]
        arm_names = tuple(aggregate["arms"])
        max_len = max(
            len(r.arms[arm].population) for r in replicates for arm in arm_names
        )
        steps = None
        for r in replicates:
            for arm in arm_names:
                if len(r.arms[arm].population) == max_len:
                    steps = r.arms[arm].steps
                    break
            if steps is not None:
                break
        for arm_name in arm_names:
            stack = np.zeros((len(replicates), max_len), dtype=float)
            for i, r in enumerate(replicates):
                pop = r.arms[arm_name].population
                stack[i, : len(pop)] = pop
            mean = stack.mean(axis=0)
            std = stack.std(axis=0, ddof=1) if stack.shape[0] > 1 else np.zeros_like(mean)
            ax.plot(steps, mean, label=f"{arm_name} (mean)", color=arm_colors[arm_name])
            ax.fill_between(
                steps, mean - std, mean + std, color=arm_colors[arm_name], alpha=0.2
            )
        ax.set_title(f"Population over time (n={len(replicates)} seeds, mean ± std)")
        ax.set_xlabel("step")
        ax.set_ylabel("alive agents")
        ax.legend()

        # 2) Mean action share per arm with std error bars across replicates.
        ax = axes[0][1]
        actions = list(TRACKED_ACTIONS)
        per_arm = aggregate["per_arm"]
        x = np.arange(len(actions))
        offsets = {
            arm: (index - (len(arm_names) - 1) / 2) * 0.18
            for index, arm in enumerate(arm_names)
        }
        bar_width = min(0.8 / len(arm_names), 0.25)
        for arm_name in arm_names:
            means = [per_arm[arm_name][f"action_share[{a}]"]["mean"] for a in actions]
            stds = [per_arm[arm_name][f"action_share[{a}]"]["std"] for a in actions]
            ax.bar(
                x + offsets[arm_name],
                means,
                yerr=stds,
                width=bar_width,
                label=arm_name,
                color=arm_colors[arm_name],
                capsize=3,
            )
        ax.set_xticks(list(x))
        ax.set_xticklabels(actions, rotation=45, ha="right")
        ax.set_title("Mean action mix (± std across seeds)")
        ax.set_ylabel("fraction of agents")
        ax.legend()

        # 3) Population deltas decomposed by contrast (mean-shift vs heterogeneity).
        ax = axes[1][0]
        key_metrics = [
            "mean_population",
            "final_population",
            "peak_population",
            "total_births",
            "total_deaths",
        ]
        paired = aggregate["paired_deltas"]
        y = np.arange(len(key_metrics))
        contrasts = list(aggregate["paired_deltas"])
        bar_h = 0.8 / len(contrasts)
        for j, contrast in enumerate(contrasts):
            block = paired[contrast]
            means = [block[m]["delta_mean"] for m in key_metrics]
            errs = [
                (block[m]["ci95"][1] - block[m]["ci95"][0]) / 2.0 for m in key_metrics
            ]
            offset = (j - (len(contrasts) - 1) / 2.0) * bar_h
            ax.barh(
                y + offset,
                means,
                xerr=errs,
                height=bar_h,
                color=contrast_colors[contrast],
                capsize=3,
                label=contrast.replace("_", " "),
            )
        ax.axvline(0.0, color="black", linewidth=0.8)
        ax.set_yticks(list(y))
        ax.set_yticklabels(key_metrics)
        ax.set_title("Paired population Δ by contrast, 95% CI")
        ax.set_xlabel("Δ (treatment − baseline)")
        ax.legend(fontsize=7)

        # 4) Per-action-share paired deltas (unique − uniform) with 95% CI.
        ax = axes[1][1]
        headline = paired["unique_minus_uniform"]
        means = [headline[f"action_share[{a}]"]["delta_mean"] for a in actions]
        errs = [
            (
                headline[f"action_share[{a}]"]["ci95"][1]
                - headline[f"action_share[{a}]"]["ci95"][0]
            )
            / 2.0
            for a in actions
        ]
        colors = [
            "#2ca02c" if headline[f"action_share[{a}]"]["significant_p05"] else "#7f7f7f"
            for a in actions
        ]
        y = np.arange(len(actions))
        ax.barh(y, means, xerr=errs, color=colors, capsize=4)
        ax.axvline(0.0, color="black", linewidth=0.8)
        ax.set_yticks(list(y))
        ax.set_yticklabels(actions)
        ax.set_title("Action-share Δ (unique − uniform), 95% CI\ngreen = p<0.05")
        ax.set_xlabel("Δ fraction of agents")

        fig.suptitle(
            f"Intrinsic goals: uniform vs shared vs unique ({len(replicates)} paired seeds)",
            fontsize=14,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        figure_path = os.path.join(
            self.config.output_dir, "intrinsic_goals_aggregate.png"
        )
        fig.savefig(figure_path, dpi=120)
        plt.close(fig)
        return figure_path
