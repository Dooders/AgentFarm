"""Intrinsic evolution experiment runner.

Runs a single long simulation in which each agent carries its own
:class:`HyperparameterChromosome` and offspring inherit it (with optional
crossover and configurable mutation).  Selection emerges from the resource
environment itself: agents that survive and reproduce pass their
hyperparameters on; lineages that fail die out.

Compare with :mod:`farm.runners.evolution_experiment`, which runs an outer-loop
GA *between* simulations.  Both runners are complementary, not substitutes.
"""

from __future__ import annotations

import json
import math
import os
import random
import signal
from dataclasses import asdict, dataclass, field
from types import FrameType
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

from farm.config import SimulationConfig
from farm.core.agent.config.component_configs import ReproductionPressureConfig
from farm.core.agent.core import compute_effective_reproduction_cost
from farm.core.hyperparameter_chromosome import (
    BoundaryMode,
    CrossoverMode,
    HyperparameterChromosome,
    MutationMode,
    compute_gene_statistics,
    validate_gene_names,
)
from farm.core.inheritance_telemetry import InheritanceTelemetry
from farm.core.initial_diversity import (
    InitialDiversityConfig,
    SeedingMode,
)
from farm.core.policy_inheritance import (
    P2_PLASTICITY_DAMPING,
    P3_REPLAY_BUFFER_LIMIT,
    P4_BLEND_ALPHA,
    P4_FITNESS_GATE_MIN_RESOURCES,
    capture_birth_policy,
)
from farm.core.simulation import run_simulation
from farm.provenance.preregistration import effective_environment_seed, record_preregistration
from farm.runners.cohort_runner import CONTROL_ARM_NAMES, _apply_control_arm
from farm.runners.gene_trajectory_logger import GeneTrajectoryLogger, VALID_SCALERS
from farm.runners.intrinsic_evolution_checkpoint import (
    build_checkpoint_payload,
    clear_checkpoint,
    has_resumable_checkpoint,
    load_checkpoint_payload,
    restore_environment_from_checkpoint,
    save_checkpoint,
)
from farm.utils.logging import get_logger

logger = get_logger(__name__)


CoparentStrategy = Literal["nearest_alive_same_type", "random_alive_same_type"]
SelectionPressurePreset = Literal["none", "low", "medium", "high"]
InitialConditionsProfileName = Literal["stable", "stress", "exploratory", "legacy"]
InheritanceMode = Literal["baldwinian", "lamarckian", "p2", "p3", "p4", "dose"]

# One JSON row per birth, written when the policy sets ``log_births``.
BIRTH_LOG_FILENAME = "births.jsonl"

# ── Selection-pressure preset definitions ─────────────────────────────────────
# Each preset maps to a ReproductionPressureConfig with sensible defaults that
# give progressively stronger selection without requiring the user to tune raw
# coefficients.  "none" is the identity (no density cost).

_SELECTION_PRESSURE_PRESETS: Dict[str, ReproductionPressureConfig] = {
    "none": ReproductionPressureConfig(
        local_density_radius=5.0,
        local_density_coefficient=0.0,
        global_carrying_capacity=0,
        global_carrying_capacity_coefficient=0.0,
    ),
    "low": ReproductionPressureConfig(
        local_density_radius=5.0,
        local_density_coefficient=0.5,
        global_carrying_capacity=0,
        global_carrying_capacity_coefficient=0.0,
    ),
    "medium": ReproductionPressureConfig(
        local_density_radius=5.0,
        local_density_coefficient=1.0,
        global_carrying_capacity=100,
        global_carrying_capacity_coefficient=0.5,
    ),
    "high": ReproductionPressureConfig(
        local_density_radius=5.0,
        local_density_coefficient=2.0,
        global_carrying_capacity=100,
        global_carrying_capacity_coefficient=1.0,
    ),
}


def _preset_or_scale_to_pressure_config(
    selection_pressure: Any,
) -> ReproductionPressureConfig:
    """Derive a :class:`ReproductionPressureConfig` from a preset name or scale.

    - A ``str`` must be one of ``"none"``, ``"low"``, ``"medium"``, ``"high"``
      and maps to the corresponding preset.
    - A ``float`` in *[0, 1]* is treated as a linear scale factor applied to
      the ``"high"`` preset's coefficients.
    """
    if isinstance(selection_pressure, str):
        if selection_pressure not in _SELECTION_PRESSURE_PRESETS:
            raise ValueError(
                f"selection_pressure preset must be one of "
                f"{list(_SELECTION_PRESSURE_PRESETS)}; got {selection_pressure!r}."
            )
        return _SELECTION_PRESSURE_PRESETS[selection_pressure]
    if isinstance(selection_pressure, bool):
        raise TypeError(
            f"selection_pressure must be a str preset or float in [0, 1]; "
            f"got {type(selection_pressure).__name__!r}."
        )
    if isinstance(selection_pressure, (int, float)):
        scale = float(selection_pressure)
        if not 0.0 <= scale <= 1.0:
            raise ValueError(
                "selection_pressure as a float must be in [0, 1]; "
                f"got {scale}."
            )
        high = _SELECTION_PRESSURE_PRESETS["high"]
        return ReproductionPressureConfig(
            local_density_radius=high.local_density_radius,
            local_density_coefficient=high.local_density_coefficient * scale,
            global_carrying_capacity=high.global_carrying_capacity,
            global_carrying_capacity_coefficient=high.global_carrying_capacity_coefficient * scale,
        )
    raise TypeError(
        f"selection_pressure must be a str preset or float in [0, 1]; "
        f"got {type(selection_pressure).__name__!r}."
    )


# ── Initial-conditions preset definitions ─────────────────────────────────────
# Each preset bundles overrides for agent starting resources, environmental
# resource count, and regeneration rates.  "stable" is the default and is
# tuned to reduce the early boom-bust transient common in fresh simulations.
# "legacy" applies no overrides and reproduces the pre-feature behavior.

@dataclass(frozen=True)
class _InitialConditionsPreset:
    """Internal container for the values that an initial-conditions preset sets."""

    initial_agent_resource_level: Optional[float]
    """Starting resource level for each newly-spawned agent (``None`` = no override)."""
    initial_resource_count: Optional[int]
    """Number of resource nodes placed at simulation start (``None`` = no override)."""
    resource_regen_rate: Optional[float]
    """Per-step probability of a resource node regenerating (``None`` = no override)."""
    resource_regen_amount: Optional[int]
    """Amount regenerated per node per step when regeneration fires (``None`` = no override)."""


_INITIAL_CONDITIONS_PRESETS: Dict[str, _InitialConditionsPreset] = {
    # stable: higher agent and environment resources → agents survive early steps,
    # reproduce sooner, and the population stabilizes without a sharp spike/crash.
    #
    # Rationale for specific values:
    #   initial_agent_resource_level=20: agents start with ~2–4× the default
    #     fallback level (5) so they can gather and meet the default
    #     min_reproduction_resources threshold (8) within the first few steps
    #     rather than starving before they find food.
    #   initial_resource_count=30: 50% more resource nodes than the default (20)
    #     ensures food density is high enough for the whole starting population.
    #   resource_regen_rate=0.15: ~50% higher than the default (0.1) so that
    #     the environment recovers quickly after the initial feeding burst.
    #   resource_regen_amount=3: slightly above the default (2) to keep per-node
    #     regeneration meaningful while not making resources unlimited.
    "stable": _InitialConditionsPreset(
        initial_agent_resource_level=20,
        initial_resource_count=30,
        resource_regen_rate=0.15,
        resource_regen_amount=3,
    ),
    # stress: scarce resources → intense early selection; use when studying
    # how quickly adaptive traits emerge under pressure.
    #
    # Rationale:
    #   initial_agent_resource_level=3: well below the default, forcing
    #     immediate resource-seeking and creating strong early mortality.
    #   initial_resource_count=10: half the default node count; food scarcity
    #     is the dominant selection pressure from step 1.
    #   resource_regen_rate=0.05: slow recovery prevents any surplus from
    #     building up; only the most efficient foragers survive.
    #   resource_regen_amount=1: minimal per-node yield amplifies scarcity.
    "stress": _InitialConditionsPreset(
        initial_agent_resource_level=3,
        initial_resource_count=10,
        resource_regen_rate=0.05,
        resource_regen_amount=1,
    ),
    # exploratory: moderate resources similar to defaults; intended for runs
    # focused on genetic diversity rather than survival pressure.
    #
    # Rationale: values match the SimulationConfig defaults (resource_regen_rate=0.1,
    # resource_regen_amount=2, initial_resources=20) with a modest agent resource
    # bump (12 vs the fallback 5) so agents are not immediately at risk
    # while still experiencing meaningful selection.
    "exploratory": _InitialConditionsPreset(
        initial_agent_resource_level=12,
        initial_resource_count=20,
        resource_regen_rate=0.1,
        resource_regen_amount=2,
    ),
    # legacy: no overrides; reproduces pre-InitialConditionsConfig behavior
    # exactly so existing benchmarks and comparisons remain valid.
    "legacy": _InitialConditionsPreset(
        initial_agent_resource_level=None,
        initial_resource_count=None,
        resource_regen_rate=None,
        resource_regen_amount=None,
    ),
}


# ── Stable sub-profile overrides ──────────────────────────────────────────────
# Named perturbations of the "stable" preset used to study how buffer level
# (initial agent resources / environmental supply) shifts speciation
# trajectories.  Used by ``scripts/run_stable_profile_seed_sweep.py`` and the
# matching analyzer.  Promoted into the runner module so callers don't need
# to maintain a parallel copy.

STABLE_SUB_PROFILES: Dict[str, Dict[str, Any]] = {
    "conservative": {
        "initial_agent_resource_level": 8,
        "initial_resource_count": 32,
        "resource_regen_rate": 0.14,
        "resource_regen_amount": 3,
    },
    "balanced": {
        "initial_agent_resource_level": 10,
        "initial_resource_count": 34,
        "resource_regen_rate": 0.15,
        "resource_regen_amount": 3,
    },
    "buffered": {
        "initial_agent_resource_level": 12,
        "initial_resource_count": 36,
        "resource_regen_rate": 0.16,
        "resource_regen_amount": 3,
    },
}


@dataclass(frozen=True)
class InitialConditionsConfig:
    """Initial-conditions configuration for an intrinsic evolution run.

    Controls the starting state of the simulation (agent resources, environmental
    resources, and regeneration rates) to reduce or shape early boom-bust dynamics.

    Profiles
    --------
    ``profile`` selects a named preset:

    - ``"stable"`` *(default)*: Higher agent and environment resources reduce the
      early growth/death wave while preserving normal adaptive dynamics thereafter.
    - ``"stress"``: Scarce resources amplify early selection pressure; useful for
      studying rapid adaptation.
    - ``"exploratory"``: Moderate resources with default regeneration; a neutral
      baseline for genetic-diversity research.
    - ``"legacy"``: No overrides; exactly reproduces behavior from before this
      feature was introduced.  Use to run apples-to-apples comparisons with older
      runs.
    - ``None``: Skip preset application entirely; only explicit manual overrides
      below are applied (all default to ``None``, i.e., no override).

    Manual overrides
    ----------------
    All override fields default to ``None`` (meaning "use the preset value or
    leave the base config unchanged").  Non-``None`` values always win over the
    preset.

    ``warmup_steps``
    ----------------
    When > 0 the simulation runs for ``warmup_steps`` extra steps *before* the
    main telemetry window.  Gene-trajectory snapshots are suppressed during the
    warmup phase so the persistent artifacts reflect only the stabilized
    population.  The ``startup_transient_metrics`` in
    :class:`IntrinsicEvolutionResult` are still computed from the very first
    ``transient_window`` steps regardless of warmup.

    ``transient_window``
    --------------------
    Number of *post-environment-ready* steps used to derive startup-transient
    metrics (peak birth rate, peak death rate, oscillation amplitude).  Defaults
    to 50.  Does not affect the total number of steps run.
    """

    profile: Optional[InitialConditionsProfileName] = "stable"
    # Per-field manual overrides (win over preset when set)
    initial_agent_resource_level: Optional[float] = None
    initial_resource_count: Optional[int] = None
    resource_regen_rate: Optional[float] = None
    resource_regen_amount: Optional[int] = None
    warmup_steps: int = 0
    transient_window: int = 50

    def __post_init__(self) -> None:
        if self.profile is not None and self.profile not in _INITIAL_CONDITIONS_PRESETS:
            raise ValueError(
                f"profile must be one of {list(_INITIAL_CONDITIONS_PRESETS)} or None; "
                f"got {self.profile!r}."
            )
        if self.initial_agent_resource_level is not None:
            if isinstance(self.initial_agent_resource_level, bool) or not isinstance(
                self.initial_agent_resource_level, (int, float)
            ):
                raise ValueError(
                    "initial_agent_resource_level must be a finite number when set; "
                    f"got {type(self.initial_agent_resource_level).__name__}."
                )
            if (
                not math.isfinite(float(self.initial_agent_resource_level))
                or float(self.initial_agent_resource_level) < 0.0
            ):
                raise ValueError(
                    "initial_agent_resource_level must be a finite non-negative number when set."
                )
        if self.initial_resource_count is not None and self.initial_resource_count < 0:
            raise ValueError("initial_resource_count must be non-negative when set.")
        if self.resource_regen_rate is not None:
            if (
                not math.isfinite(self.resource_regen_rate)
                or self.resource_regen_rate < 0.0
                or self.resource_regen_rate > 1.0
            ):
                raise ValueError(
                    "resource_regen_rate must be a finite value between 0.0 and 1.0 when set."
                )
        if self.resource_regen_amount is not None and self.resource_regen_amount < 0:
            raise ValueError("resource_regen_amount must be non-negative when set.")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be non-negative.")
        if self.transient_window < 1:
            raise ValueError("transient_window must be at least 1.")

    def resolve(self) -> Dict[str, Any]:
        """Return the effective settings after merging preset defaults with manual overrides.

        The returned dict always contains the following keys:
        ``initial_agent_resource_level``, ``initial_resource_count``,
        ``resource_regen_rate``, ``resource_regen_amount``,
        ``warmup_steps``, ``transient_window``.
        Values may be ``None`` when neither a preset nor a manual override supplies them.
        """
        if self.profile is not None:
            preset = _INITIAL_CONDITIONS_PRESETS[self.profile]
            resolved: Dict[str, Any] = {
                "initial_agent_resource_level": preset.initial_agent_resource_level,
                "initial_resource_count": preset.initial_resource_count,
                "resource_regen_rate": preset.resource_regen_rate,
                "resource_regen_amount": preset.resource_regen_amount,
            }
        else:
            resolved = {
                "initial_agent_resource_level": None,
                "initial_resource_count": None,
                "resource_regen_rate": None,
                "resource_regen_amount": None,
            }

        # Manual overrides win over preset defaults.
        if self.initial_agent_resource_level is not None:
            resolved["initial_agent_resource_level"] = self.initial_agent_resource_level
        if self.initial_resource_count is not None:
            resolved["initial_resource_count"] = self.initial_resource_count
        if self.resource_regen_rate is not None:
            resolved["resource_regen_rate"] = self.resource_regen_rate
        if self.resource_regen_amount is not None:
            resolved["resource_regen_amount"] = self.resource_regen_amount

        resolved["warmup_steps"] = self.warmup_steps
        resolved["transient_window"] = self.transient_window
        return resolved

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-friendly dict including the resolved effective values."""
        resolved = self.resolve()
        return {
            "profile": self.profile,
            "resolved": {
                k: v for k, v in resolved.items()
                if k not in ("warmup_steps", "transient_window")
            },
            "initial_agent_resource_level": self.initial_agent_resource_level,
            "initial_resource_count": self.initial_resource_count,
            "resource_regen_rate": self.resource_regen_rate,
            "resource_regen_amount": self.resource_regen_amount,
            "warmup_steps": self.warmup_steps,
            "transient_window": self.transient_window,
        }


def _compute_startup_transient_metrics(
    birth_rates: List[float],
    death_rates: List[float],
    populations: List[int],
    transient_window: int,
) -> Dict[str, Any]:
    """Compute startup-transient summary statistics from per-step series.

    Parameters
    ----------
    birth_rates:
        Realized birth rates for the first N steps.
    death_rates:
        Realized death rates for the first N steps.
    populations:
        Alive-agent counts for the first N steps.
    transient_window:
        Configured window size (recorded even when fewer steps were observed).

    Returns
    -------
    Dict with keys ``peak_birth_rate``, ``peak_death_rate``,
    ``oscillation_amplitude``, ``n_steps_observed``, and ``transient_window``.
    """
    n = len(birth_rates)
    if n == 0:
        return {
            "peak_birth_rate": 0.0,
            "peak_death_rate": 0.0,
            "oscillation_amplitude": 0,
            "n_steps_observed": 0,
            "transient_window": transient_window,
        }
    return {
        "peak_birth_rate": max(birth_rates),
        "peak_death_rate": max(death_rates),
        "oscillation_amplitude": max(populations) - min(populations) if populations else 0,
        "n_steps_observed": n,
        "transient_window": transient_window,
    }


@dataclass(frozen=True)
class IntrinsicEvolutionPolicy:
    """Policy controlling per-agent chromosome inheritance during a sim.

    When attached to an :class:`Environment` (as ``intrinsic_evolution_policy``)
    and ``enabled`` is ``True``, :meth:`AgentCore.reproduce` will derive each
    child's chromosome by optionally crossing the parent with a co-parent and
    then mutating the result according to these settings.  When the policy is
    absent or disabled, children inherit the parent's chromosome unchanged.

    Attributes:
        enabled: Master switch for in-situ chromosome inheritance.
        mutation_rate / mutation_scale / mutation_mode: Per-reproduction
            mutation parameters threaded through to
            :func:`mutate_chromosome`.
        boundary_mode / interior_bias_fraction: Boundary handling for mutated
            values; matches semantics in :class:`BoundaryMode`.
        fixed_genes: Genes that reproduction never mutates, so children inherit
            them unchanged. Founders get theirs from the initial-diversity
            config, which has its own ``fixed_genes``. Set both to hold a gene
            at one value for a whole run.
        crossover_enabled: When ``True``, reproduction picks a co-parent and
            runs :func:`crossover_chromosomes` before mutation.
        crossover_mode / blend_alpha / num_crossover_points: Crossover
            operator settings (see :class:`CrossoverMode`).
        coparent_strategy: How to pick the co-parent. Accepted values are
            ``"nearest_alive_same_type"`` and
            ``"random_alive_same_type"``. By default, both strategies filter
            to alive agents of the same ``agent_type``; the ``nearest`` variant
            is deterministic-modulo-tiebreak and reflects spatial sociality,
            while the ``random`` variant is uniform over the candidate pool.
            When ``allow_cross_type_pollination`` is ``True``, the same
            selection behavior applies but the candidate pool expands to alive
            agents of any ``agent_type``.
        coparent_max_radius: Optional spatial cap on the co-parent search;
            ``None`` means unbounded.
        allow_cross_type_pollination: When ``True``, the co-parent candidate
            pool includes agents of any ``agent_type``, enabling cross-type
            gene flow.  When ``False`` (default), only agents with the same
            ``agent_type`` as the reproducing agent are eligible.
        seed: Optional seed for the policy's RNG; when ``None`` the runner
            seeds from its own configured seed.
        selection_pressure: Convenience knob that sets density-dependent
            reproduction costs.  Accepts a named preset (``"none"``,
            ``"low"``, ``"medium"``, ``"high"``) or a float in *[0, 1]*
            that scales the ``"high"`` preset's coefficients.  When set,
            ``reproduction_pressure`` is derived automatically and any
            explicit ``reproduction_pressure`` value is ignored.  When
            ``None`` (default), ``reproduction_pressure`` is used as-is.
        reproduction_pressure: Fine-grained density-dependent cost config.
            Ignored when ``selection_pressure`` is not ``None``.
        inheritance_mode: Offspring policy-state inheritance mode.
            ``"baldwinian"`` keeps cold-start offspring policies (default).
            ``"lamarckian"`` (P1) attempts compatible policy warm-starts.
            ``"p2"`` adds plasticity damping: weights are inherited with a
            lowered initial learning rate and exploration rate (ε) so the
            inherited weights are not immediately overwritten.
            ``"p3"`` adds continuation machinery: weights plus optimizer state
            and a bounded replay-buffer slice are transferred so the offspring
            continues the parent's learning trajectory.
            ``"p4"`` applies a gated/blended transfer: a fitness gate screens
            the parent, and weights are blended as
            ``θ_child = α·θ_parent + (1−α)·θ_init`` to bound local-niche
            lock-in.
            ``"dose"`` starts the child from its parent's birth network plus
            ``warmstart_dose`` of what the parent has learned since (#1330).
        warmstart_plasticity_damping: P2 damping factor in ``(0, 1]`` applied
            to the child's inherited learning rate and exploration rate.
        warmstart_replay_buffer_limit: P3 cap (>= 1) on the number of replay
            transitions transferred from parent to child.
        warmstart_blend_alpha: P4 blend coefficient in ``[0, 1]`` weighting the
            parent's policy in ``θ_child = α·θ_parent + (1−α)·θ_init``.
        warmstart_fitness_gate_min_resources: P4 minimum parent resource level
            (>= 0) required to clear the fitness gate.
        newborn_epsilon: Exploration rate in ``[0, 1]`` that every offspring
            starts with, in every ``inheritance_mode``. It overrides the
            child's ``epsilon_start`` gene and P2's damped ε, so arms differ in
            what they inherit and not in how often newborns use it. The
            child's ``epsilon_decay`` and ``epsilon_min`` genes still apply
            from there. ``None`` (default) leaves each mode's own starting
            value. Founders are not affected.
        warmstart_dose: Share of the parent's learning passed on in ``"dose"``
            mode, in ``[0, 1]``. 0 gives the parent's birth network and 1 its
            current one.
        warmstart_scramble: In ``"dose"`` mode, shuffle the learned change
            within each weight tensor before applying it. A control that moves
            the child as far from the birth network without passing on what was
            learned.
        cold_birth_share: Share of births in ``[0, 1]`` that start cold, whatever
            ``inheritance_mode`` says. Each birth is drawn from ``seed`` and the
            child's ID, so the draws repeat exactly and use none of the
            simulation's random numbers. A share between 0 and 1 therefore needs a
            ``seed``. 0 (default) lets every birth follow ``inheritance_mode``.
        track_birth_policy: Keep a copy of every agent's birth network, and save
            it in checkpoints. Always on in ``"dose"`` mode. Turn it on in other
            modes when a later run will need the parents' birth networks. Costs
            one network per living agent.
        log_births: Write one row per birth to ``births.jsonl``: child, parent,
            how the child started, and the parent's age and training updates.
            ``mode`` is the start that child got, so it is ``"baldwinian"`` for one
            that drew a cold start.
    """

    enabled: bool = True
    mutation_rate: float = 0.1
    mutation_scale: float = 0.1
    mutation_mode: MutationMode = MutationMode.GAUSSIAN
    boundary_mode: BoundaryMode = BoundaryMode.CLAMP
    interior_bias_fraction: float = 1e-3
    fixed_genes: Tuple[str, ...] = ()
    crossover_enabled: bool = False
    crossover_mode: CrossoverMode = CrossoverMode.UNIFORM
    blend_alpha: float = 0.5
    num_crossover_points: int = 2
    coparent_strategy: CoparentStrategy = "nearest_alive_same_type"
    coparent_max_radius: Optional[float] = None
    allow_cross_type_pollination: bool = False
    seed: Optional[int] = None
    selection_pressure: Union[SelectionPressurePreset, float, None] = None
    inheritance_mode: InheritanceMode = "baldwinian"
    warmstart_plasticity_damping: float = P2_PLASTICITY_DAMPING
    warmstart_replay_buffer_limit: int = P3_REPLAY_BUFFER_LIMIT
    warmstart_blend_alpha: float = P4_BLEND_ALPHA
    warmstart_fitness_gate_min_resources: float = P4_FITNESS_GATE_MIN_RESOURCES
    newborn_epsilon: Optional[float] = None
    warmstart_dose: float = 1.0
    warmstart_scramble: bool = False
    cold_birth_share: float = 0.0
    track_birth_policy: bool = False
    log_births: bool = False
    reproduction_pressure: ReproductionPressureConfig = field(
        default_factory=ReproductionPressureConfig
    )

    def __post_init__(self) -> None:
        if not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError("mutation_rate must be between 0 and 1.")
        if self.mutation_scale < 0.0:
            raise ValueError("mutation_scale must be non-negative.")
        if self.interior_bias_fraction < 0.0:
            raise ValueError("interior_bias_fraction must be non-negative.")
        if self.blend_alpha < 0.0:
            raise ValueError("blend_alpha must be non-negative.")
        if self.num_crossover_points < 1:
            raise ValueError("num_crossover_points must be at least 1.")
        if self.coparent_max_radius is not None and self.coparent_max_radius < 0.0:
            raise ValueError("coparent_max_radius must be non-negative when set.")
        # Coerce string-friendly enum values to enum instances, raising if invalid.
        object.__setattr__(self, "mutation_mode", MutationMode(self.mutation_mode))
        object.__setattr__(self, "boundary_mode", BoundaryMode(self.boundary_mode))
        object.__setattr__(self, "crossover_mode", CrossoverMode(self.crossover_mode))
        object.__setattr__(self, "fixed_genes", validate_gene_names("fixed_genes", self.fixed_genes))
        if self.coparent_strategy not in ("nearest_alive_same_type", "random_alive_same_type"):
            raise ValueError(
                "coparent_strategy must be 'nearest_alive_same_type' or 'random_alive_same_type'."
            )
        if self.inheritance_mode not in ("baldwinian", "lamarckian", "p2", "p3", "p4", "dose"):
            raise ValueError(
                "inheritance_mode must be one of 'baldwinian', 'lamarckian', 'p2', 'p3', 'p4', 'dose'."
            )
        if not 0.0 < self.warmstart_plasticity_damping <= 1.0:
            raise ValueError(
                "warmstart_plasticity_damping must be in the interval (0, 1]."
            )
        if self.warmstart_replay_buffer_limit < 1:
            raise ValueError("warmstart_replay_buffer_limit must be at least 1.")
        if not 0.0 <= self.warmstart_blend_alpha <= 1.0:
            raise ValueError("warmstart_blend_alpha must be between 0 and 1.")
        if self.warmstart_fitness_gate_min_resources < 0.0:
            raise ValueError(
                "warmstart_fitness_gate_min_resources must be non-negative."
            )
        if self.newborn_epsilon is not None and not 0.0 <= self.newborn_epsilon <= 1.0:
            raise ValueError("newborn_epsilon must be between 0 and 1 when set.")
        if not 0.0 <= self.warmstart_dose <= 1.0:
            raise ValueError("warmstart_dose must be between 0 and 1.")
        if not 0.0 <= self.cold_birth_share <= 1.0:
            raise ValueError("cold_birth_share must be between 0 and 1.")
        if 0.0 < self.cold_birth_share < 1.0 and self.seed is None:
            raise ValueError("cold_birth_share draws each birth from the policy's seed, so set one.")
        # Derive reproduction_pressure from the selection_pressure preset/scale when set.
        if self.selection_pressure is not None:
            derived = _preset_or_scale_to_pressure_config(self.selection_pressure)
            object.__setattr__(self, "reproduction_pressure", derived)

    @property
    def tracks_birth_policy(self) -> bool:
        """Whether agents keep a copy of the network they started life with."""
        return self.track_birth_policy or self.inheritance_mode == "dose"


@dataclass(frozen=True)
class SpeciationConfig:
    """Speciation-tracking configuration for the intrinsic-evolution runner.

    Mirrors the speciation-related kwargs of
    :class:`farm.runners.gene_trajectory_logger.GeneTrajectoryLogger`, with
    ``enabled=False`` by default so existing call sites remain unchanged.

    All validation is delegated to ``GeneTrajectoryLogger`` at construction
    time so the rules live in one place.
    """

    enabled: bool = False
    algorithm: str = "gmm"
    max_k: int = 5
    seed: int = 0
    scaler: str = "none"

    def __post_init__(self) -> None:
        if self.algorithm not in ("gmm", "dbscan"):
            raise ValueError("speciation algorithm must be 'gmm' or 'dbscan'.")
        if self.scaler not in VALID_SCALERS:
            raise ValueError(
                f"speciation scaler must be one of {VALID_SCALERS!r}; got {self.scaler!r}."
            )
        if self.max_k < 1:
            raise ValueError("speciation max_k must be at least 1.")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "algorithm": self.algorithm,
            "max_k": self.max_k,
            "seed": self.seed,
            "scaler": self.scaler,
        }


@dataclass(frozen=True)
class IntrinsicEvolutionExperimentConfig:
    """Top-level config for the intrinsic evolution runner.

    ``install_default_initial_diversity`` keeps historical behavior by
    installing the runner's independent-mutation defaults when the provided
    base config still has ``initial_diversity.mode=none``. Set it to ``False``
    to preserve an explicit ``none`` mode (monoculture start) unchanged.

    ``initial_conditions`` controls the starting state of the simulation to
    reduce early boom-bust dynamics.  Defaults to the ``"stable"`` profile;
    use ``InitialConditionsConfig(profile="legacy")`` to reproduce the
    pre-feature behavior exactly.

    ``speciation`` controls cluster-based speciation tracking inside the
    gene-trajectory logger.  Defaults to ``enabled=False``; set
    ``SpeciationConfig(enabled=True, ...)`` to emit speciation indices and
    cluster-lineage records into the run's output directory.

    ``keep_checkpoint`` saves a checkpoint of the last step and leaves it in
    ``output_dir`` when the run finishes, so other runs can start from it. By
    default the checkpoint is deleted on completion.

    ``control_arm`` replaces every agent's policy with a control: ``"random"``
    picks actions uniformly and ``"no_learning"`` never trains. Each random-arm
    agent draws from its own RNG, seeded from the run seed and ``agent_id``.
    Checkpoints save that RNG state, so a resumed ``control_arm="random"`` run
    matches an uninterrupted run. Older checkpoints without the saved state
    still load and reseed from the agent ID.
    """

    num_steps: int = 2000
    snapshot_interval: int = 100
    checkpoint_interval: Optional[int] = None
    install_default_initial_diversity: bool = True
    initial_conditions: InitialConditionsConfig = field(
        default_factory=InitialConditionsConfig
    )
    policy: IntrinsicEvolutionPolicy = field(default_factory=IntrinsicEvolutionPolicy)
    speciation: SpeciationConfig = field(default_factory=SpeciationConfig)
    output_dir: Optional[str] = None
    seed: Optional[int] = None
    resume: bool = False
    keep_checkpoint: bool = False
    control_arm: Optional[str] = None

    def __post_init__(self) -> None:
        if self.control_arm is not None and self.control_arm not in CONTROL_ARM_NAMES:
            raise ValueError(f"control_arm must be one of {list(CONTROL_ARM_NAMES)} or None; got {self.control_arm!r}.")
        if self.num_steps < 1:
            raise ValueError("num_steps must be at least 1.")
        if self.snapshot_interval < 1:
            raise ValueError("snapshot_interval must be at least 1.")
        if self.checkpoint_interval is not None and self.checkpoint_interval < 1:
            raise ValueError("checkpoint_interval must be at least 1 when set.")

    def resolved_checkpoint_interval(self) -> int:
        """Checkpoint cadence; defaults to ``snapshot_interval`` when unset."""
        if self.checkpoint_interval is None:
            return int(self.snapshot_interval)
        return int(self.checkpoint_interval)


@dataclass
class IntrinsicEvolutionResult:
    """Summary of an intrinsic evolution run.

    ``num_steps_completed`` may be smaller than ``config.num_steps`` if the
    population went extinct early (mirroring ``run_simulation`` semantics).
    ``final_gene_statistics`` is empty when the final population is empty.
    ``startup_transient_metrics`` summarises the early boom-bust characteristics
    of the run; keys: ``peak_birth_rate``, ``peak_death_rate``,
    ``oscillation_amplitude``, ``n_steps_observed``, ``transient_window``.
    """

    num_steps_completed: int
    final_population: int
    final_gene_statistics: Dict[str, Dict[str, float]]
    startup_transient_metrics: Dict[str, Any] = field(default_factory=dict)


class IntrinsicEvolutionExperiment:
    """Run a single simulation in which agents carry inheritable chromosomes."""

    def __init__(
        self,
        base_config: SimulationConfig,
        config: IntrinsicEvolutionExperimentConfig,
    ) -> None:
        self.base_config = base_config
        self.config = config

    def run(
        self,
        primary_endpoint: Optional[str] = None,
        planned_analysis: Optional[str] = None,
        correction_method: Optional[str] = None,
    ) -> IntrinsicEvolutionResult:
        """Execute the configured number of steps and persist artifacts."""
        seed = self.config.seed if self.config.policy.seed is None else self.config.policy.seed
        simulation_seed = effective_environment_seed(self.config.seed, self.base_config.seed)
        record_preregistration(
            self.config.output_dir,
            runner="IntrinsicEvolutionExperiment",
            arms=["intrinsic_evolution"],
            seeds=[simulation_seed],
            primary_endpoint=primary_endpoint or "final_population",
            planned_analysis=planned_analysis,
            correction_method=correction_method,
            parameters={
                "num_steps": self.config.num_steps,
                "snapshot_interval": self.config.snapshot_interval,
                "policy_seed": seed,
                "simulation_seed": simulation_seed,
                "install_default_initial_diversity": self.config.install_default_initial_diversity,
                "policy": asdict(self.config.policy),
                "initial_conditions": asdict(self.config.initial_conditions),
                "control_arm": self.config.control_arm,
            },
        )
        rng = random.Random(seed)
        run_config = self.base_config.copy()

        if self.config.output_dir:
            os.makedirs(self.config.output_dir, exist_ok=True)

        policy = self.config.policy
        resume_payload = None
        resume_start_step = 0
        if self.config.resume and self.config.output_dir and has_resumable_checkpoint(
            self.config.output_dir, self.config.num_steps
        ):
            resume_payload = load_checkpoint_payload(self.config.output_dir)
            if resume_payload is not None:
                resume_start_step = int(resume_payload["logical_step"])
                logger.info(
                    "intrinsic_evolution_resuming_from_checkpoint",
                    output_dir=self.config.output_dir,
                    logical_step=resume_start_step,
                )

        speciation = self.config.speciation
        gene_logger = GeneTrajectoryLogger(
            output_dir=self.config.output_dir,
            snapshot_interval=self.config.snapshot_interval,
            append=resume_payload is not None,
            enable_speciation=speciation.enabled,
            speciation_algorithm=speciation.algorithm,
            speciation_max_k=speciation.max_k,
            speciation_seed=speciation.seed,
            speciation_scaler=speciation.scaler,
        )
        if resume_payload is not None:
            gene_logger.import_state(resume_payload.get("gene_logger_state"))

        # ── Apply initial-conditions overrides ───────────────────────────────
        # Resolve the effective initial-condition settings by merging the
        # selected profile defaults with any explicit per-field overrides.
        if self.config.initial_conditions.profile == "stable":
            logger.info(
                "intrinsic_evolution_initial_conditions_profile_applied",
                profile="stable",
                note=(
                    "stable profile modifies startup resources; set profile='legacy' "
                    "for parity with pre-profile behavior."
                ),
            )
        resolved_ic = self.config.initial_conditions.resolve()
        if resolved_ic.get("initial_agent_resource_level") is not None:
            resolved_ic["initial_agent_resource_level"] = float(
                resolved_ic["initial_agent_resource_level"]
            )
            run_config.agent_behavior.initial_resource_level = resolved_ic[
                "initial_agent_resource_level"
            ]
        if resolved_ic.get("initial_resource_count") is not None:
            resolved_ic["initial_resource_count"] = int(
                resolved_ic["initial_resource_count"]
            )
            run_config.resources.initial_resources = resolved_ic[
                "initial_resource_count"
            ]
        if resolved_ic.get("resource_regen_rate") is not None:
            resolved_ic["resource_regen_rate"] = float(
                resolved_ic["resource_regen_rate"]
            )
            run_config.resources.resource_regen_rate = resolved_ic[
                "resource_regen_rate"
            ]
        if resolved_ic.get("resource_regen_amount") is not None:
            resolved_ic["resource_regen_amount"] = int(
                resolved_ic["resource_regen_amount"]
            )
            run_config.resources.resource_regen_amount = resolved_ic[
                "resource_regen_amount"
            ]

        effective_warmup: int = int(resolved_ic.get("warmup_steps", 0))
        transient_window: int = int(resolved_ic.get("transient_window", 50))
        total_sim_steps = self.config.num_steps + effective_warmup
        checkpoint_interval = self.config.resolved_checkpoint_interval()

        # The intrinsic-evolution runner relies on a non-monoculture starting
        # population.  When the caller has not customized the platform-wide
        # initial-diversity config, install the runner's defaults so seeding
        # happens inside run_simulation.  Boundary handling mirrors the
        # per-reproduction policy so seeded values respect the same invariants
        # the policy enforces during the loop.  Skip when resuming — the
        # checkpoint already carries the live population.
        if (
            resume_payload is None
            and self.config.install_default_initial_diversity
            and run_config.initial_diversity.mode is SeedingMode.NONE
        ):
            run_config.initial_diversity = InitialDiversityConfig(
                mode=SeedingMode.INDEPENDENT_MUTATION,
                mutation_rate=1.0,
                mutation_scale=0.2,
                mutation_mode=policy.mutation_mode,
                boundary_mode=policy.boundary_mode,
                interior_bias_fraction=policy.interior_bias_fraction,
                seed=seed,
                fixed_genes=policy.fixed_genes,
            )

        if policy.log_births and self.config.output_dir:
            # Births after the checkpoint happen again in a resumed run.
            _reset_birth_log(self.config.output_dir, keep_before_step=resume_start_step)

        latest_step = resume_start_step
        latest_population = 0
        latest_gene_statistics: Dict[str, Dict[str, float]] = {}
        latest_diversity_metrics: Optional[Any] = None
        latest_inheritance_metrics: Dict[str, Any] = InheritanceTelemetry().to_dict()

        # Startup-transient metric accumulators (filled for the first
        # transient_window post-environment-ready steps).
        _transient_birth_rates: List[float] = []
        _transient_death_rates: List[float] = []
        _transient_populations: List[int] = []
        if resume_payload is not None:
            transient = resume_payload.get("transient_state") or {}
            _transient_birth_rates = list(transient.get("birth_rates") or [])
            _transient_death_rates = list(transient.get("death_rates") or [])
            _transient_populations = list(transient.get("populations") or [])

        # Track agent IDs from the previous step to compute birth/death rates.
        prev_agent_ids: set = set()
        stop_requested = {"value": False}

        def _agent_telemetry_key(agent: Any) -> tuple:
            """Stable per-agent key: string id when set, else object identity."""
            return (getattr(agent, "agent_id", None), id(agent))

        resume_environment = None
        if resume_payload is not None:
            resume_environment = restore_environment_from_checkpoint(
                resume_payload,
                config=run_config,
                path=self.config.output_dir,
                policy=policy,
                policy_rng=rng,
            )
            prev_agent_ids = {
                _agent_telemetry_key(a) for a in resume_environment.alive_agent_objects
            }
            latest_population = len(resume_environment.alive_agent_objects)
            if self.config.control_arm is not None:
                _install_control_arm(resume_environment, self.config.control_arm, simulation_seed or 0)

        def _write_checkpoint(environment: Any, logical_step: int) -> None:
            if not self.config.output_dir or logical_step <= 0:
                return
            is_kept_final_step = self.config.keep_checkpoint and logical_step == total_sim_steps
            if (
                logical_step % checkpoint_interval != 0
                and not stop_requested["value"]
                and not is_kept_final_step
            ):
                return
            try:
                gene_logger.flush()
                payload = build_checkpoint_payload(
                    environment=environment,
                    logical_step=logical_step,
                    num_steps_configured=self.config.num_steps,
                    total_sim_steps=total_sim_steps,
                    effective_warmup=effective_warmup,
                    simulation_id=str(
                        getattr(environment, "simulation_id", "intrinsic-evolution")
                    ),
                    policy_rng=rng,
                    gene_logger_state=gene_logger.export_state(),
                    transient_state={
                        "birth_rates": list(_transient_birth_rates),
                        "death_rates": list(_transient_death_rates),
                        "populations": list(_transient_populations),
                    },
                )
                save_checkpoint(self.config.output_dir, payload)
            except Exception as exc:
                logger.warning(
                    "intrinsic_evolution_checkpoint_failed",
                    logical_step=logical_step,
                    error=str(exc),
                )

        def _capture_current_state(environment: Any, step: int) -> None:
            """Capture the same state we emit to the trajectory logger.

            The simulation loop performs a final post-loop environment update.
            To keep metadata/result summaries aligned with persisted telemetry,
            derive final result fields from the last callback-observed state.
            """
            nonlocal latest_step, latest_population, latest_gene_statistics
            nonlocal latest_inheritance_metrics
            alive_agents = list(environment.alive_agent_objects)
            chromosomes: List[HyperparameterChromosome] = [
                agent.hyperparameter_chromosome
                for agent in alive_agents
                if getattr(agent, "hyperparameter_chromosome", None) is not None
            ]
            latest_step = step
            latest_population = len(alive_agents)
            latest_gene_statistics = compute_gene_statistics(
                chromosomes,
                evolvable_only=True,
            )
            telemetry = getattr(environment, "inheritance_telemetry", None)
            if isinstance(telemetry, InheritanceTelemetry):
                latest_inheritance_metrics = telemetry.to_dict()
            _write_checkpoint(environment, step)
            if stop_requested["value"]:
                raise KeyboardInterrupt("checkpoint-and-stop requested")

        def _compute_step_telemetry(
            environment: Any, prev_ids: set
        ) -> Dict[str, Any]:
            """Compute selection-pressure telemetry for the current step.

            Returns a dict of extra fields for the trajectory record:
            - ``mean_reproduction_cost``: average effective reproduction cost
              over alive agents (using the current density).
            - ``realized_birth_rate``: births / previous population (0 when
              the previous population was 0).
            - ``realized_death_rate``: deaths / previous population (0 when
              the previous population was 0).
            - ``effective_selection_strength``: coefficient of variation (std /
              mean) of per-agent effective reproduction costs; a proxy for the
              opportunity-for-selection imposed by density-dependent costs.
            """

            alive_agents = list(environment.alive_agent_objects)
            current_ids = {_agent_telemetry_key(a) for a in alive_agents}

            prev_pop = len(prev_ids)
            births = len(current_ids - prev_ids)
            deaths = len(prev_ids - current_ids)

            realized_birth_rate = births / prev_pop if prev_pop > 0 else 0.0
            realized_death_rate = deaths / prev_pop if prev_pop > 0 else 0.0

            # Per-agent effective reproduction costs — only computed when at
            # least one pressure coefficient is non-zero, to avoid O(N) spatial
            # neighbour queries on every step when pressure is disabled.
            pressure = getattr(policy, "reproduction_pressure", None)
            pressure_active = pressure is not None and (
                getattr(pressure, "local_density_coefficient", 0.0) > 0.0
                or getattr(pressure, "global_carrying_capacity_coefficient", 0.0) > 0.0
            )
            effective_costs: List[float] = []
            if pressure_active:
                for agent in alive_agents:
                    repro_comp = (
                        agent.get_component("reproduction")
                        if callable(getattr(agent, "get_component", None))
                        else None
                    )
                    if repro_comp is None:
                        continue
                    base = getattr(getattr(repro_comp, "config", None), "offspring_cost", 0.0)
                    effective_costs.append(compute_effective_reproduction_cost(agent, base))

            if effective_costs:
                import statistics

                mean_cost = statistics.mean(effective_costs)
                if len(effective_costs) > 1 and mean_cost > 0:
                    std_cost = statistics.stdev(effective_costs)
                    sel_strength = std_cost / mean_cost
                else:
                    sel_strength = 0.0
            else:
                mean_cost = 0.0
                sel_strength = 0.0

            return {
                "mean_reproduction_cost": mean_cost,
                "realized_birth_rate": realized_birth_rate,
                "realized_death_rate": realized_death_rate,
                "effective_selection_strength": sel_strength,
            }

        def _on_environment_ready(environment: Any) -> None:
            nonlocal prev_agent_ids, latest_diversity_metrics
            environment.intrinsic_evolution_policy = policy
            environment.intrinsic_evolution_rng = rng
            environment.inheritance_telemetry = InheritanceTelemetry()
            if policy.tracks_birth_policy:
                for agent in environment.alive_agent_objects:
                    capture_birth_policy(agent)
            if self.config.control_arm is not None:
                _install_control_arm(environment, self.config.control_arm, simulation_seed or 0)
            # Initial diversity seeding now happens inside run_simulation
            # before this hook fires; capture the metrics so they can be
            # included in the persisted experiment metadata.
            latest_diversity_metrics = getattr(
                environment, "initial_diversity_metrics", None
            )
            # At step 0 there is no previous step, so birth/death rates are 0.
            alive_agents = list(environment.alive_agent_objects)
            prev_agent_ids = {_agent_telemetry_key(a) for a in alive_agents}
            # Only record the initial snapshot when there is no warmup phase;
            # warmup runs silence the logger until the population has stabilized.
            if effective_warmup == 0:
                gene_logger.snapshot(environment, step=0)
            _capture_current_state(environment, step=0)

        def _on_step_end(environment: Any, step: int) -> None:
            nonlocal prev_agent_ids
            logical_step = step + 1
            if policy.log_births and self.config.output_dir:
                _append_births(self.config.output_dir, environment.inheritance_telemetry.drain_births())
            extra = _compute_step_telemetry(environment, prev_agent_ids)
            alive_agents = list(environment.alive_agent_objects)
            prev_agent_ids = {_agent_telemetry_key(a) for a in alive_agents}

            # Accumulate startup-transient metrics for the first
            # transient_window post-environment-ready steps (regardless of
            # whether those steps fall inside a warmup phase).
            if logical_step <= transient_window:
                _transient_birth_rates.append(extra["realized_birth_rate"])
                _transient_death_rates.append(extra["realized_death_rate"])
                _transient_populations.append(len(alive_agents))

            # Suppress trajectory snapshots during the warmup phase so
            # persisted artifacts only cover the stabilized population.
            if logical_step > effective_warmup:
                post_warmup_step = logical_step - effective_warmup
                gene_logger.snapshot(environment, step=post_warmup_step, extra_fields=extra)

            _capture_current_state(environment, step=logical_step)

        previous_sigterm = signal.getsignal(signal.SIGTERM)
        previous_sigint = signal.getsignal(signal.SIGINT)

        def _request_stop(signum: int, frame: Optional[FrameType]) -> None:
            stop_requested["value"] = True
            logger.warning("intrinsic_evolution_stop_signal", signum=signum)

        try:
            signal.signal(signal.SIGTERM, _request_stop)
            signal.signal(signal.SIGINT, _request_stop)
            run_simulation(
                num_steps=total_sim_steps,
                config=run_config,
                path=self.config.output_dir,
                save_config=False,
                seed=self.config.seed,
                on_environment_ready=(
                    None if resume_environment is not None else _on_environment_ready
                ),
                on_step_end=_on_step_end,
                environment=resume_environment,
                start_step=resume_start_step,
            )
        except KeyboardInterrupt:
            # Checkpoint already written in _capture_current_state when stop was
            # requested; re-raise so the process exits without claiming completion.
            raise
        finally:
            signal.signal(signal.SIGTERM, previous_sigterm)
            signal.signal(signal.SIGINT, previous_sigint)
            gene_logger.close()

        startup_transient_metrics = _compute_startup_transient_metrics(
            _transient_birth_rates,
            _transient_death_rates,
            _transient_populations,
            transient_window,
        )

        # num_steps_completed is relative to the post-warmup window.
        post_warmup_latest = max(0, latest_step - effective_warmup)
        result = IntrinsicEvolutionResult(
            num_steps_completed=min(self.config.num_steps, post_warmup_latest),
            final_population=latest_population,
            final_gene_statistics=latest_gene_statistics,
            startup_transient_metrics=startup_transient_metrics,
        )
        resolved_ic["max_population"] = int(run_config.population.max_population)
        self._persist(
            result,
            initial_diversity_config=run_config.initial_diversity,
            initial_diversity_metrics=latest_diversity_metrics,
            resolved_initial_conditions=resolved_ic,
            inheritance_metrics=latest_inheritance_metrics,
        )
        if self.config.output_dir and not self.config.keep_checkpoint:
            clear_checkpoint(self.config.output_dir)
        logger.info(
            "intrinsic_evolution_completed",
            output_dir=self.config.output_dir,
            num_steps_completed=result.num_steps_completed,
            final_population=result.final_population,
        )
        return result

    def _persist(
        self,
        result: IntrinsicEvolutionResult,
        *,
        initial_diversity_config: InitialDiversityConfig,
        initial_diversity_metrics: Optional[Any] = None,
        resolved_initial_conditions: Optional[Dict[str, Any]] = None,
        inheritance_metrics: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not self.config.output_dir:
            return
        metadata_path = os.path.join(
            self.config.output_dir, "intrinsic_evolution_metadata.json"
        )
        payload: Dict[str, Any] = {
            "num_steps_completed": result.num_steps_completed,
            "num_steps_configured": self.config.num_steps,
            "snapshot_interval": self.config.snapshot_interval,
            "final_population": result.final_population,
            "final_gene_statistics": result.final_gene_statistics,
            "startup_transient_metrics": result.startup_transient_metrics,
            "policy": _serialize_policy(self.config.policy),
            "initial_conditions": self.config.initial_conditions.to_dict(),
            "resolved_initial_conditions": resolved_initial_conditions,
            "initial_diversity": initial_diversity_config.to_dict(),
            "initial_diversity_metrics": (
                initial_diversity_metrics.to_dict()
                if initial_diversity_metrics is not None
                else None
            ),
            "policy_inheritance_metrics": (
                inheritance_metrics
                if inheritance_metrics is not None
                else InheritanceTelemetry().to_dict()
            ),
            "speciation": self.config.speciation.to_dict(),
            "seed": self.config.seed,
            "control_arm": self.config.control_arm,
        }
        with open(metadata_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)


def _install_control_arm(environment: Any, arm: str, seed: int) -> None:
    """Put every agent under ``arm``, including each newborn as it joins.

    The end of the step would be too late for a newborn. One that inherited its
    parent's experience can train in the step it is born.
    """
    add_agent = environment.add_agent

    def _add_controlled_agent(*args: Any, **kwargs: Any) -> None:
        add_agent(*args, **kwargs)
        _apply_control_arm(environment, arm, seed)

    environment.add_agent = _add_controlled_agent
    _apply_control_arm(environment, arm, seed)


def _append_births(output_dir: str, rows: List[Dict[str, Any]]) -> None:
    """Append birth rows to the run's birth log."""
    if not rows:
        return
    with open(os.path.join(output_dir, BIRTH_LOG_FILENAME), "a", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in rows)


def _reset_birth_log(output_dir: str, *, keep_before_step: int) -> None:
    """Drop logged births from ``keep_before_step`` onwards (all of them at 0)."""
    path = os.path.join(output_dir, BIRTH_LOG_FILENAME)
    kept: List[str] = []
    if keep_before_step > 0 and os.path.isfile(path):
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    # The run stopped partway through writing this line.
                    continue
                if row["step"] < keep_before_step:
                    kept.append(line)
    with open(path, "w", encoding="utf-8") as handle:
        handle.writelines(kept)


def _serialize_policy(policy: IntrinsicEvolutionPolicy) -> Dict[str, Any]:
    """Render policy as a JSON-friendly dict, coercing enums to their values."""
    raw = asdict(policy)
    for key in ("mutation_mode", "boundary_mode", "crossover_mode"):
        value = raw.get(key)
        if hasattr(value, "value"):
            raw[key] = value.value
    return raw
