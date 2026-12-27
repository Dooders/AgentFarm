"""Intrinsic-evolution experiment for wildlife-ecology thresholds.

The experiment asks where intrinsically evolving populations cross
ecological, population, and community thresholds of the kind described
in wildlife ecology: a small change in a driving variable produces a
large, abrupt, and often irreversible change in persistence.

Each cell is a single intrinsic-evolution simulation. Agents carry
heritable hyperparameter chromosomes; selection comes from survival and
reproduction in a shared resource world. The runner sweeps four driving
variables that map onto the ecology literature:

- ``ecological_productivity`` — habitat quality / climate analogue,
  implemented as resource regeneration rate.
- ``habitat_fragmentation`` — isolation of resource patches and loss of
  usable habitat nodes.
- ``population_mvp`` — founding population size (minimum viable
  population analogue).
- ``community_mix`` — fraction of Control agents in a three-type
  community (competitive-interaction analogue).

A hysteresis protocol degrades productivity or fragmentation, then
restores the original driver, and asks whether the population recovers.
"""

from __future__ import annotations

import copy
import gc
import json
import math
import os
import random
from collections import Counter
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

from farm.analysis.intrinsic_thresholds import (
    aggregate_family_sweep,
    early_warning_indicators,
    habitat_isolation_index,
    shannon_diversity,
    summarize_hysteresis,
)
from farm.config import SimulationConfig
from farm.core.hyperparameter_chromosome import (
    BoundaryMode,
    HyperparameterChromosome,
    MutationMode,
    compute_gene_statistics,
)
from farm.core.inheritance_telemetry import InheritanceTelemetry
from farm.core.initial_diversity import InitialDiversityConfig, SeedingMode
from farm.core.simulation import run_simulation
from farm.provenance.preregistration import record_preregistration
from farm.runners.intrinsic_evolution_experiment import IntrinsicEvolutionPolicy
from farm.runners.replication import DEFAULT_EXPERIMENT_SEEDS, check_replication
from farm.utils.logging import get_logger

logger = get_logger(__name__)

DriverFamily = Literal[
    "ecological_productivity",
    "habitat_fragmentation",
    "population_mvp",
    "community_mix",
]
ProtocolName = Literal["sweep", "hysteresis"]

DRIVER_FAMILIES: Tuple[DriverFamily, ...] = (
    "ecological_productivity",
    "habitat_fragmentation",
    "population_mvp",
    "community_mix",
)
HYSTERESIS_FAMILIES: Tuple[DriverFamily, ...] = (
    "ecological_productivity",
    "habitat_fragmentation",
)

DEFAULT_DRIVER_LEVELS: Dict[str, Tuple[float, ...]] = {
    "ecological_productivity": (0.0, 0.02, 0.04, 0.08, 0.16),
    "habitat_fragmentation": (0.0, 0.25, 0.5, 0.75, 1.0),
    "population_mvp": (3.0, 6.0, 12.0, 18.0, 30.0),
    "community_mix": (0.0, 0.25, 0.5, 0.75, 1.0),
}

DEFAULT_HEALTHY_DRIVERS: Dict[str, float] = {
    "ecological_productivity": 0.16,
    "habitat_fragmentation": 0.0,
}
DEFAULT_DEGRADED_DRIVERS: Dict[str, float] = {
    "ecological_productivity": 0.0,
    "habitat_fragmentation": 1.0,
}
# Regeneration for families that do not sweep productivity. High enough that a
# founding census above the Allee gate can persist on the scarce node layout.
# At full fragmentation, this fraction of the original resource nodes remains.
DEFAULT_MIN_HABITAT_FRACTION = 0.25
DEFAULT_HABITAT_REGEN_RATE: float = 0.16

ARTICLE_URL = "https://www.numberanalytics.com/blog/ultimate-guide-thresholds-wildlife-ecology"


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def split_population(total: int) -> Tuple[int, int, int]:
    """Split *total* agents across system / independent / control types."""
    if total < 0:
        raise ValueError("total population must be non-negative.")
    base = total // 3
    remainder = total % 3
    system = base + (1 if remainder > 0 else 0)
    independent = base + (1 if remainder > 1 else 0)
    control = base
    return system, independent, control


def apply_allee_gate(environment: Any, allee_census: int) -> None:
    """Block reproduction while the living census is below *allee_census*.

    Wildlife MVP thresholds often include an Allee effect: once a population
    is too small, it cannot replace itself. A census of 0 disables the gate.
    """
    if allee_census <= 0:
        return
    alive = list(getattr(environment, "alive_agent_objects", []) or [])
    blocked = len(alive) < int(allee_census)
    behavior = getattr(getattr(environment, "config", None), "agent_behavior", None)
    open_chance = float(
        getattr(behavior, "reproduction_chance", 0.5) if behavior is not None else 0.5
    )
    target = 0.0 if blocked else open_chance
    for agent in alive:
        config = getattr(agent, "config", None)
        reproduction = getattr(config, "reproduction", None)
        if config is None or reproduction is None:
            continue
        if float(getattr(reproduction, "reproduction_chance", open_chance)) == target:
            continue
        updated = replace(reproduction, reproduction_chance=target)
        config.reproduction = updated
        component = None
        getter = getattr(agent, "get_component", None)
        if callable(getter):
            component = getter("reproduction")
        if component is not None and getattr(component, "config", None) is not None:
            component.config = updated


def community_mix_counts(total: int, control_fraction: float) -> Tuple[int, int, int]:
    """Return type counts for a community with *control_fraction* Control agents."""
    if total < 0:
        raise ValueError("total population must be non-negative.")
    fraction = _clamp(float(control_fraction), 0.0, 1.0)
    control = int(round(fraction * total))
    remaining = total - control
    system = remaining // 2
    independent = remaining - system
    return system, independent, control


def _remember_original_habitat(environment: Any, resources: Sequence[Any]) -> None:
    if getattr(environment, "_threshold_original_resources", None) is None:
        environment._threshold_original_resources = list(resources)
        environment._threshold_original_resource_positions = [
            tuple(resource.position) for resource in resources
        ]


def _original_habitat(environment: Any, live_resources: Sequence[Any]) -> List[Any]:
    saved = getattr(environment, "_threshold_original_resources", None)
    if saved:
        return list(saved)
    return list(live_resources)


def _restore_original_resource_positions(environment: Any, resources: Sequence[Any]) -> None:
    original = getattr(environment, "_threshold_original_resource_positions", None)
    if not original or len(original) != len(resources):
        return
    for resource, position in zip(resources, original):
        resource.position = tuple(position)


def active_habitat_node_count(
    n_resources: int,
    fragmentation: float,
    *,
    min_fraction: float = DEFAULT_MIN_HABITAT_FRACTION,
) -> int:
    """Usable resource nodes left after habitat loss at this fragmentation.

    Fragmentation 0 keeps every node. Higher values remove nodes linearly
    until ``min_fraction`` of the original habitat remains.
    """
    if n_resources <= 0:
        return 0
    fragmentation = _clamp(float(fragmentation), 0.0, 1.0)
    min_fraction = _clamp(float(min_fraction), 0.0, 1.0)
    if fragmentation <= 0.0:
        return n_resources
    fraction = 1.0 - fragmentation * (1.0 - min_fraction)
    return max(1, min(n_resources, int(round(n_resources * fraction))))


def _refresh_resource_spatial_state(environment: Any, resources: Sequence[Any]) -> None:
    if hasattr(environment, "resources"):
        environment.resources = list(resources)
    resource_manager = getattr(environment, "resource_manager", None)
    if resource_manager is not None:
        resource_manager.resources = list(resources)
        if hasattr(resource_manager, "mark_positions_dirty"):
            resource_manager.mark_positions_dirty()
    spatial_index = getattr(environment, "spatial_index", None)
    if spatial_index is not None and hasattr(spatial_index, "set_references"):
        spatial_index.set_references(
            list(getattr(environment, "alive_agent_objects", []) or []),
            list(resources),
        )
        if hasattr(spatial_index, "mark_positions_dirty"):
            spatial_index.mark_positions_dirty()


def apply_habitat_fragmentation(
    environment: Any,
    fragmentation: float,
    rng: random.Random,
) -> Dict[str, float]:
    """Relocate remaining resource nodes into isolated patches and drop habitat.

    ``fragmentation=0`` restores every original node and its saved position.
    Higher values remove usable nodes and cluster the survivors, so agents
    face both less habitat and longer gaps between the remaining patches.
    Removed nodes are withheld from the live resource list until the driver
    returns to 0.
    """
    fragmentation = _clamp(float(fragmentation), 0.0, 1.0)
    live_resources = list(getattr(environment, "resources", []) or [])
    width = float(getattr(environment, "width", 0.0) or 0.0)
    height = float(getattr(environment, "height", 0.0) or 0.0)
    _remember_original_habitat(environment, live_resources)
    resources = _original_habitat(environment, live_resources)
    _restore_original_resource_positions(environment, resources)
    if fragmentation <= 0.0 or not resources or width <= 0.0 or height <= 0.0:
        _refresh_resource_spatial_state(environment, resources)
        positions = [tuple(r.position) for r in resources]
        return {
            "fragmentation": fragmentation,
            "n_patches": 1.0,
            "n_active": float(len(resources)),
            "isolation_index": habitat_isolation_index(
                positions, width=width or 1.0, height=height or 1.0
            ),
        }

    active_count = active_habitat_node_count(len(resources), fragmentation)
    active = resources[:active_count]
    n_patches = max(2, int(round(2 + fragmentation * 6)))
    margin_x = width * 0.12
    margin_y = height * 0.12
    centers: List[Tuple[float, float]] = []
    cols = int(math.ceil(math.sqrt(n_patches)))
    rows = int(math.ceil(n_patches / cols))
    for index in range(n_patches):
        col = index % cols
        row = index // cols
        cx = margin_x + (width - 2 * margin_x) * ((col + 0.5) / cols)
        cy = margin_y + (height - 2 * margin_y) * ((row + 0.5) / rows)
        centers.append((cx, cy))

    sigma = max(0.6, (1.0 - 0.85 * fragmentation) * 0.18 * min(width, height))
    for i, resource in enumerate(active):
        cx, cy = centers[i % n_patches]
        x = _clamp(rng.gauss(cx, sigma), 0.0, width)
        y = _clamp(rng.gauss(cy, sigma), 0.0, height)
        resource.position = (x, y)

    _refresh_resource_spatial_state(environment, active)

    positions = [tuple(r.position) for r in active]
    return {
        "fragmentation": fragmentation,
        "n_patches": float(n_patches),
        "n_active": float(len(active)),
        "isolation_index": habitat_isolation_index(positions, width=width, height=height),
        "cluster_sigma": float(sigma),
    }


def hysteresis_phase(step: int, num_steps: int) -> Literal["healthy", "degraded", "restored"]:
    """Return the hysteresis phase for a 0-based completed step index."""
    if num_steps < 3:
        return "healthy"
    third = num_steps / 3.0
    if step < third:
        return "healthy"
    if step < 2.0 * third:
        return "degraded"
    return "restored"


@dataclass
class IntrinsicThresholdExperimentConfig:
    """Configuration for :class:`IntrinsicThresholdExperiment`."""

    num_steps: int = 200
    seeds: Tuple[int, ...] = DEFAULT_EXPERIMENT_SEEDS
    require_min_replicates: bool = False
    output_dir: str = "experiments/intrinsic_thresholds"
    families: Tuple[str, ...] = DRIVER_FAMILIES
    protocols: Tuple[str, ...] = ("sweep", "hysteresis")
    driver_levels: Dict[str, Tuple[float, ...]] = field(
        default_factory=lambda: dict(DEFAULT_DRIVER_LEVELS)
    )
    community_total: int = 18
    early_warning_window: int = 20
    mvp_floor: int = 5
    allee_census: int = 5
    habitat_regen_rate: float = DEFAULT_HABITAT_REGEN_RATE
    mutation_rate: float = 0.15
    mutation_scale: float = 0.1
    mutation_mode: MutationMode = MutationMode.GAUSSIAN
    boundary_mode: BoundaryMode = BoundaryMode.REFLECT
    initial_agent_resource_level: float = 3.0
    initial_resource_count: int = 8
    resource_regen_amount: int = 1
    resume: bool = False
    healthy_drivers: Dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_HEALTHY_DRIVERS)
    )
    degraded_drivers: Dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_DEGRADED_DRIVERS)
    )

    def __post_init__(self) -> None:
        if self.num_steps < 1:
            raise ValueError("num_steps must be at least 1.")
        if not self.seeds:
            raise ValueError("at least one seed is required.")
        unknown_families = [f for f in self.families if f not in DRIVER_FAMILIES]
        if unknown_families:
            raise ValueError(f"unknown driver families: {unknown_families}")
        unknown_protocols = [p for p in self.protocols if p not in ("sweep", "hysteresis")]
        if unknown_protocols:
            raise ValueError(f"unknown protocols: {unknown_protocols}")
        if self.community_total < 1:
            raise ValueError("community_total must be at least 1.")
        if self.early_warning_window < 2:
            raise ValueError("early_warning_window must be at least 2.")
        if self.mvp_floor < 1:
            raise ValueError("mvp_floor must be at least 1.")
        if self.allee_census < 0:
            raise ValueError("allee_census must be non-negative.")
        if not 0.0 <= float(self.habitat_regen_rate) <= 1.0:
            raise ValueError("habitat_regen_rate must be in [0, 1].")
        if self.initial_resource_count < 0:
            raise ValueError("initial_resource_count must be non-negative.")
        if self.resource_regen_amount < 0:
            raise ValueError("resource_regen_amount must be non-negative.")
        for family, levels in self.driver_levels.items():
            if family not in DRIVER_FAMILIES:
                raise ValueError(f"unknown driver family in driver_levels: {family}")
            if not levels:
                raise ValueError(f"driver_levels[{family!r}] must be non-empty.")

    def levels_for(self, family: str) -> Tuple[float, ...]:
        if family in self.driver_levels:
            return tuple(float(v) for v in self.driver_levels[family])
        return DEFAULT_DRIVER_LEVELS[family]


@dataclass
class ThresholdRunMetrics:
    """Per-run metrics for one threshold cell."""

    family: str
    protocol: str
    driver_value: float
    seed: int
    phase: str
    final_population: int
    min_population: int
    initial_population: int
    extinct: bool
    persisted: bool
    collapsed: bool
    type_counts: Dict[str, int]
    type_diversity: float
    isolation_index: float
    total_resources: float
    early_warning: Dict[str, float]
    final_gene_statistics: Dict[str, Dict[str, float]]
    population_series: List[int]
    resource_series: List[float] = field(default_factory=list)
    output_dir: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        return payload


@dataclass
class IntrinsicThresholdExperimentResult:
    """Summary of a full threshold matrix."""

    runs: List[ThresholdRunMetrics]
    family_summaries: Dict[str, Any]
    hysteresis: Dict[str, Any]
    output_dir: Optional[str] = None
    low_replication_warning: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        payload = {
            "runs": [run.to_dict() for run in self.runs],
            "family_summaries": self.family_summaries,
            "hysteresis": self.hysteresis,
            "output_dir": self.output_dir,
        }
        if self.low_replication_warning is not None:
            payload["low_replication_warning"] = self.low_replication_warning
        return payload


class IntrinsicThresholdExperiment:
    """Sweep ecological drivers under intrinsic evolution and score thresholds."""

    def __init__(
        self,
        base_config: SimulationConfig,
        config: IntrinsicThresholdExperimentConfig,
    ) -> None:
        self.base_config = base_config
        self.config = config

    def planned_cells(self) -> List[Dict[str, Any]]:
        """Return the matrix of cells that :meth:`run` will execute."""
        cells: List[Dict[str, Any]] = []
        for family in self.config.families:
            if "sweep" in self.config.protocols:
                for driver in self.config.levels_for(family):
                    for seed in self.config.seeds:
                        cells.append(
                            {
                                "family": family,
                                "protocol": "sweep",
                                "driver_value": float(driver),
                                "seed": int(seed),
                                "phase": "constant",
                            }
                        )
            if "hysteresis" in self.config.protocols and family in HYSTERESIS_FAMILIES:
                healthy = float(self.config.healthy_drivers[family])
                degraded = float(self.config.degraded_drivers[family])
                for seed in self.config.seeds:
                    cells.append(
                        {
                            "family": family,
                            "protocol": "hysteresis",
                            "driver_value": healthy,
                            "seed": int(seed),
                            "phase": "healthy_control",
                            "schedule": "constant_healthy",
                        }
                    )
                    cells.append(
                        {
                            "family": family,
                            "protocol": "hysteresis",
                            "driver_value": degraded,
                            "seed": int(seed),
                            "phase": "degraded_control",
                            "schedule": "constant_degraded",
                        }
                    )
                    cells.append(
                        {
                            "family": family,
                            "protocol": "hysteresis",
                            "driver_value": healthy,
                            "seed": int(seed),
                            "phase": "restore",
                            "schedule": "degrade_then_restore",
                            "degraded_driver": degraded,
                        }
                    )
        return cells

    def run(
        self,
        primary_endpoint: Optional[str] = None,
        planned_analysis: Optional[str] = None,
        correction_method: Optional[str] = None,
    ) -> IntrinsicThresholdExperimentResult:
        """Execute the configured matrix and persist artifacts."""
        low_replication_warning = check_replication(
            len(self.config.seeds),
            require_min_replicates=self.config.require_min_replicates,
            unit="seeds",
        )
        if self.config.output_dir:
            os.makedirs(self.config.output_dir, exist_ok=True)

        record_preregistration(
            self.config.output_dir,
            runner="IntrinsicThresholdExperiment",
            arms=[
                {"family": family, "protocol": protocol}
                for family in self.config.families
                for protocol in self.config.protocols
            ],
            seeds=list(self.config.seeds),
            primary_endpoint=primary_endpoint or "final_population",
            planned_analysis=planned_analysis,
            correction_method=correction_method,
            parameters={
                "num_steps": self.config.num_steps,
                "families": list(self.config.families),
                "protocols": list(self.config.protocols),
                "driver_levels": {
                    family: list(levels) for family, levels in self.config.driver_levels.items()
                },
                "healthy_drivers": dict(self.config.healthy_drivers),
                "degraded_drivers": dict(self.config.degraded_drivers),
            },
        )

        runs: List[ThresholdRunMetrics] = []
        for cell in self.planned_cells():
            metrics = None
            if self.config.resume:
                metrics = self._load_completed_cell(cell)
            if metrics is None:
                metrics = self._run_cell(cell)
            runs.append(metrics)
            gc.collect()

        family_summaries: Dict[str, Any] = {}
        for family in self.config.families:
            sweep_rows = [
                run.to_dict()
                for run in runs
                if run.family == family and run.protocol == "sweep"
            ]
            family_summaries[family] = aggregate_family_sweep(family, sweep_rows).to_dict()

        hysteresis: Dict[str, Any] = {}
        for family in self.config.families:
            if family not in HYSTERESIS_FAMILIES:
                continue
            healthy = [
                run.final_population
                for run in runs
                if run.family == family and run.phase == "healthy_control"
            ]
            degraded = [
                run.final_population
                for run in runs
                if run.family == family and run.phase == "degraded_control"
            ]
            restored = [
                run.final_population
                for run in runs
                if run.family == family and run.phase == "restore"
            ]
            if healthy or degraded or restored:
                hysteresis[family] = summarize_hysteresis(degraded, restored, healthy)

        result = IntrinsicThresholdExperimentResult(
            runs=runs,
            family_summaries=family_summaries,
            hysteresis=hysteresis,
            output_dir=self.config.output_dir,
            low_replication_warning=low_replication_warning,
        )
        self._persist(result)
        logger.info(
            "intrinsic_threshold_experiment_completed",
            output_dir=self.config.output_dir,
            n_runs=len(runs),
        )
        return result

    def _cell_dir(self, cell: Mapping[str, Any]) -> Optional[str]:
        if not self.config.output_dir:
            return None
        driver_token = f"{float(cell['driver_value']):.4g}".replace(".", "p")
        return os.path.join(
            self.config.output_dir,
            str(cell["family"]),
            str(cell["protocol"]),
            str(cell["phase"]),
            f"driver_{driver_token}",
            f"seed_{int(cell['seed'])}",
        )

    def _load_completed_cell(self, cell: Mapping[str, Any]) -> Optional[ThresholdRunMetrics]:
        cell_dir = self._cell_dir(cell)
        if not cell_dir:
            return None
        metrics_path = os.path.join(cell_dir, "threshold_run_metrics.json")
        if not os.path.exists(metrics_path):
            return None
        with open(metrics_path, encoding="utf-8") as handle:
            payload = json.load(handle)
        allowed = {item.name for item in fields(ThresholdRunMetrics)}
        return ThresholdRunMetrics(**{key: payload[key] for key in allowed if key in payload})

    def _run_cell(self, cell: Mapping[str, Any]) -> ThresholdRunMetrics:
        family = str(cell["family"])
        protocol = str(cell["protocol"])
        driver_value = float(cell["driver_value"])
        seed = int(cell["seed"])
        phase = str(cell["phase"])
        schedule = str(cell.get("schedule", "constant"))
        degraded_driver = cell.get("degraded_driver")

        run_config = self.base_config.copy()
        # Development profiles cap the horizon below a dynamics run. Keep the
        # requested step count reachable instead of truncating mid-trajectory.
        if int(getattr(run_config, "max_steps", 0) or 0) < int(self.config.num_steps):
            run_config.max_steps = int(self.config.num_steps)
        self._apply_baseline_ecology(run_config)
        self._apply_driver(run_config, family, driver_value)

        cell_dir = self._cell_dir(cell)
        if cell_dir:
            os.makedirs(cell_dir, exist_ok=True)

        policy = IntrinsicEvolutionPolicy(
            enabled=True,
            mutation_rate=self.config.mutation_rate,
            mutation_scale=self.config.mutation_scale,
            mutation_mode=self.config.mutation_mode,
            boundary_mode=self.config.boundary_mode,
            seed=seed,
        )
        rng = random.Random(seed)
        fragmentation_rng = random.Random(seed + 17)

        if run_config.initial_diversity.mode is SeedingMode.NONE:
            run_config.initial_diversity = InitialDiversityConfig(
                mode=SeedingMode.INDEPENDENT_MUTATION,
                mutation_rate=1.0,
                mutation_scale=0.2,
                mutation_mode=policy.mutation_mode,
                boundary_mode=policy.boundary_mode,
                seed=seed,
            )

        population_series: List[int] = []
        resource_series: List[float] = []
        isolation_index = 0.0
        latest_gene_statistics: Dict[str, Dict[str, float]] = {}
        latest_type_counts: Dict[str, int] = {}
        latest_total_resources = 0.0
        initial_population = 0

        def _record(environment: Any) -> None:
            nonlocal latest_gene_statistics, latest_type_counts, latest_total_resources
            alive = list(environment.alive_agent_objects)
            population_series.append(len(alive))
            latest_type_counts = dict(
                Counter(str(getattr(agent, "agent_type", "unknown")) for agent in alive)
            )
            chromosomes: List[HyperparameterChromosome] = [
                agent.hyperparameter_chromosome
                for agent in alive
                if getattr(agent, "hyperparameter_chromosome", None) is not None
            ]
            latest_gene_statistics = compute_gene_statistics(
                chromosomes, evolvable_only=True
            )
            resources = list(getattr(environment, "resources", []) or [])
            latest_total_resources = float(sum(getattr(r, "amount", 0.0) for r in resources))
            resource_series.append(latest_total_resources)

        def _apply_runtime_driver(environment: Any, value: float) -> None:
            nonlocal isolation_index
            if family == "ecological_productivity":
                environment.config.resources.resource_regen_rate = float(value)
            elif family == "habitat_fragmentation":
                layout = apply_habitat_fragmentation(
                    environment, float(value), fragmentation_rng
                )
                isolation_index = float(layout["isolation_index"])

        def _on_environment_ready(environment: Any) -> None:
            nonlocal isolation_index, initial_population
            environment.intrinsic_evolution_policy = policy
            environment.intrinsic_evolution_rng = rng
            environment.inheritance_telemetry = InheritanceTelemetry()
            if family == "habitat_fragmentation":
                layout = apply_habitat_fragmentation(
                    environment, driver_value, fragmentation_rng
                )
                isolation_index = float(layout["isolation_index"])
            else:
                positions = [
                    tuple(resource.position)
                    for resource in getattr(environment, "resources", []) or []
                ]
                isolation_index = habitat_isolation_index(
                    positions,
                    width=float(environment.width),
                    height=float(environment.height),
                )
            initial_population = len(list(environment.alive_agent_objects))
            apply_allee_gate(environment, self.config.allee_census)
            _record(environment)

        def _on_step_end(environment: Any, step: int) -> None:
            apply_allee_gate(environment, self.config.allee_census)
            if schedule == "degrade_then_restore":
                current_phase = hysteresis_phase(step + 1, self.config.num_steps)
                if current_phase == "healthy":
                    target = float(self.config.healthy_drivers[family])
                elif current_phase == "degraded":
                    target = float(
                        degraded_driver
                        if degraded_driver is not None
                        else self.config.degraded_drivers[family]
                    )
                else:
                    target = float(self.config.healthy_drivers[family])
                # Re-apply fragmentation only on phase boundaries so agents
                # experience a stable patch layout within a phase.
                if family == "habitat_fragmentation":
                    prev_phase = hysteresis_phase(step, self.config.num_steps)
                    if current_phase != prev_phase or step == 0:
                        _apply_runtime_driver(environment, target)
                else:
                    _apply_runtime_driver(environment, target)
            _record(environment)

        run_simulation(
            num_steps=self.config.num_steps,
            config=run_config,
            path=cell_dir,
            save_config=bool(cell_dir),
            seed=seed,
            on_environment_ready=_on_environment_ready,
            on_step_end=_on_step_end,
        )

        if not population_series:
            population_series = [0]
        final_population = population_series[-1]
        min_population = min(population_series)
        extinct = final_population <= 0
        persisted = final_population >= self.config.mvp_floor
        collapsed = (not persisted) or (
            initial_population > 0 and final_population < 0.5 * initial_population
        )
        metrics = ThresholdRunMetrics(
            family=family,
            protocol=protocol,
            driver_value=driver_value,
            seed=seed,
            phase=phase,
            final_population=final_population,
            min_population=min_population,
            initial_population=initial_population,
            extinct=extinct,
            persisted=persisted,
            collapsed=collapsed,
            type_counts=latest_type_counts,
            type_diversity=shannon_diversity(latest_type_counts),
            isolation_index=isolation_index,
            total_resources=latest_total_resources,
            early_warning=early_warning_indicators(
                population_series, window=self.config.early_warning_window
            ),
            final_gene_statistics=latest_gene_statistics,
            population_series=population_series,
            resource_series=resource_series,
            output_dir=cell_dir,
        )
        if cell_dir:
            trajectory_path = os.path.join(cell_dir, "threshold_trajectory.jsonl")
            with open(trajectory_path, "w", encoding="utf-8") as handle:
                for index, population in enumerate(population_series):
                    resources = (
                        resource_series[index] if index < len(resource_series) else None
                    )
                    handle.write(
                        json.dumps(
                            {
                                "step": index,
                                "n_alive": population,
                                "total_resources": resources,
                            }
                        )
                        + "\n"
                    )
            metrics_path = os.path.join(cell_dir, "threshold_run_metrics.json")
            with open(metrics_path, "w", encoding="utf-8") as handle:
                json.dump(metrics.to_dict(), handle, indent=2)
        return metrics

    def _apply_baseline_ecology(self, run_config: SimulationConfig) -> None:
        run_config.agent_behavior.initial_resource_level = float(
            self.config.initial_agent_resource_level
        )
        run_config.resources.initial_resources = int(self.config.initial_resource_count)
        run_config.resources.resource_regen_amount = int(self.config.resource_regen_amount)
        run_config.resources.resource_regen_rate = float(self.config.habitat_regen_rate)

    def _apply_driver(
        self,
        run_config: SimulationConfig,
        family: str,
        driver_value: float,
    ) -> None:
        if family == "ecological_productivity":
            rate = _clamp(float(driver_value), 0.0, 1.0)
            run_config.resources.resource_regen_rate = rate
        elif family == "habitat_fragmentation":
            _clamp(float(driver_value), 0.0, 1.0)
        elif family == "population_mvp":
            total = max(0, int(round(driver_value)))
            system, independent, control = split_population(total)
            run_config.population.system_agents = system
            run_config.population.independent_agents = independent
            run_config.population.control_agents = control
        elif family == "community_mix":
            system, independent, control = community_mix_counts(
                self.config.community_total, driver_value
            )
            run_config.population.system_agents = system
            run_config.population.independent_agents = independent
            run_config.population.control_agents = control
        else:
            raise ValueError(f"unknown driver family: {family}")

    def _persist(self, result: IntrinsicThresholdExperimentResult) -> None:
        if not self.config.output_dir:
            return
        summary_path = os.path.join(
            self.config.output_dir, "intrinsic_threshold_summary.json"
        )
        payload = {
            "article": ARTICLE_URL,
            "config": {
                "num_steps": self.config.num_steps,
                "seeds": list(self.config.seeds),
                "families": list(self.config.families),
                "protocols": list(self.config.protocols),
                "driver_levels": {
                    family: list(self.config.levels_for(family))
                    for family in self.config.families
                },
                "community_total": self.config.community_total,
                "mvp_floor": self.config.mvp_floor,
                "healthy_drivers": dict(self.config.healthy_drivers),
                "degraded_drivers": dict(self.config.degraded_drivers),
            },
            "family_summaries": result.family_summaries,
            "hysteresis": result.hysteresis,
            "n_runs": len(result.runs),
            "low_replication_warning": result.low_replication_warning,
            "runs": [
                {
                    key: value
                    for key, value in run.to_dict().items()
                    if key != "population_series"
                }
                for run in result.runs
            ],
        }
        with open(summary_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

        manifest_path = os.path.join(self.config.output_dir, "run_manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "experiment": "intrinsic_thresholds",
                    "article": ARTICLE_URL,
                    "n_cells": len(self.planned_cells()),
                    "output_dir": self.config.output_dir,
                },
                handle,
                indent=2,
            )


def copy_driver_levels(
    overrides: Optional[Mapping[str, Sequence[float]]] = None,
) -> Dict[str, Tuple[float, ...]]:
    """Return default driver ladders, optionally replaced per family."""
    levels = copy.deepcopy(DEFAULT_DRIVER_LEVELS)
    if overrides:
        for family, values in overrides.items():
            levels[family] = tuple(float(v) for v in values)
    return {family: tuple(values) for family, values in levels.items()}
