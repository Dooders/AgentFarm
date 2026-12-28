"""Typed chromosome model for evolvable agent hyperparameters.

This module complements :mod:`farm.core.genome`:
- ``Genome`` captures action weights and module state dicts.
- ``HyperparameterChromosome`` captures bounded, typed learning hyperparameters.

The schema is intentionally small and explicit so additional loci can be added
without changing the existing genome serialization abstraction.
"""

from __future__ import annotations

import copy
import math
import random
import statistics
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from farm.core.channels import DEFAULT_NUM_OBSERVATION_CHANNELS, resolve_observation_channels


def validate_non_negative_mapping(label: str, mapping: Mapping[str, float]) -> None:
    """Raise ``ValueError`` if any value in ``mapping`` is negative, NaN, or infinite.

    Shared between ``mutate_chromosome``'s per-gene multiplier kwargs and
    :class:`farm.runners.adaptive_mutation.AdaptiveMutationConfig` so both
    code paths reject the same set of inputs with the same message format.
    """
    for name, value in mapping.items():
        if value < 0.0 or math.isnan(value) or math.isinf(value):
            raise ValueError(f"{label}['{name}'] must be a non-negative finite number.")


class GeneValueType(Enum):
    """Supported gene value kinds.

    Notes:
        Discrete and binary types are intentionally not implemented yet to keep
        the initial schema narrow and well-validated for real-valued parameters.
    """

    REAL = "real"


class GeneEncodingScale(str, Enum):
    """Supported scale transforms for real-valued genes."""

    LINEAR = "linear"
    LOG = "log"


class CrossoverMode(str, Enum):
    """Supported crossover operators for chromosome vectors.

    - ``SINGLE_POINT``: one random pivot splits the gene vector between parents.
    - ``UNIFORM``: each gene is independently drawn from either parent.
    - ``BLEND``: each evolvable gene is interpolated between parent values using a
      random blend factor drawn from ``[−blend_alpha, 1 + blend_alpha]`` (BLX-α).
      Values are clamped to gene bounds after blending.
    - ``MULTI_POINT``: ``num_crossover_points`` random pivots divide the gene vector
      into alternating segments inherited from each parent.
    """

    SINGLE_POINT = "single_point"
    UNIFORM = "uniform"
    BLEND = "blend"
    MULTI_POINT = "multi_point"


class MutationMode(str, Enum):
    """Supported mutation operators for real-valued genes."""

    GAUSSIAN = "gaussian"
    MULTIPLICATIVE = "multiplicative"


class BoundaryMode(str, Enum):
    """Strategies for handling out-of-bound values after mutation.

    - ``CLAMP`` (default): hard-clamp the mutated value to ``[min_value, max_value]``.
      Simple and safe, but can cause boundary collapse when many mutations push
      genes against a wall and they stay there.
    - ``REFLECT``: bounce the mutated value back from the boundary.  If the raw
      value overshoots by *d*, the reflected result is *d* inside the boundary.
      This preserves the bounded invariant while avoiding absorbing edge states.
    - ``INTERIOR_BIASED``: clamp first like ``CLAMP``, then nudge any value
      landing *exactly* on a boundary inward by a small random amount drawn
      uniformly from ``[0, interior_bias_fraction * span]``.  This reduces
      repeated exact-boundary hits without changing behavior for values that
      land strictly inside the range.  The ``interior_bias_fraction`` parameter
      of :func:`mutate_chromosome` controls the maximum nudge magnitude (default
      ``1e-3``).
    """

    CLAMP = "clamp"
    REFLECT = "reflect"
    INTERIOR_BIASED = "interior_biased"


@dataclass(frozen=True)
class BoundaryPenaltyConfig:
    """Configuration for soft fitness penalties applied near gene boundaries.

    When ``enabled`` is ``True``, :func:`compute_boundary_penalty` returns a
    positive float that the caller **subtracts** from the raw fitness score.
    This discourages prolonged occupation of boundary values without completely
    forbidding them.

    Attributes:
        enabled: Whether soft boundary penalties are active.  Default ``False``
            so existing code is unaffected.
        penalty_strength: Maximum penalty applied to a single gene sitting
            exactly on a boundary.  Summed over all evolvable genes.  Default
            ``0.01``.
        near_boundary_threshold: Fraction of the gene's range within which the
            penalty ramps linearly from zero (at the inner edge) to
            ``penalty_strength`` (at the boundary itself).  Must be in
            ``(0, 0.5]``.  Default ``0.05`` (5 % of range on each side).
    """

    enabled: bool = False
    penalty_strength: float = 0.01
    near_boundary_threshold: float = 0.05

    def __post_init__(self) -> None:
        if self.penalty_strength < 0.0:
            raise ValueError("penalty_strength must be non-negative.")
        if not 0.0 < self.near_boundary_threshold <= 0.5:
            raise ValueError("near_boundary_threshold must be in (0, 0.5].")


@dataclass(frozen=True)
class GeneEncodingSpec:
    """Encoding settings for converting gene values to stored representations."""

    scale: GeneEncodingScale = GeneEncodingScale.LINEAR
    bit_width: Optional[int] = None

    def __post_init__(self) -> None:
        if self.bit_width is not None and self.bit_width <= 0:
            raise ValueError("bit_width must be positive when provided.")


@dataclass(frozen=True)
class HyperparameterGene:
    """Single typed and bounded hyperparameter locus."""

    name: str
    value_type: GeneValueType
    value: float
    min_value: float
    max_value: float
    default: float
    evolvable: bool = True
    mutation_scale: float = 0.2
    mutation_probability: float = 0.1
    mutation_strategy: MutationMode = MutationMode.GAUSSIAN

    def __post_init__(self) -> None:
        self._validate_name()
        self._validate_real_bounds()
        self._validate_value(self.default, field_name="default")
        self._validate_value(self.value, field_name="value")
        self._validate_mutation_controls()

    def _validate_name(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("Gene name must be a non-empty string.")

    def _validate_real_bounds(self) -> None:
        if self.value_type is not GeneValueType.REAL:
            raise ValueError(f"Unsupported gene value type: {self.value_type}.")
        if self.min_value > self.max_value:
            raise ValueError(
                f"Gene '{self.name}' has invalid bounds: min_value > max_value."
            )

    def _validate_value(self, value: float, field_name: str) -> None:
        if not isinstance(value, (float, int)):
            raise TypeError(
                f"Gene '{self.name}' {field_name} must be numeric for real-valued genes."
            )
        numeric_value = float(value)
        if numeric_value < self.min_value or numeric_value > self.max_value:
            raise ValueError(
                f"Gene '{self.name}' {field_name}={numeric_value} outside bounds "
                f"[{self.min_value}, {self.max_value}]."
            )

    def _validate_mutation_controls(self) -> None:
        if self.mutation_scale < 0.0:
            raise ValueError("mutation_scale must be non-negative.")
        if not 0.0 <= self.mutation_probability <= 1.0:
            raise ValueError("mutation_probability must be between 0 and 1.")

    def with_value(self, value: float) -> "HyperparameterGene":
        """Return a copy of this gene with a validated replacement value."""
        return HyperparameterGene(
            name=self.name,
            value_type=self.value_type,
            value=value,
            min_value=self.min_value,
            max_value=self.max_value,
            default=self.default,
            evolvable=self.evolvable,
            mutation_scale=self.mutation_scale,
            mutation_probability=self.mutation_probability,
            mutation_strategy=self.mutation_strategy,
        )

    def normalize(
        self,
        value: Optional[float] = None,
        *,
        scale: GeneEncodingScale = GeneEncodingScale.LINEAR,
    ) -> float:
        """Normalize a real value to [0, 1] using the requested scale."""
        raw_value = self.value if value is None else float(value)
        self._validate_value(raw_value, field_name="value")
        return _normalize_real_value(raw_value, self.min_value, self.max_value, scale)

    def denormalize(
        self,
        normalized_value: float,
        *,
        scale: GeneEncodingScale = GeneEncodingScale.LINEAR,
    ) -> float:
        """Decode a normalized [0, 1] scalar into the gene's value range."""
        if not 0.0 <= normalized_value <= 1.0:
            raise ValueError("normalized_value must be within [0, 1].")
        return _denormalize_real_value(normalized_value, self.min_value, self.max_value, scale)

    def encode(
        self,
        value: Optional[float] = None,
        *,
        encoding: Optional[GeneEncodingSpec] = None,
    ) -> Union[float, int]:
        """Encode a gene value as normalized float or quantized integer."""
        resolved_encoding = encoding or default_encoding_spec_for_gene(self.name)
        normalized = self.normalize(value=value, scale=resolved_encoding.scale)
        if resolved_encoding.bit_width is None:
            return normalized

        max_bucket = _quantization_max_bucket(resolved_encoding.bit_width)
        return int(round(normalized * max_bucket))

    def decode(
        self,
        encoded_value: Union[float, int],
        *,
        encoding: Optional[GeneEncodingSpec] = None,
    ) -> float:
        """Decode a normalized float or quantized integer into real value."""
        resolved_encoding = encoding or default_encoding_spec_for_gene(self.name)
        normalized_value: float
        if resolved_encoding.bit_width is None:
            normalized_value = float(encoded_value)
        else:
            if not isinstance(encoded_value, (int, float)):
                raise TypeError("Quantized encoded value must be numeric.")
            if isinstance(encoded_value, float) and not encoded_value.is_integer():
                raise ValueError("Quantized encoded value must be an integer bucket.")
            bucket = int(encoded_value)
            max_bucket = _quantization_max_bucket(resolved_encoding.bit_width)
            if bucket < 0 or bucket > max_bucket:
                raise ValueError(
                    f"Quantized encoded value must be within [0, {max_bucket}], got {bucket}."
                )
            normalized_value = bucket / max_bucket

        return self.denormalize(normalized_value, scale=resolved_encoding.scale)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize gene data to a plain dictionary."""
        return {
            "name": self.name,
            "value_type": self.value_type.value,
            "value": self.value,
            "min_value": self.min_value,
            "max_value": self.max_value,
            "default": self.default,
            "evolvable": self.evolvable,
            "mutation_scale": self.mutation_scale,
            "mutation_probability": self.mutation_probability,
            "mutation_strategy": self.mutation_strategy.value,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HyperparameterGene":
        """Deserialize a gene from dictionary form."""
        return cls(
            name=data["name"],
            value_type=GeneValueType(data["value_type"]),
            value=float(data["value"]),
            min_value=float(data["min_value"]),
            max_value=float(data["max_value"]),
            default=float(data["default"]),
            evolvable=bool(data.get("evolvable", True)),
            mutation_scale=float(data.get("mutation_scale", 0.2)),
            mutation_probability=float(data.get("mutation_probability", 0.1)),
            mutation_strategy=MutationMode(data.get("mutation_strategy", MutationMode.GAUSSIAN.value)),
        )


@dataclass(frozen=True)
class HyperparameterChromosome:
    """Ordered set of hyperparameter loci with strong invariants."""

    genes: Tuple[HyperparameterGene, ...]

    def __post_init__(self) -> None:
        names = [gene.name for gene in self.genes]
        if len(set(names)) != len(names):
            raise ValueError("Chromosome cannot contain duplicate gene names.")

    def get_gene(self, name: str) -> Optional[HyperparameterGene]:
        """Return a gene by name when present."""
        for gene in self.genes:
            if gene.name == name:
                return gene
        return None

    def get_value(self, name: str) -> float:
        """Get the current value for a named gene."""
        gene = self.get_gene(name)
        if gene is None:
            raise KeyError(f"Unknown gene: {name}")
        return gene.value

    def evolvable_gene_names(self) -> Tuple[str, ...]:
        """Return names of loci marked as evolvable."""
        return tuple(gene.name for gene in self.genes if gene.evolvable)

    def fixed_gene_names(self) -> Tuple[str, ...]:
        """Return names of loci that remain globally fixed."""
        return tuple(gene.name for gene in self.genes if not gene.evolvable)

    def with_overrides(self, overrides: Dict[str, float]) -> "HyperparameterChromosome":
        """Return a new chromosome with validated value overrides."""
        updated_genes: List[HyperparameterGene] = []
        for gene in self.genes:
            if gene.name in overrides:
                updated_genes.append(gene.with_value(overrides[gene.name]))
            else:
                updated_genes.append(gene)

        unknown_names = set(overrides) - {gene.name for gene in self.genes}
        if unknown_names:
            unknown = ", ".join(sorted(unknown_names))
            raise KeyError(f"Unknown gene override(s): {unknown}")

        return HyperparameterChromosome(genes=tuple(updated_genes))

    def to_dict(self) -> Dict[str, Any]:
        """Serialize chromosome to dictionary form."""
        return {"genes": [gene.to_dict() for gene in self.genes]}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HyperparameterChromosome":
        """Deserialize chromosome from dictionary form."""
        genes = tuple(HyperparameterGene.from_dict(raw_gene) for raw_gene in data["genes"])
        return cls(genes=genes)


# Default encoding policy by gene name.
#
# Log-space quantization is used for genes whose useful range spans multiple
# orders of magnitude, so equal bucket changes map to multiplicative shifts in
# the underlying value (typically more meaningful than linear shifts).  Linear
# 8-bit quantization is used for bounded ratios and probabilities whose ranges
# do not span multiple decades.
DEFAULT_GENE_ENCODINGS: Dict[str, GeneEncodingSpec] = {
    # ── Chromosome A: learning / RL hyperparameters ──────────────────────────
    "learning_rate": GeneEncodingSpec(scale=GeneEncodingScale.LOG, bit_width=8),
    "epsilon_decay": GeneEncodingSpec(scale=GeneEncodingScale.LINEAR, bit_width=8),
    "gamma": GeneEncodingSpec(scale=GeneEncodingScale.LINEAR, bit_width=8),
    "epsilon_start": GeneEncodingSpec(scale=GeneEncodingScale.LINEAR, bit_width=8),
    # epsilon_min uses linear encoding (not log) so the gene can accept the
    # legal DecisionConfig boundary value of 0.0; log-scale would require a
    # strictly positive lower bound and reject configs that disable exploration.
    "epsilon_min": GeneEncodingSpec(scale=GeneEncodingScale.LINEAR, bit_width=8),
    # tau, memory_size, batch_size, target_update_freq, dqn_hidden_size, and
    # rl_train_freq all span multiple orders of magnitude where multiplicative
    # steps are more meaningful than absolute ones, so they use log-scale encoding.
    "tau": GeneEncodingSpec(scale=GeneEncodingScale.LOG, bit_width=8),
    "memory_size": GeneEncodingSpec(scale=GeneEncodingScale.LOG, bit_width=8),
    "batch_size": GeneEncodingSpec(scale=GeneEncodingScale.LOG, bit_width=8),
    "target_update_freq": GeneEncodingSpec(scale=GeneEncodingScale.LOG, bit_width=8),
    "dqn_hidden_size": GeneEncodingSpec(scale=GeneEncodingScale.LOG, bit_width=8),
    "rl_train_freq": GeneEncodingSpec(scale=GeneEncodingScale.LOG, bit_width=8),
    "per_alpha": GeneEncodingSpec(scale=GeneEncodingScale.LINEAR, bit_width=8),
    "per_beta_start": GeneEncodingSpec(scale=GeneEncodingScale.LINEAR, bit_width=8),
    "per_beta_end": GeneEncodingSpec(scale=GeneEncodingScale.LINEAR, bit_width=8),
    "ensemble_size": GeneEncodingSpec(scale=GeneEncodingScale.LINEAR, bit_width=8),
    # ── Chromosome B: action-policy priors ───────────────────────────────────
    "move_weight": GeneEncodingSpec(scale=GeneEncodingScale.LINEAR, bit_width=8),
    "gather_weight": GeneEncodingSpec(scale=GeneEncodingScale.LINEAR, bit_width=8),
    "share_weight": GeneEncodingSpec(scale=GeneEncodingScale.LINEAR, bit_width=8),
    "attack_weight": GeneEncodingSpec(scale=GeneEncodingScale.LINEAR, bit_width=8),
    "reproduce_weight": GeneEncodingSpec(scale=GeneEncodingScale.LINEAR, bit_width=8),
    "move_mult_no_resources": GeneEncodingSpec(scale=GeneEncodingScale.LINEAR, bit_width=8),
    "gather_mult_low_resources": GeneEncodingSpec(scale=GeneEncodingScale.LINEAR, bit_width=8),
    "share_mult_wealthy": GeneEncodingSpec(scale=GeneEncodingScale.LINEAR, bit_width=8),
    "share_mult_poor": GeneEncodingSpec(scale=GeneEncodingScale.LINEAR, bit_width=8),
    "attack_mult_desperate": GeneEncodingSpec(scale=GeneEncodingScale.LINEAR, bit_width=8),
    "attack_mult_stable": GeneEncodingSpec(scale=GeneEncodingScale.LINEAR, bit_width=8),
    "reproduce_mult_wealthy": GeneEncodingSpec(scale=GeneEncodingScale.LINEAR, bit_width=8),
    "reproduce_mult_poor": GeneEncodingSpec(scale=GeneEncodingScale.LINEAR, bit_width=8),
    "attack_starvation_threshold": GeneEncodingSpec(scale=GeneEncodingScale.LINEAR, bit_width=8),
    "attack_defense_threshold": GeneEncodingSpec(scale=GeneEncodingScale.LINEAR, bit_width=8),
    "reproduce_resource_threshold": GeneEncodingSpec(scale=GeneEncodingScale.LINEAR, bit_width=8),
    # ── Chromosome C: intrinsic reward / goal weights ─────────────────────────
    "reward_resource_weight": GeneEncodingSpec(scale=GeneEncodingScale.LINEAR, bit_width=8),
    "reward_health_weight": GeneEncodingSpec(scale=GeneEncodingScale.LINEAR, bit_width=8),
    "reward_survival_weight": GeneEncodingSpec(scale=GeneEncodingScale.LINEAR, bit_width=8),
    "reward_death_penalty": GeneEncodingSpec(scale=GeneEncodingScale.LINEAR, bit_width=8),
    "reward_action_bonus": GeneEncodingSpec(scale=GeneEncodingScale.LINEAR, bit_width=8),
    "reward_gather_bonus": GeneEncodingSpec(scale=GeneEncodingScale.LINEAR, bit_width=8),
    "reward_share_bonus": GeneEncodingSpec(scale=GeneEncodingScale.LINEAR, bit_width=8),
    "reward_attack_bonus": GeneEncodingSpec(scale=GeneEncodingScale.LINEAR, bit_width=8),
    "reward_reproduce_bonus": GeneEncodingSpec(scale=GeneEncodingScale.LINEAR, bit_width=8),
}

# Smallest positive IEEE-754 binary64; mirrors DecisionConfig allowing any (0, 1].
_EPSILON_DECAY_GENE_MIN = math.ldexp(1.0, -1074)

# Observation footprint used to bound the evolvable replay-buffer gene.
# Matches ObservationConfig.R default and float32 state/next_state storage.
DEFAULT_OBSERVATION_RADIUS = 6
MEMORY_SIZE_GENE_MIN = 1.0
MEMORY_SIZE_GENE_DEFAULT = 2000.0
MEMORY_SIZE_GENE_MAX_CAP = 20_000
_FLOAT32_BYTES = 4
_TRANSITION_STATE_COPIES = 2  # state + next_state


def transition_payload_bytes(
    *,
    observation_radius: int = DEFAULT_OBSERVATION_RADIUS,
    num_channels: int = DEFAULT_NUM_OBSERVATION_CHANNELS,
) -> int:
    """Return bytes stored per replay transition for ``state`` + ``next_state``.

    Each observation is ``num_channels * (2R+1)^2`` float32 values, and a
    transition keeps both the current and next observation.
    """
    if observation_radius <= 0:
        raise ValueError("observation_radius must be positive.")
    if num_channels <= 0:
        raise ValueError("num_channels must be positive.")
    window = 2 * observation_radius + 1
    return _TRANSITION_STATE_COPIES * num_channels * window * window * _FLOAT32_BYTES


def default_per_agent_memory_budget_bytes(
    *,
    num_channels: int = DEFAULT_NUM_OBSERVATION_CHANNELS,
    max_cap: int = MEMORY_SIZE_GENE_MAX_CAP,
) -> int:
    """Return the default per-agent payload budget.

    The budget is the payload of ``max_cap`` transitions at the default
    observation radius, so ``R=6`` admits the 20,000-transition cap and larger
    radii shrink the gene bound without exceeding that payload.
    """
    if max_cap < 1:
        raise ValueError("max_cap must be at least 1.")
    return int(max_cap) * transition_payload_bytes(
        observation_radius=DEFAULT_OBSERVATION_RADIUS,
        num_channels=num_channels,
    )


def compute_max_memory_size(
    observation_radius: int = DEFAULT_OBSERVATION_RADIUS,
    num_channels: int = DEFAULT_NUM_OBSERVATION_CHANNELS,
    per_agent_budget_bytes: Optional[int] = None,
    max_cap: int = MEMORY_SIZE_GENE_MAX_CAP,
) -> int:
    """Return the chromosome ``memory_size`` upper bound for an observation footprint.

    ``max_memory = min(max_cap, floor(budget / transition_payload_bytes))``,
    floored at the gene minimum of 1. Default ``R=6`` therefore caps at
    ``20_000`` transitions.
    """
    if max_cap < 1:
        raise ValueError("max_cap must be at least 1.")
    payload = transition_payload_bytes(
        observation_radius=observation_radius,
        num_channels=num_channels,
    )
    budget = (
        default_per_agent_memory_budget_bytes(num_channels=num_channels, max_cap=max_cap)
        if per_agent_budget_bytes is None
        else int(per_agent_budget_bytes)
    )
    if budget <= 0:
        raise ValueError("per_agent_budget_bytes must be positive.")
    if budget < int(MEMORY_SIZE_GENE_MIN) * payload:
        raise ValueError("per_agent_budget_bytes cannot accommodate the minimum replay capacity.")
    return min(int(max_cap), budget // payload)


def _positive_observation_radius(value: Any) -> Optional[int]:
    """Return ``value`` as a positive radius, or ``None`` when it is unusable."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    radius = int(value)
    if radius <= 0:
        return None
    return radius


def observation_radius_from_sources(
    *,
    environment: Any = None,
    config: Any = None,
) -> int:
    """Resolve ``ObservationConfig.R`` from an environment or simulation config.

    Falls back to :data:`DEFAULT_OBSERVATION_RADIUS` when neither source
    exposes a positive radius.
    """
    if environment is not None:
        observation_config = getattr(environment, "observation_config", None)
        radius = _positive_observation_radius(getattr(observation_config, "R", None))
        if radius is not None:
            return radius
    if config is not None:
        observation = getattr(config, "observation", None)
        radius = _positive_observation_radius(getattr(observation, "R", None))
        if radius is not None:
            return radius
    return DEFAULT_OBSERVATION_RADIUS


def observation_num_channels_from_sources(
    *,
    environment: Any = None,
    config: Any = None,
) -> int:
    """Resolve the observation channel count from an environment or config.

    Falls back to :data:`DEFAULT_NUM_OBSERVATION_CHANNELS` when neither source
    exposes a usable channel set.
    """
    if environment is not None:
        count = getattr(environment, "num_observation_channels", None)
        if isinstance(count, int) and not isinstance(count, bool) and count > 0:
            return count
        observation_config = getattr(environment, "observation_config", None)
        resolved = _channel_count_from_observation(observation_config)
        if resolved is not None:
            return resolved
    if config is not None:
        resolved = _channel_count_from_observation(getattr(config, "observation", None))
        if resolved is not None:
            return resolved
    return DEFAULT_NUM_OBSERVATION_CHANNELS


def _channel_count_from_observation(observation: Any) -> Optional[int]:
    """Return a usable channel count from an observation config, if present."""
    channels = getattr(observation, "channels", None)
    if channels is None:
        return DEFAULT_NUM_OBSERVATION_CHANNELS
    if isinstance(channels, (str, bytes)) or not isinstance(channels, (list, tuple)):
        return None
    try:
        return len(resolve_observation_channels(channels))
    except (TypeError, ValueError):
        return None



# Default hyperparameter loci.
#
# These cover two logical chromosomes (kept in a single tuple so the existing
# crossover/mutation pipeline operates over all of them):
#
# - **Chromosome A — learning / RL hyperparameters** (DQN/PER knobs).
# - **Chromosome B — action-policy priors** (base action weights, state-based
#   multipliers, and policy thresholds on ``DecisionConfig``).
#
# All names match attributes on :class:`farm.core.decision.config.DecisionConfig`,
# so :func:`apply_chromosome_to_learning_config` projects gene values back into
# the live config automatically.  Genes whose target attribute is an ``int``
# (``memory_size``, ``batch_size``, ``target_update_freq``, ``dqn_hidden_size``,
# ``rl_train_freq``, ``ensemble_size``) are projected via rounding with a bounds
# safety check in :func:`apply_chromosome_to_learning_config`.  ``memory_size``
# and ``batch_size`` are also mirrored onto ``rl_buffer_size`` and
# ``rl_batch_size`` so the live Tianshou replay buffer tracks the evolved genes.
DEFAULT_HYPERPARAMETER_GENES: Tuple[HyperparameterGene, ...] = (
    # ── Chromosome A: learning / RL hyperparameters ──────────────────────────
    HyperparameterGene(
        name="learning_rate",
        value_type=GeneValueType.REAL,
        value=0.001,
        min_value=1e-6,
        max_value=1.0,
        default=0.001,
        evolvable=True,
    ),
    HyperparameterGene(
        name="gamma",
        value_type=GeneValueType.REAL,
        value=0.95,
        min_value=0.0,
        max_value=1.0,
        default=0.95,
        evolvable=True,
    ),
    HyperparameterGene(
        name="epsilon_decay",
        value_type=GeneValueType.REAL,
        value=0.995,
        min_value=_EPSILON_DECAY_GENE_MIN,
        max_value=1.0,
        default=0.995,
        evolvable=True,
    ),
    HyperparameterGene(
        name="memory_size",
        value_type=GeneValueType.REAL,
        value=MEMORY_SIZE_GENE_DEFAULT,
        min_value=MEMORY_SIZE_GENE_MIN,
        max_value=float(compute_max_memory_size()),
        default=MEMORY_SIZE_GENE_DEFAULT,
        evolvable=True,
    ),
    HyperparameterGene(
        name="epsilon_start",
        value_type=GeneValueType.REAL,
        value=1.0,
        min_value=0.0,
        max_value=1.0,
        default=1.0,
        evolvable=True,
    ),
    HyperparameterGene(
        name="epsilon_min",
        value_type=GeneValueType.REAL,
        value=0.01,
        min_value=0.0,
        max_value=0.5,
        default=0.01,
        evolvable=True,
    ),
    HyperparameterGene(
        name="tau",
        value_type=GeneValueType.REAL,
        value=0.005,
        min_value=1e-4,
        max_value=0.5,
        default=0.005,
        evolvable=True,
    ),
    HyperparameterGene(
        name="batch_size",
        value_type=GeneValueType.REAL,
        value=32.0,
        min_value=8.0,
        max_value=1024.0,
        default=32.0,
        evolvable=True,
    ),
    HyperparameterGene(
        name="target_update_freq",
        value_type=GeneValueType.REAL,
        value=100.0,
        min_value=1.0,
        max_value=5000.0,
        default=100.0,
        evolvable=True,
    ),
    HyperparameterGene(
        name="dqn_hidden_size",
        value_type=GeneValueType.REAL,
        value=24.0,
        min_value=8.0,
        max_value=512.0,
        default=24.0,
        evolvable=True,
    ),
    HyperparameterGene(
        name="rl_train_freq",
        value_type=GeneValueType.REAL,
        value=4.0,
        min_value=1.0,
        max_value=64.0,
        default=4.0,
        evolvable=True,
    ),
    HyperparameterGene(
        name="per_alpha",
        value_type=GeneValueType.REAL,
        value=0.6,
        min_value=0.0,
        max_value=1.0,
        default=0.6,
        evolvable=True,
    ),
    HyperparameterGene(
        name="per_beta_start",
        value_type=GeneValueType.REAL,
        value=0.4,
        min_value=0.0,
        max_value=1.0,
        default=0.4,
        evolvable=True,
    ),
    HyperparameterGene(
        name="per_beta_end",
        value_type=GeneValueType.REAL,
        value=1.0,
        min_value=0.0,
        max_value=1.0,
        default=1.0,
        evolvable=True,
    ),
    HyperparameterGene(
        name="ensemble_size",
        value_type=GeneValueType.REAL,
        value=1.0,
        min_value=1.0,
        max_value=16.0,
        default=1.0,
        evolvable=True,
    ),
    # ── Chromosome B: action-policy priors ───────────────────────────────────
    HyperparameterGene(
        name="move_weight",
        value_type=GeneValueType.REAL,
        value=0.30,
        min_value=0.0,
        max_value=2.0,
        default=0.30,
        evolvable=True,
    ),
    HyperparameterGene(
        name="gather_weight",
        value_type=GeneValueType.REAL,
        value=0.30,
        min_value=0.0,
        max_value=2.0,
        default=0.30,
        evolvable=True,
    ),
    HyperparameterGene(
        name="share_weight",
        value_type=GeneValueType.REAL,
        value=0.15,
        min_value=0.0,
        max_value=2.0,
        default=0.15,
        evolvable=True,
    ),
    HyperparameterGene(
        name="attack_weight",
        value_type=GeneValueType.REAL,
        value=0.10,
        min_value=0.0,
        max_value=2.0,
        default=0.10,
        evolvable=True,
    ),
    HyperparameterGene(
        name="reproduce_weight",
        value_type=GeneValueType.REAL,
        value=0.15,
        min_value=0.0,
        max_value=2.0,
        default=0.15,
        evolvable=True,
    ),
    HyperparameterGene(
        name="move_mult_no_resources",
        value_type=GeneValueType.REAL,
        value=1.5,
        min_value=0.5,
        max_value=3.0,
        default=1.5,
        evolvable=True,
    ),
    HyperparameterGene(
        name="gather_mult_low_resources",
        value_type=GeneValueType.REAL,
        value=1.5,
        min_value=0.5,
        max_value=3.0,
        default=1.5,
        evolvable=True,
    ),
    HyperparameterGene(
        name="share_mult_wealthy",
        value_type=GeneValueType.REAL,
        value=1.3,
        min_value=0.5,
        max_value=3.0,
        default=1.3,
        evolvable=True,
    ),
    HyperparameterGene(
        name="share_mult_poor",
        value_type=GeneValueType.REAL,
        value=0.5,
        min_value=0.0,
        max_value=1.5,
        default=0.5,
        evolvable=True,
    ),
    HyperparameterGene(
        name="attack_mult_desperate",
        value_type=GeneValueType.REAL,
        value=1.4,
        min_value=0.5,
        max_value=3.0,
        default=1.4,
        evolvable=True,
    ),
    HyperparameterGene(
        name="attack_mult_stable",
        value_type=GeneValueType.REAL,
        value=0.6,
        min_value=0.0,
        max_value=1.5,
        default=0.6,
        evolvable=True,
    ),
    HyperparameterGene(
        name="reproduce_mult_wealthy",
        value_type=GeneValueType.REAL,
        value=1.4,
        min_value=0.5,
        max_value=3.0,
        default=1.4,
        evolvable=True,
    ),
    HyperparameterGene(
        name="reproduce_mult_poor",
        value_type=GeneValueType.REAL,
        value=0.3,
        min_value=0.0,
        max_value=1.5,
        default=0.3,
        evolvable=True,
    ),
    HyperparameterGene(
        name="attack_starvation_threshold",
        value_type=GeneValueType.REAL,
        value=0.5,
        min_value=0.0,
        max_value=1.0,
        default=0.5,
        evolvable=True,
    ),
    HyperparameterGene(
        name="attack_defense_threshold",
        value_type=GeneValueType.REAL,
        value=0.3,
        min_value=0.0,
        max_value=1.0,
        default=0.3,
        evolvable=True,
    ),
    HyperparameterGene(
        name="reproduce_resource_threshold",
        value_type=GeneValueType.REAL,
        value=0.7,
        min_value=0.0,
        max_value=1.0,
        default=0.7,
        evolvable=True,
    ),
    # ── Chromosome C: intrinsic reward / goal weights ─────────────────────────
    #
    # These genes parameterize the per-step RL reward computed in
    # :meth:`farm.core.agent.core.AgentCore._calculate_reward`.  They define the
    # agent's *intrinsic goal*: what state changes and which actions it finds
    # rewarding.  Unlike Chromosomes A and B, these gene names do **not** exist
    # on :class:`~farm.core.decision.config.DecisionConfig`, so
    # :func:`apply_chromosome_to_learning_config` leaves them untouched and the
    # reward function reads them straight off the chromosome.
    #
    # Defaults are chosen so an agent carrying the default chromosome receives
    # exactly the historical reward formula (resource_delta * 0.1 +
    # health_delta * 0.5 + survival/death + 0.05 per non-pass action); the four
    # per-action bonus genes default to 0.0 so they are inert until evolved.
    HyperparameterGene(
        name="reward_resource_weight",
        value_type=GeneValueType.REAL,
        value=0.1,
        min_value=0.0,
        max_value=2.0,
        default=0.1,
        evolvable=True,
    ),
    HyperparameterGene(
        name="reward_health_weight",
        value_type=GeneValueType.REAL,
        value=0.5,
        min_value=0.0,
        max_value=2.0,
        default=0.5,
        evolvable=True,
    ),
    HyperparameterGene(
        name="reward_survival_weight",
        value_type=GeneValueType.REAL,
        value=0.1,
        min_value=0.0,
        max_value=1.0,
        default=0.1,
        evolvable=True,
    ),
    HyperparameterGene(
        name="reward_death_penalty",
        value_type=GeneValueType.REAL,
        value=10.0,
        min_value=0.0,
        max_value=50.0,
        default=10.0,
        evolvable=True,
    ),
    HyperparameterGene(
        name="reward_action_bonus",
        value_type=GeneValueType.REAL,
        value=0.05,
        min_value=0.0,
        max_value=1.0,
        default=0.05,
        evolvable=True,
    ),
    HyperparameterGene(
        name="reward_gather_bonus",
        value_type=GeneValueType.REAL,
        value=0.0,
        min_value=0.0,
        max_value=2.0,
        default=0.0,
        evolvable=True,
    ),
    HyperparameterGene(
        name="reward_share_bonus",
        value_type=GeneValueType.REAL,
        value=0.0,
        min_value=0.0,
        max_value=2.0,
        default=0.0,
        evolvable=True,
    ),
    HyperparameterGene(
        name="reward_attack_bonus",
        value_type=GeneValueType.REAL,
        value=0.0,
        min_value=0.0,
        max_value=2.0,
        default=0.0,
        evolvable=True,
    ),
    HyperparameterGene(
        name="reward_reproduce_bonus",
        value_type=GeneValueType.REAL,
        value=0.0,
        min_value=0.0,
        max_value=2.0,
        default=0.0,
        evolvable=True,
    ),
)


# Ordered names of the Chromosome C genes that parameterize the per-agent RL
# reward / intrinsic goal.  Exposed as a module constant so the agent reward
# code, the goal-diversity experiment, and telemetry all share one source of
# truth for "which genes define an agent's goal".
INTRINSIC_REWARD_GENE_NAMES: Tuple[str, ...] = (
    "reward_resource_weight",
    "reward_health_weight",
    "reward_survival_weight",
    "reward_death_penalty",
    "reward_action_bonus",
    "reward_gather_bonus",
    "reward_share_bonus",
    "reward_attack_bonus",
    "reward_reproduce_bonus",
)

# Maps an executed action name to the per-action intrinsic-bonus gene awarded
# when that action is taken.  Used by ``AgentCore._calculate_reward``.
INTRINSIC_REWARD_ACTION_BONUS_GENES: Dict[str, str] = {
    "gather": "reward_gather_bonus",
    "share": "reward_share_bonus",
    "attack": "reward_attack_bonus",
    "reproduce": "reward_reproduce_bonus",
}

_DEFAULT_REWARD_WEIGHTS: Optional[Dict[str, float]] = None


def default_reward_weights() -> Dict[str, float]:
    """Return the default intrinsic-reward gene values keyed by gene name."""
    global _DEFAULT_REWARD_WEIGHTS
    if _DEFAULT_REWARD_WEIGHTS is None:
        chromosome = default_hyperparameter_chromosome()
        _DEFAULT_REWARD_WEIGHTS = {
            name: chromosome.get_value(name) for name in INTRINSIC_REWARD_GENE_NAMES
        }
    return dict(_DEFAULT_REWARD_WEIGHTS)


def reward_weights_from_chromosome(
    chromosome: Optional[HyperparameterChromosome],
) -> Dict[str, float]:
    """Extract the intrinsic-reward weights from a chromosome.

    Genes absent from the chromosome fall back to their default value, so
    chromosomes built before Chromosome C existed remain usable and produce the
    historical reward formula.
    """
    defaults = default_reward_weights()
    if chromosome is None:
        return defaults
    weights: Dict[str, float] = {}
    for name, default_value in defaults.items():
        gene = chromosome.get_gene(name)
        weights[name] = gene.value if gene is not None else default_value
    return weights


def default_hyperparameter_genes(
    *,
    observation_radius: Optional[int] = None,
    num_channels: Optional[int] = None,
    per_agent_budget_bytes: Optional[int] = None,
    max_cap: int = MEMORY_SIZE_GENE_MAX_CAP,
) -> Tuple[HyperparameterGene, ...]:
    """Return default loci with an R-scaled ``memory_size`` upper bound."""
    resolved_radius = (
        DEFAULT_OBSERVATION_RADIUS if observation_radius is None else int(observation_radius)
    )
    resolved_channels = DEFAULT_NUM_OBSERVATION_CHANNELS if num_channels is None else int(num_channels)
    max_memory_size = float(
        compute_max_memory_size(
            observation_radius=resolved_radius,
            num_channels=resolved_channels,
            per_agent_budget_bytes=per_agent_budget_bytes,
            max_cap=max_cap,
        )
    )
    if (
        resolved_radius == DEFAULT_OBSERVATION_RADIUS
        and resolved_channels == DEFAULT_NUM_OBSERVATION_CHANNELS
        and per_agent_budget_bytes is None
        and max_cap == MEMORY_SIZE_GENE_MAX_CAP
    ):
        return DEFAULT_HYPERPARAMETER_GENES

    genes: List[HyperparameterGene] = []
    for gene in DEFAULT_HYPERPARAMETER_GENES:
        if gene.name != "memory_size":
            genes.append(gene)
            continue
        capped_default = min(gene.default, max_memory_size)
        genes.append(
            HyperparameterGene(
                name=gene.name,
                value_type=gene.value_type,
                value=min(gene.value, max_memory_size),
                min_value=gene.min_value,
                max_value=max_memory_size,
                default=capped_default,
                evolvable=gene.evolvable,
                mutation_scale=gene.mutation_scale,
                mutation_probability=gene.mutation_probability,
                mutation_strategy=gene.mutation_strategy,
            )
        )
    return tuple(genes)


def default_hyperparameter_chromosome(
    *,
    observation_radius: Optional[int] = None,
    num_channels: Optional[int] = None,
    per_agent_budget_bytes: Optional[int] = None,
    max_cap: int = MEMORY_SIZE_GENE_MAX_CAP,
) -> HyperparameterChromosome:
    """Return default chromosome with baseline hyperparameter loci."""
    return HyperparameterChromosome(
        genes=default_hyperparameter_genes(
            observation_radius=observation_radius,
            num_channels=num_channels,
            per_agent_budget_bytes=per_agent_budget_bytes,
            max_cap=max_cap,
        )
    )


def default_encoding_spec_for_gene(gene_name: str) -> GeneEncodingSpec:
    """Return default encoding settings for a gene name."""
    return DEFAULT_GENE_ENCODINGS.get(gene_name, GeneEncodingSpec())


def _quantization_max_bucket(bit_width: int) -> int:
    return (1 << bit_width) - 1


def _normalize_real_value(
    value: float,
    min_value: float,
    max_value: float,
    scale: GeneEncodingScale,
) -> float:
    if min_value == max_value:
        return 0.0

    if scale is GeneEncodingScale.LINEAR:
        return (value - min_value) / (max_value - min_value)

    if min_value <= 0.0 or max_value <= 0.0 or value <= 0.0:
        raise ValueError("Log scale encoding requires strictly positive bounds and value.")

    min_log = math.log10(min_value)
    max_log = math.log10(max_value)
    value_log = math.log10(value)
    return (value_log - min_log) / (max_log - min_log)


def _denormalize_real_value(
    normalized_value: float,
    min_value: float,
    max_value: float,
    scale: GeneEncodingScale,
) -> float:
    if min_value == max_value:
        return min_value

    if scale is GeneEncodingScale.LINEAR:
        return min_value + normalized_value * (max_value - min_value)

    if min_value <= 0.0 or max_value <= 0.0:
        raise ValueError("Log scale decoding requires strictly positive bounds.")

    min_log = math.log10(min_value)
    max_log = math.log10(max_value)
    decoded_log = min_log + normalized_value * (max_log - min_log)
    decoded = math.pow(10.0, decoded_log)
    # log10/pow round-trips can overshoot the inclusive gene bounds by a few ULPs,
    # which would otherwise make decode reject a valid encoded maximum.
    return min(max(decoded, min_value), max_value)


def _resolve_encoding_spec(
    gene_name: str,
    encoding_specs: Optional[Mapping[str, GeneEncodingSpec]],
) -> GeneEncodingSpec:
    if encoding_specs and gene_name in encoding_specs:
        return encoding_specs[gene_name]
    return default_encoding_spec_for_gene(gene_name)


def _selected_genes(
    chromosome: HyperparameterChromosome,
    include_fixed: bool,
) -> Tuple[HyperparameterGene, ...]:
    if include_fixed:
        return chromosome.genes
    return tuple(gene for gene in chromosome.genes if gene.evolvable)


def encode_chromosome(
    chromosome: HyperparameterChromosome,
    *,
    include_fixed: bool = False,
    encoding_specs: Optional[Mapping[str, GeneEncodingSpec]] = None,
) -> Dict[str, Union[int, float]]:
    """Encode genes by name to normalized floats or quantized integers."""
    return {
        gene.name: gene.encode(encoding=_resolve_encoding_spec(gene.name, encoding_specs))
        for gene in _selected_genes(chromosome, include_fixed=include_fixed)
    }


def decode_chromosome(
    encoded_values: Mapping[str, Union[int, float]],
    *,
    template: Optional[HyperparameterChromosome] = None,
    encoding_specs: Optional[Mapping[str, GeneEncodingSpec]] = None,
) -> HyperparameterChromosome:
    """Decode named encoded values into a chromosome instance."""
    chromosome_template = template or default_hyperparameter_chromosome()
    genes_by_name = {gene.name: gene for gene in chromosome_template.genes}

    unknown_names = set(encoded_values) - set(genes_by_name)
    if unknown_names:
        unknown = ", ".join(sorted(unknown_names))
        raise KeyError(f"Unknown encoded gene value(s): {unknown}")

    overrides: Dict[str, float] = {}
    for gene_name, encoded_value in encoded_values.items():
        gene = genes_by_name[gene_name]
        overrides[gene_name] = gene.decode(
            encoded_value,
            encoding=_resolve_encoding_spec(gene_name, encoding_specs),
        )
    return chromosome_template.with_overrides(overrides)


def encode_chromosome_vector(
    chromosome: HyperparameterChromosome,
    *,
    include_fixed: bool = False,
    encoding_specs: Optional[Mapping[str, GeneEncodingSpec]] = None,
) -> Tuple[Union[int, float], ...]:
    """Encode selected genes as an ordered vector."""
    return tuple(
        gene.encode(encoding=_resolve_encoding_spec(gene.name, encoding_specs))
        for gene in _selected_genes(chromosome, include_fixed=include_fixed)
    )


def decode_chromosome_vector(
    encoded_values: Sequence[Union[int, float]],
    *,
    template: Optional[HyperparameterChromosome] = None,
    include_fixed: bool = False,
    encoding_specs: Optional[Mapping[str, GeneEncodingSpec]] = None,
) -> HyperparameterChromosome:
    """Decode an ordered vector into a chromosome using template gene order."""
    chromosome_template = template or default_hyperparameter_chromosome()
    genes = _selected_genes(chromosome_template, include_fixed=include_fixed)
    if len(encoded_values) != len(genes):
        raise ValueError(
            f"encoded_values length {len(encoded_values)} does not match expected {len(genes)}."
        )

    overrides = {
        gene.name: gene.decode(
            encoded_value,
            encoding=_resolve_encoding_spec(gene.name, encoding_specs),
        )
        for gene, encoded_value in zip(genes, encoded_values)
    }
    return chromosome_template.with_overrides(overrides)


def hyperparameter_evolution_registry() -> Dict[str, bool]:
    """Return map of hyperparameters and whether they are evolvable."""
    chromosome = default_hyperparameter_chromosome()
    return {gene.name: gene.evolvable for gene in chromosome.genes}


def default_hyperparameter_registry() -> Dict[str, bool]:
    """Alias for ``hyperparameter_evolution_registry`` with shorter name."""
    return hyperparameter_evolution_registry()


def validate_gene_names(label: str, names: Iterable[str]) -> Tuple[str, ...]:
    """Return ``names`` as a tuple, rejecting any that are not chromosome genes."""
    resolved = tuple(names)
    unknown = sorted(set(resolved) - set(default_hyperparameter_registry()))
    if unknown:
        raise ValueError(f"{label} contains unknown genes: {', '.join(unknown)}")
    return resolved


def chromosome_from_values(
    values: Optional[Dict[str, float]] = None,
    *,
    observation_radius: Optional[int] = None,
    num_channels: Optional[int] = None,
    per_agent_budget_bytes: Optional[int] = None,
    max_cap: int = MEMORY_SIZE_GENE_MAX_CAP,
) -> HyperparameterChromosome:
    """Build a chromosome from defaults with optional value overrides."""
    chromosome = default_hyperparameter_chromosome(
        observation_radius=observation_radius,
        num_channels=num_channels,
        per_agent_budget_bytes=per_agent_budget_bytes,
        max_cap=max_cap,
    )
    if not values:
        return chromosome
    return chromosome.with_overrides(values)


def clamp_memory_size_to_gene_bounds(
    memory_size: float,
    *,
    observation_radius: Optional[int] = None,
    num_channels: Optional[int] = None,
    per_agent_budget_bytes: Optional[int] = None,
    max_cap: int = MEMORY_SIZE_GENE_MAX_CAP,
) -> float:
    """Clamp a config ``memory_size`` into the R-scaled chromosome gene range."""
    gene = default_hyperparameter_chromosome(
        observation_radius=observation_radius,
        num_channels=num_channels,
        per_agent_budget_bytes=per_agent_budget_bytes,
        max_cap=max_cap,
    ).get_gene("memory_size")
    if gene is None:
        raise KeyError("Default chromosome is missing the memory_size gene.")
    return min(max(float(memory_size), gene.min_value), gene.max_value)


def chromosome_from_learning_config(
    learning_config: Any,
    *,
    observation_radius: Optional[int] = None,
    num_channels: Optional[int] = None,
    per_agent_budget_bytes: Optional[int] = None,
    max_cap: int = MEMORY_SIZE_GENE_MAX_CAP,
) -> HyperparameterChromosome:
    """Build a chromosome from any object with matching learning attributes.

    ``memory_size`` values above the R-scaled gene cap are clamped so default
    decision/learning configs can still initialize when a larger observation
    radius shrinks the bound. Explicit ``chromosome_from_values`` overrides
    remain rejected when they fall outside the gene range.
    """
    chromosome = default_hyperparameter_chromosome(
        observation_radius=observation_radius,
        num_channels=num_channels,
        per_agent_budget_bytes=per_agent_budget_bytes,
        max_cap=max_cap,
    )
    overrides: Dict[str, float] = {}
    for gene in chromosome.genes:
        if hasattr(learning_config, gene.name):
            value = getattr(learning_config, gene.name)
            # Config defaults can exceed the R-scaled gene cap even when they
            # fit max_cap. Clamp those the same way default_hyperparameter_genes
            # clamps its own default; values above max_cap still fail validation.
            if gene.name == "memory_size":
                numeric_value = float(value)
                if numeric_value <= float(max_cap):
                    numeric_value = min(numeric_value, gene.max_value)
                value = numeric_value
            overrides[gene.name] = value
    if not overrides:
        return chromosome
    return chromosome.with_overrides(overrides)


def _apply_boundary(
    raw_value: float,
    min_value: float,
    max_value: float,
    mode: BoundaryMode,
    *,
    rng: Optional[random.Random] = None,
    interior_bias_fraction: float = 1e-3,
) -> float:
    """Apply a boundary strategy to a raw (possibly out-of-range) gene value.

    Args:
        raw_value: The value produced by a mutation operator before bounding.
        min_value: Gene's lower bound (inclusive).
        max_value: Gene's upper bound (inclusive).
        mode: The :class:`BoundaryMode` strategy to apply.
        rng: Optional :class:`random.Random` instance used by
            ``INTERIOR_BIASED`` mode.  Falls back to the module-level
            ``random`` singleton when ``None``.
        interior_bias_fraction: Fraction of the gene span used as the upper
            bound of the inward nudge in ``INTERIOR_BIASED`` mode.  Must be
            non-negative.  Only used when ``mode`` is
            :attr:`BoundaryMode.INTERIOR_BIASED`.

    Returns:
        A float guaranteed to lie within ``[min_value, max_value]``.
    """
    if mode is BoundaryMode.CLAMP:
        return max(min_value, min(max_value, raw_value))

    if mode is BoundaryMode.INTERIOR_BIASED:
        clamped = max(min_value, min(max_value, raw_value))
        span = max_value - min_value
        if span == 0.0 or interior_bias_fraction <= 0.0:
            return clamped
        resolved_rng = rng or random
        nudge_max = min(interior_bias_fraction * span, span)
        if clamped == min_value:
            return min_value + resolved_rng.uniform(0.0, nudge_max)
        if clamped == max_value:
            return max_value - resolved_rng.uniform(0.0, nudge_max)
        return clamped

    # REFLECT: bounce the value back from each boundary.
    # The folded space has period = 2 * span; the first half maps straight,
    # the second half maps in reverse (the "bounce").
    span = max_value - min_value
    if span == 0.0:
        return min_value
    period = 2.0 * span
    offset = raw_value - min_value
    # Python's % operator always returns a non-negative result when the divisor
    # is positive, so no negative-remainder correction is needed.
    mod = offset % period
    if mod <= span:
        return min_value + mod
    return max_value - (mod - span)


def mutate_chromosome(
    chromosome: HyperparameterChromosome,
    *,
    mutation_rate: Optional[float] = None,
    mutation_scale: Optional[float] = None,
    mutation_mode: Optional[Union[MutationMode, str]] = None,
    boundary_mode: Union[BoundaryMode, str] = BoundaryMode.CLAMP,
    interior_bias_fraction: float = 1e-3,
    per_gene_rate_multipliers: Optional[Mapping[str, float]] = None,
    per_gene_scale_multipliers: Optional[Mapping[str, float]] = None,
    rng: Optional[random.Random] = None,
) -> HyperparameterChromosome:
    """Mutate evolvable genes using bounded real-valued perturbations.

    Args:
        chromosome: Source chromosome to mutate.
        mutation_rate: Probability of mutating each evolvable gene.  Overrides
            per-gene ``mutation_probability`` when provided.  Must be in
            ``[0, 1]``.
        mutation_scale: Perturbation scale.  Overrides per-gene
            ``mutation_scale`` when provided.  Must be non-negative.
        mutation_mode: Perturbation operator to use (``gaussian`` or
            ``multiplicative``).  Overrides per-gene ``mutation_strategy``
            when provided.
        boundary_mode: How to handle raw values that exceed gene bounds after
            mutation.  ``"clamp"`` (default) reproduces the original behavior;
            ``"reflect"`` bounces the value back off the boundary so edge states
            are not absorbing; ``"interior_biased"`` clamps first and then
            nudges values sitting exactly on a boundary inward by a small
            random amount.  See :class:`BoundaryMode`.
        interior_bias_fraction: Fraction of the gene span used as the upper
            bound of the inward nudge when ``boundary_mode`` is
            ``"interior_biased"``.  Must be non-negative.  Default ``1e-3``
            (0.1 % of gene range).  Ignored for other boundary modes.
        per_gene_rate_multipliers: Optional mapping of gene name to a
            non-negative multiplier applied to the resolved per-gene mutation
            probability.  After multiplication, the probability is clamped to
            ``[0, 1]``.  Genes absent from the mapping keep their resolved
            probability unchanged.  Supports per-gene adaptive mutation.
        per_gene_scale_multipliers: Optional mapping of gene name to a
            non-negative multiplier applied to the resolved per-gene mutation
            scale.  Genes absent from the mapping keep their resolved scale
            unchanged.  Supports per-gene adaptive mutation.
        rng: Optional :class:`random.Random` instance for deterministic tests.

    Notes:
        - ``gaussian``: additive Gaussian perturbation where sigma is
          ``mutation_scale * (max_value - min_value)``.
        - ``multiplicative``: legacy multiplicative perturbation using a
          uniform delta in ``[-mutation_scale, mutation_scale]``.
        - Boundary handling is controlled by ``boundary_mode`` (default:
          ``BoundaryMode.CLAMP``).
    """
    if mutation_rate is not None and not 0.0 <= mutation_rate <= 1.0:
        raise ValueError("mutation_rate must be between 0 and 1.")
    if mutation_scale is not None and mutation_scale < 0.0:
        raise ValueError("mutation_scale must be non-negative.")
    if not math.isfinite(interior_bias_fraction) or interior_bias_fraction < 0.0:
        raise ValueError("interior_bias_fraction must be a non-negative finite number.")
    if per_gene_rate_multipliers:
        validate_non_negative_mapping("per_gene_rate_multipliers", per_gene_rate_multipliers)
    if per_gene_scale_multipliers:
        validate_non_negative_mapping("per_gene_scale_multipliers", per_gene_scale_multipliers)
    resolved_mode_override = MutationMode(mutation_mode) if mutation_mode is not None else None
    resolved_boundary_mode = BoundaryMode(boundary_mode)
    resolved_rng = rng or random
    updated_genes: List[HyperparameterGene] = []
    for gene in chromosome.genes:
        resolved_probability = mutation_rate if mutation_rate is not None else gene.mutation_probability
        resolved_scale = mutation_scale if mutation_scale is not None else gene.mutation_scale
        resolved_mode = resolved_mode_override if resolved_mode_override is not None else gene.mutation_strategy
        if per_gene_rate_multipliers and gene.name in per_gene_rate_multipliers:
            resolved_probability = max(
                0.0,
                min(1.0, resolved_probability * per_gene_rate_multipliers[gene.name]),
            )
        if per_gene_scale_multipliers and gene.name in per_gene_scale_multipliers:
            resolved_scale = max(0.0, resolved_scale * per_gene_scale_multipliers[gene.name])
        if not gene.evolvable or resolved_rng.random() >= resolved_probability:
            updated_genes.append(gene)
            continue

        if resolved_mode is MutationMode.GAUSSIAN:
            span = gene.max_value - gene.min_value
            sigma = span * resolved_scale
            raw_value = gene.value + resolved_rng.gauss(0.0, sigma)
        else:
            delta = resolved_rng.uniform(-resolved_scale, resolved_scale)
            raw_value = gene.value * (1.0 + delta)

        bounded_value = _apply_boundary(
            raw_value,
            gene.min_value,
            gene.max_value,
            resolved_boundary_mode,
            rng=resolved_rng,
            interior_bias_fraction=interior_bias_fraction,
        )
        updated_genes.append(gene.with_value(bounded_value))

    return HyperparameterChromosome(genes=tuple(updated_genes))


def compute_boundary_penalty(
    chromosome: HyperparameterChromosome,
    config: Optional[BoundaryPenaltyConfig] = None,
) -> float:
    """Compute a soft fitness penalty for genes sitting near their bounds.

    The returned value is intended to be **subtracted** from the caller's raw
    fitness score.  A gene resting exactly on a boundary incurs the full
    ``config.penalty_strength``; a gene at the inner edge of the threshold zone
    (distance from boundary == ``near_boundary_threshold``) incurs zero penalty.
    The ramp is linear between those two points.  The total penalty is the sum
    over all evolvable genes.

    When ``config.enabled`` is ``False`` (the default), this function returns
    ``0.0`` immediately so callers can include the call unconditionally.

    Args:
        chromosome: The chromosome to evaluate.
        config: Penalty settings.  Defaults to :class:`BoundaryPenaltyConfig`
            with ``enabled=False``.

    Returns:
        Non-negative float representing the total penalty (0.0 when disabled).

    Example::

        cfg = BoundaryPenaltyConfig(enabled=True, penalty_strength=0.02)
        penalty = compute_boundary_penalty(chromosome, cfg)
        adjusted_fitness = raw_fitness - penalty
    """
    resolved_config = config if config is not None else BoundaryPenaltyConfig()
    if not resolved_config.enabled:
        return 0.0

    total_penalty = 0.0
    threshold = resolved_config.near_boundary_threshold
    strength = resolved_config.penalty_strength

    for gene in chromosome.genes:
        if not gene.evolvable:
            continue
        span = gene.max_value - gene.min_value
        if span == 0.0:
            continue
        normalized = (gene.value - gene.min_value) / span
        distance_from_boundary = min(normalized, 1.0 - normalized)
        if distance_from_boundary < threshold:
            fraction = 1.0 - distance_from_boundary / threshold
            total_penalty += strength * fraction

    return total_penalty


def crossover_chromosomes(
    parent_a: HyperparameterChromosome,
    parent_b: HyperparameterChromosome,
    *,
    mode: Union[CrossoverMode, str] = CrossoverMode.SINGLE_POINT,
    include_fixed: bool = False,
    uniform_parent_b_probability: float = 0.5,
    blend_alpha: float = 0.5,
    num_crossover_points: int = 2,
    rng: Optional[random.Random] = None,
) -> HyperparameterChromosome:
    """Create a child chromosome by crossing two parent gene vectors.

    Args:
        parent_a: First parent chromosome.
        parent_b: Second parent chromosome (must be schema-compatible with *parent_a*).
        mode: Crossover operator to apply.  One of :class:`CrossoverMode`.
        include_fixed: When ``True``, non-evolvable genes participate in crossover
            alongside evolvable ones.
        uniform_parent_b_probability: Probability of inheriting each gene from
            *parent_b* under ``UNIFORM`` mode.  Must be in ``[0, 1]``.
        blend_alpha: Extent parameter for ``BLEND`` (BLX-α) crossover.  The random
            blend factor is drawn uniformly from ``[−blend_alpha, 1 + blend_alpha]``,
            allowing offspring to explore slightly beyond the interval spanned by the
            parents.  ``0.0`` restricts the child strictly between the two parent
            values; ``0.5`` is a common heuristic.  Must be non-negative.
        num_crossover_points: Number of pivot points used by ``MULTI_POINT``
            crossover.  Must be at least 1.  Values larger than the number of
            selected genes minus 1 are clamped automatically.
        rng: Optional seeded :class:`random.Random` instance for reproducible
            results.  Falls back to the module-level ``random`` singleton when
            ``None``.

    Returns:
        A new :class:`HyperparameterChromosome` whose genes are derived from the
        selected crossover strategy.

    Notes:
        This operator intentionally lives outside ``Genome`` to keep action-set
        genome evolution separate from hyperparameter chromosome evolution.
    """
    if not 0.0 <= uniform_parent_b_probability <= 1.0:
        raise ValueError("uniform_parent_b_probability must be between 0 and 1.")

    _validate_compatible_chromosomes(parent_a, parent_b)
    resolved_mode = CrossoverMode(mode)
    if resolved_mode is CrossoverMode.BLEND and blend_alpha < 0.0:
        raise ValueError("blend_alpha must be non-negative.")
    if resolved_mode is CrossoverMode.MULTI_POINT and num_crossover_points < 1:
        raise ValueError("num_crossover_points must be at least 1.")
    resolved_rng = rng or random

    selected_indices = [
        idx
        for idx, gene in enumerate(parent_a.genes)
        if include_fixed or gene.evolvable
    ]
    if not selected_indices:
        return HyperparameterChromosome(genes=tuple(parent_a.genes))

    child_genes = list(parent_a.genes)
    if resolved_mode is CrossoverMode.SINGLE_POINT:
        if len(selected_indices) == 1:
            selected_parent = parent_b if resolved_rng.random() < 0.5 else parent_a
            child_genes[selected_indices[0]] = selected_parent.genes[selected_indices[0]]
        else:
            pivot = resolved_rng.randint(1, len(selected_indices) - 1)
            for selected_position, gene_idx in enumerate(selected_indices):
                source = parent_a if selected_position < pivot else parent_b
                child_genes[gene_idx] = source.genes[gene_idx]
    elif resolved_mode is CrossoverMode.BLEND:
        for gene_idx in selected_indices:
            gene_a = parent_a.genes[gene_idx]
            gene_b = parent_b.genes[gene_idx]
            lo = min(gene_a.value, gene_b.value)
            hi = max(gene_a.value, gene_b.value)
            span = hi - lo
            lower_bound = lo - blend_alpha * span
            upper_bound = hi + blend_alpha * span
            raw_value = resolved_rng.uniform(lower_bound, upper_bound)
            clamped = max(gene_a.min_value, min(gene_a.max_value, raw_value))
            child_genes[gene_idx] = gene_a.with_value(clamped)
    elif resolved_mode is CrossoverMode.MULTI_POINT:
        n = len(selected_indices)
        effective_points = min(num_crossover_points, n - 1) if n > 1 else 0
        if effective_points == 0:
            # Only one gene is selected; no pivot is possible, so pick randomly
            # between parents (mirroring SINGLE_POINT behaviour for n=1).
            selected_parent = parent_b if resolved_rng.random() < 0.5 else parent_a
            child_genes[selected_indices[0]] = selected_parent.genes[selected_indices[0]]
        else:
            pivot_positions = sorted(
                resolved_rng.sample(range(1, n), effective_points)
            )
            # Alternate segments: even-indexed segments from parent_a, odd from parent_b
            segment = 0
            for selected_position, gene_idx in enumerate(selected_indices):
                if segment < len(pivot_positions) and selected_position >= pivot_positions[segment]:
                    segment += 1
                source = parent_a if segment % 2 == 0 else parent_b
                child_genes[gene_idx] = source.genes[gene_idx]
    else:
        for gene_idx in selected_indices:
            if resolved_rng.random() < uniform_parent_b_probability:
                child_genes[gene_idx] = parent_b.genes[gene_idx]

    return HyperparameterChromosome(genes=tuple(child_genes))


def _validate_compatible_chromosomes(
    parent_a: HyperparameterChromosome,
    parent_b: HyperparameterChromosome,
) -> None:
    if len(parent_a.genes) != len(parent_b.genes):
        raise ValueError("Chromosomes must have the same number of genes for crossover.")

    for index, (gene_a, gene_b) in enumerate(zip(parent_a.genes, parent_b.genes)):
        if gene_a.name != gene_b.name:
            raise ValueError(
                f"Chromosome gene mismatch at index {index}: "
                f"'{gene_a.name}' != '{gene_b.name}'."
            )
        if (
            gene_a.value_type != gene_b.value_type
            or gene_a.min_value != gene_b.min_value
            or gene_a.max_value != gene_b.max_value
            or gene_a.evolvable != gene_b.evolvable
        ):
            raise ValueError(
                f"Chromosome gene '{gene_a.name}' has incompatible schema across parents."
            )


def _project_gene_onto_config_value(
    gene: HyperparameterGene,
    current_value: Any,
) -> Any:
    """Project a gene value onto a config attribute, rounding ints with a bounds check."""
    if isinstance(current_value, int) and not isinstance(current_value, bool):
        projected_value = int(round(gene.value))
        projected_float = float(projected_value)
        if projected_float < gene.min_value or projected_float > gene.max_value:
            raise ValueError(
                f"Rounded projected value for '{gene.name}' is outside bounds: "
                f"{projected_value} not in [{gene.min_value}, {gene.max_value}]."
            )
        return projected_value
    return gene.value


def _coerce_mirrored_replay_value(current_value: Any, projected_value: Any) -> Any:
    """Match the destination field's int/float kind when mirroring replay genes."""
    if isinstance(current_value, int) and not isinstance(current_value, bool):
        return int(round(float(projected_value)))
    return projected_value


def _mirror_tianshou_replay_fields(
    updates: Dict[str, Any],
    learning_config: Any,
    genes_by_name: Mapping[str, HyperparameterGene],
) -> None:
    """Copy evolved ``memory_size`` / ``batch_size`` onto Tianshou replay fields.

    ``DecisionModule`` reads ``rl_buffer_size`` and ``rl_batch_size``. YAML
    projection already maps those from the learning config; chromosome apply
    must do the same or offspring and initial-diversity agents keep the parent
    buffer sizes. ``rl_buffer_size`` is clamped to the chromosome
    ``memory_size`` gene maximum so the R-scaled cap from the gene schema
    cannot be exceeded. If the mirrored train batch would exceed the buffer,
    ``rl_batch_size`` is reduced to the buffer size so Tianshou can still
    sample a full batch once the buffer is full.
    """
    if "memory_size" in updates and hasattr(learning_config, "rl_buffer_size"):
        mirrored_buffer = _coerce_mirrored_replay_value(
            getattr(learning_config, "rl_buffer_size"),
            updates["memory_size"],
        )
        memory_gene = genes_by_name.get("memory_size")
        if memory_gene is not None and isinstance(mirrored_buffer, int):
            cap = int(round(memory_gene.max_value))
            if mirrored_buffer > cap:
                mirrored_buffer = cap
        updates["rl_buffer_size"] = mirrored_buffer

    if "batch_size" in updates and hasattr(learning_config, "rl_batch_size"):
        updates["rl_batch_size"] = _coerce_mirrored_replay_value(
            getattr(learning_config, "rl_batch_size"),
            updates["batch_size"],
        )

    if not hasattr(learning_config, "rl_buffer_size") or not hasattr(
        learning_config, "rl_batch_size"
    ):
        return
    if "rl_buffer_size" not in updates and "rl_batch_size" not in updates:
        return

    buffer_size = updates.get(
        "rl_buffer_size", getattr(learning_config, "rl_buffer_size")
    )
    batch_size = updates.get("rl_batch_size", getattr(learning_config, "rl_batch_size"))
    if (
        isinstance(buffer_size, int)
        and not isinstance(buffer_size, bool)
        and isinstance(batch_size, int)
        and not isinstance(batch_size, bool)
        and buffer_size > 0
        and batch_size > buffer_size
    ):
        updates["rl_batch_size"] = buffer_size


def apply_chromosome_to_learning_config(
    learning_config: Any,
    chromosome: HyperparameterChromosome,
) -> Any:
    """Return a copy of learning config with chromosome values applied.

    Supports Pydantic v2 models via ``model_copy(update=...)`` and falls back to
    a deep copy with attributes updated for plain objects, ensuring the original
    is never mutated regardless of config type.

    When the target exposes Tianshou replay fields, evolved ``memory_size`` and
    ``batch_size`` are also written to ``rl_buffer_size`` and ``rl_batch_size``.

    Integration note:
        ``Genome.from_agent`` captures action weights and module state only, not this
        hyperparameter chromosome. Apply chromosome values to decision config before
        constructing offspring so module initialization sees the evolved settings.
    """
    updates: Dict[str, Any] = {}
    genes_by_name = {gene.name: gene for gene in chromosome.genes}
    for gene in chromosome.genes:
        if hasattr(learning_config, gene.name):
            updates[gene.name] = _project_gene_onto_config_value(
                gene,
                getattr(learning_config, gene.name),
            )

    _mirror_tianshou_replay_fields(updates, learning_config, genes_by_name)

    model_copy = getattr(learning_config, "model_copy", None)
    if callable(model_copy):
        return learning_config.model_copy(update=updates)

    copied = copy.deepcopy(learning_config)
    for key, value in updates.items():
        setattr(copied, key, value)
    return copied


def compute_gene_statistics(
    chromosomes: Iterable[HyperparameterChromosome],
    *,
    evolvable_only: bool = True,
) -> Dict[str, Dict[str, float]]:
    """Compute per-gene aggregate statistics across a collection of chromosomes.

    For each gene name observed in the input, returns mean / median / pstdev /
    min / max plus boundary occupancy counts and a fraction of values pinned
    to either ``min_value`` or ``max_value``.  When ``evolvable_only`` is
    ``True`` (the default), non-evolvable genes are skipped.

    The output schema matches the per-generation gene statistics produced by
    :class:`farm.runners.evolution_experiment.EvolutionExperiment` so the same
    downstream tooling can consume both intra-simulation and outer-loop
    artifacts.

    Returns an empty dict when the input yields no qualifying genes.
    """
    gene_values: Dict[str, List[float]] = {}
    gene_bounds: Dict[str, Tuple[float, float]] = {}
    for chromosome in chromosomes:
        for gene in chromosome.genes:
            if evolvable_only and not gene.evolvable:
                continue
            gene_values.setdefault(gene.name, []).append(gene.value)
            if gene.name not in gene_bounds:
                gene_bounds[gene.name] = (gene.min_value, gene.max_value)

    gene_statistics: Dict[str, Dict[str, float]] = {}
    for gene_name, values in gene_values.items():
        min_bound, max_bound = gene_bounds[gene_name]
        n = len(values)
        at_min_count = sum(1 for v in values if v == min_bound)
        at_max_count = sum(1 for v in values if v == max_bound)
        gene_statistics[gene_name] = {
            "mean": statistics.mean(values),
            "median": statistics.median(values),
            "std": statistics.pstdev(values) if n > 1 else 0.0,
            "min": min(values),
            "max": max(values),
            "at_min_count": float(at_min_count),
            "at_max_count": float(at_max_count),
            "boundary_fraction": float(at_min_count + at_max_count) / n,
        }
    return gene_statistics
