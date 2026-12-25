"""Analysis helpers for intrinsic-evolution ecological threshold experiments.

These functions operate on per-run metrics produced by
:mod:`farm.runners.intrinsic_threshold_experiment`.  They detect abrupt
persistence changes along a driving variable, score early-warning signals
from population series, and summarise hysteresis / recovery after a driver
is restored.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


# Driver families and whether *higher* driver values are more stressful.
# Productivity and founding population are stressful when they fall;
# fragmentation and an extreme community mix are stressful when they rise
# away from a balanced interior (handled separately for community_mix).
STRESS_INCREASES_WITH_DRIVER: Dict[str, bool] = {
    "ecological_productivity": False,
    "habitat_fragmentation": True,
    "population_mvp": False,
    "community_mix": True,
}


@dataclass(frozen=True)
class ThresholdEstimate:
    """Estimated threshold along one driver family."""

    family: str
    driver_at_threshold: Optional[float]
    persistence_before: Optional[float]
    persistence_after: Optional[float]
    abruptness: float
    crossing_rule: str
    n_levels: int
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FamilySweepSummary:
    """Aggregated sweep results for one driver family."""

    family: str
    levels: List[Dict[str, Any]] = field(default_factory=list)
    threshold: Optional[ThresholdEstimate] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "family": self.family,
            "levels": list(self.levels),
            "threshold": None if self.threshold is None else self.threshold.to_dict(),
        }


def _finite(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def lag1_autocorrelation(series: Sequence[float]) -> float:
    """Return lag-1 autocorrelation of *series*, or 0.0 when undefined."""
    if len(series) < 3:
        return 0.0
    mean = statistics.fmean(series)
    centered = [float(x) - mean for x in series]
    denom = sum(x * x for x in centered)
    if denom <= 0.0:
        return 0.0
    numer = sum(centered[i] * centered[i - 1] for i in range(1, len(centered)))
    return max(-1.0, min(1.0, numer / denom))


def early_warning_indicators(
    populations: Sequence[int],
    *,
    window: int = 20,
) -> Dict[str, float]:
    """Compute variance and lag-1 autocorrelation over the trailing window.

    Rising variance and lag-1 autocorrelation are classic early-warning
    signals that a population is approaching a critical transition.
    """
    if window < 2:
        raise ValueError("window must be at least 2.")
    series = [float(p) for p in populations]
    if not series:
        return {
            "window": float(window),
            "n_observed": 0.0,
            "variance": 0.0,
            "lag1_autocorrelation": 0.0,
            "mean_population": 0.0,
        }
    tail = series[-window:] if len(series) >= window else series
    variance = statistics.pvariance(tail) if len(tail) >= 2 else 0.0
    return {
        "window": float(window),
        "n_observed": float(len(tail)),
        "variance": float(variance),
        "lag1_autocorrelation": float(lag1_autocorrelation(tail)),
        "mean_population": float(statistics.fmean(tail)),
    }


def shannon_diversity(counts: Mapping[str, int]) -> float:
    """Shannon diversity of a type-count mapping (natural log)."""
    total = sum(max(0, int(v)) for v in counts.values())
    if total <= 0:
        return 0.0
    entropy = 0.0
    for raw in counts.values():
        n = max(0, int(raw))
        if n <= 0:
            continue
        p = n / total
        entropy -= p * math.log(p)
    return entropy


def mean_nearest_neighbor_distance(
    positions: Sequence[Tuple[float, float]],
) -> float:
    """Mean nearest-neighbour distance among 2-D points.

    Used as a habitat-isolation proxy: clustered / fragmented layouts have
    smaller within-patch neighbour distances but larger *inter-patch* gaps.
    Callers that need isolation should prefer :func:`habitat_isolation_index`.
    """
    if len(positions) < 2:
        return 0.0
    distances: List[float] = []
    for i, (x1, y1) in enumerate(positions):
        nearest = math.inf
        for j, (x2, y2) in enumerate(positions):
            if i == j:
                continue
            dist = math.hypot(x1 - x2, y1 - y2)
            if dist < nearest:
                nearest = dist
        if math.isfinite(nearest):
            distances.append(nearest)
    if not distances:
        return 0.0
    return float(statistics.fmean(distances))


def habitat_isolation_index(
    positions: Sequence[Tuple[float, float]],
    *,
    width: float,
    height: float,
) -> float:
    """Isolation score in ``[0, 1]`` from resource layout.

    Combines nearest-neighbour clustering with empty-space: a fully
    fragmented map has tight local clusters separated by unused habitat.
    The score is the product of (1) how clustered local neighbours are
    relative to a uniform spacing baseline and (2) the coefficient of
    variation of nearest-neighbour distances, which rises when some nodes
    sit in tight patches while others face large gaps.
    """
    if len(positions) < 2 or width <= 0.0 or height <= 0.0:
        return 0.0
    nn: List[float] = []
    for i, (x1, y1) in enumerate(positions):
        nearest = math.inf
        for j, (x2, y2) in enumerate(positions):
            if i == j:
                continue
            dist = math.hypot(x1 - x2, y1 - y2)
            if dist < nearest:
                nearest = dist
        if math.isfinite(nearest):
            nn.append(nearest)
    if len(nn) < 2:
        return 0.0
    area = float(width) * float(height)
    uniform_spacing = math.sqrt(area / len(positions))
    mean_nn = statistics.fmean(nn)
    clustering = 0.0
    if uniform_spacing > 0.0:
        clustering = max(0.0, min(1.0, 1.0 - (mean_nn / (uniform_spacing * 1.5))))
    mean = mean_nn
    if mean <= 0.0:
        cv = 0.0
    else:
        cv = statistics.pstdev(nn) / mean
    gap = max(0.0, min(1.0, cv))
    return max(0.0, min(1.0, 0.5 * clustering + 0.5 * gap))


def detect_threshold(
    family: str,
    driver_values: Sequence[float],
    persistence: Sequence[float],
    *,
    crossing_probability: float = 0.5,
) -> ThresholdEstimate:
    """Estimate a threshold from persistence probabilities along a driver.

    The estimate uses two complementary rules:

    1. **Largest adjacent drop** in persistence after ordering levels from
       least to most stressful.
    2. **First crossing** of *crossing_probability* along that same order.

    The reported driver is the more-stressful endpoint of the largest drop
    when that drop is at least 0.2; otherwise the first crossing is used.
    """
    if len(driver_values) != len(persistence):
        raise ValueError("driver_values and persistence must have the same length.")
    if not driver_values:
        return ThresholdEstimate(
            family=family,
            driver_at_threshold=None,
            persistence_before=None,
            persistence_after=None,
            abruptness=0.0,
            crossing_rule="empty",
            n_levels=0,
            notes="no sweep levels",
        )

    paired = [
        (float(driver), float(persist))
        for driver, persist in zip(driver_values, persistence)
    ]
    stress_increases = STRESS_INCREASES_WITH_DRIVER.get(family, True)
    if family == "community_mix":
        # Distance from an even three-type mix (control fraction 1/3) is the
        # stress axis: extremes of competitive or cooperative monoculture.
        paired.sort(key=lambda item: abs(item[0] - (1.0 / 3.0)))
    elif stress_increases:
        paired.sort(key=lambda item: item[0])
    else:
        paired.sort(key=lambda item: item[0], reverse=True)

    largest_drop = 0.0
    drop_index = 0
    for i in range(1, len(paired)):
        drop = paired[i - 1][1] - paired[i][1]
        if drop > largest_drop:
            largest_drop = drop
            drop_index = i

    crossing_driver: Optional[float] = None
    crossing_before: Optional[float] = None
    crossing_after: Optional[float] = None
    for i, (driver, persist) in enumerate(paired):
        if persist < crossing_probability:
            crossing_driver = driver
            crossing_after = persist
            if i > 0:
                crossing_before = paired[i - 1][1]
            break

    if largest_drop >= 0.2 and len(paired) >= 2:
        before_driver, before_p = paired[drop_index - 1]
        after_driver, after_p = paired[drop_index]
        span = abs(after_driver - before_driver)
        abruptness = largest_drop / span if span > 0.0 else largest_drop
        return ThresholdEstimate(
            family=family,
            driver_at_threshold=after_driver,
            persistence_before=before_p,
            persistence_after=after_p,
            abruptness=float(abruptness),
            crossing_rule="largest_adjacent_drop",
            n_levels=len(paired),
            notes=(
                f"persistence fell by {largest_drop:.3f} between "
                f"{before_driver:g} and {after_driver:g}"
            ),
        )

    if crossing_driver is not None:
        return ThresholdEstimate(
            family=family,
            driver_at_threshold=crossing_driver,
            persistence_before=crossing_before,
            persistence_after=crossing_after,
            abruptness=float(largest_drop),
            crossing_rule="persistence_below_half",
            n_levels=len(paired),
            notes=f"first level with persistence < {crossing_probability:g}",
        )

    return ThresholdEstimate(
        family=family,
        driver_at_threshold=None,
        persistence_before=paired[0][1],
        persistence_after=paired[-1][1],
        abruptness=float(largest_drop),
        crossing_rule="no_crossing",
        n_levels=len(paired),
        notes="persistence stayed at or above the crossing probability",
    )


def aggregate_family_sweep(
    family: str,
    run_metrics: Sequence[Mapping[str, Any]],
) -> FamilySweepSummary:
    """Aggregate per-run metrics into per-level persistence and a threshold."""
    by_level: Dict[float, List[Mapping[str, Any]]] = {}
    for row in run_metrics:
        driver = _finite(row.get("driver_value"))
        if driver is None:
            continue
        by_level.setdefault(driver, []).append(row)

    levels: List[Dict[str, Any]] = []
    driver_values: List[float] = []
    persistence_values: List[float] = []
    for driver in sorted(by_level):
        rows = by_level[driver]
        persisted = [1.0 if bool(r.get("persisted")) else 0.0 for r in rows]
        finals = [_finite(r.get("final_population")) or 0.0 for r in rows]
        extinctions = [1.0 if bool(r.get("extinct")) else 0.0 for r in rows]
        collapses = [1.0 if bool(r.get("collapsed")) else 0.0 for r in rows]
        diversities = [_finite(r.get("type_diversity")) or 0.0 for r in rows]
        isolations = [_finite(r.get("isolation_index")) or 0.0 for r in rows]
        gene_lr = []
        for row in rows:
            stats = row.get("final_gene_statistics") or {}
            lr = stats.get("learning_rate") if isinstance(stats, Mapping) else None
            if isinstance(lr, Mapping):
                value = _finite(lr.get("mean"))
                if value is not None:
                    gene_lr.append(value)
        warnings = [
            _finite((r.get("early_warning") or {}).get("variance")) or 0.0
            for r in rows
        ]
        level = {
            "driver_value": driver,
            "n_runs": len(rows),
            "persistence_probability": statistics.fmean(persisted) if persisted else 0.0,
            "extinction_probability": statistics.fmean(extinctions) if extinctions else 0.0,
            "collapse_probability": statistics.fmean(collapses) if collapses else 0.0,
            "mean_final_population": statistics.fmean(finals) if finals else 0.0,
            "mean_type_diversity": statistics.fmean(diversities) if diversities else 0.0,
            "mean_isolation_index": statistics.fmean(isolations) if isolations else 0.0,
            "mean_learning_rate": statistics.fmean(gene_lr) if gene_lr else None,
            "mean_early_warning_variance": statistics.fmean(warnings) if warnings else 0.0,
        }
        levels.append(level)
        driver_values.append(driver)
        persistence_values.append(float(level["persistence_probability"]))

    threshold = detect_threshold(family, driver_values, persistence_values)
    return FamilySweepSummary(family=family, levels=levels, threshold=threshold)


def summarize_hysteresis(
    degraded_final: Sequence[int],
    restored_final: Sequence[int],
    healthy_final: Sequence[int],
) -> Dict[str, Any]:
    """Compare restored populations against healthy and degraded controls.

    A hysteresis gap is present when restoring the driver leaves the
    population closer to the degraded regime than to the healthy control.
    """
    def _mean(values: Sequence[int]) -> float:
        return float(statistics.fmean(values)) if values else 0.0

    healthy = _mean(healthy_final)
    degraded = _mean(degraded_final)
    restored = _mean(restored_final)
    denom = healthy - degraded
    if abs(denom) > 1e-9:
        recovery_fraction = (restored - degraded) / denom
    else:
        # Controls did not separate, so recovery is how closely the restored
        # arm matches that shared regime rather than an exact-equality test.
        scale = max(abs(healthy), 1.0)
        recovery_fraction = max(0.0, min(1.0, 1.0 - abs(restored - healthy) / scale))
    irreversible = restored < (0.5 * healthy) and healthy > 0.0
    return {
        "mean_healthy_final_population": healthy,
        "mean_degraded_final_population": degraded,
        "mean_restored_final_population": restored,
        "recovery_fraction": float(recovery_fraction),
        "hysteresis_gap": float(healthy - restored),
        "irreversible": bool(irreversible),
        "n_healthy": len(healthy_final),
        "n_degraded": len(degraded_final),
        "n_restored": len(restored_final),
    }


def collect_run_metrics(rows: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Return a list of plain dicts from run-metric mappings."""
    return [dict(row) for row in rows]


def pad_series(series: Sequence[float], length: int) -> List[float]:
    """Extend *series* to *length* by repeating its last value.

    Extinct runs stop early. Holding the terminal census keeps later means
    from dropping those runs out of the average.
    """
    values = [float(v) for v in series]
    if length <= 0:
        return []
    if not values:
        return [0.0] * length
    if len(values) >= length:
        return values[:length]
    return values + [values[-1]] * (length - len(values))


def mean_trajectory(series_list: Sequence[Sequence[float]]) -> List[float]:
    """Return the step-wise mean of population or resource trajectories."""
    usable = [list(series) for series in series_list if series]
    if not usable:
        return []
    length = max(len(series) for series in usable)
    padded = [pad_series(series, length) for series in usable]
    return [
        float(statistics.fmean(step_values))
        for step_values in zip(*padded)
    ]


def rolling_early_warning(
    populations: Sequence[int],
    *,
    window: int = 20,
) -> Dict[str, List[float]]:
    """Return trailing-window variance and lag-1 autocorrelation at each step."""
    if window < 2:
        raise ValueError("window must be at least 2.")
    variance: List[float] = []
    lag1: List[float] = []
    for end in range(1, len(populations) + 1):
        start = max(0, end - window)
        indicators = early_warning_indicators(populations[start:end], window=window)
        variance.append(float(indicators["variance"]))
        lag1.append(float(indicators["lag1_autocorrelation"]))
    return {"variance": variance, "lag1_autocorrelation": lag1}
