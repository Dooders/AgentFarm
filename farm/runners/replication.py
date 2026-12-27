"""Shared experiment-replication defaults and low-replication checks.

The 2026-05-12 seed-sweep write-up found that single-seed effects mostly
disappear once more seeds are added. Experiment runners therefore default
to :data:`MIN_RECOMMENDED_REPLICATES` and warn (or optionally fail) when a
run is configured below that floor.
"""

from __future__ import annotations

from typing import Optional

from farm.utils.logging import get_logger

logger = get_logger(__name__)

# Keep the warning threshold and the runner/CLI defaults on the same value.
MIN_RECOMMENDED_REPLICATES: int = 5

# Default seed list for runners whose replicate count is expressed as seeds.
DEFAULT_EXPERIMENT_SEEDS: tuple[int, ...] = (42, 7, 19, 101, 137)


def low_replication_message(count: int, *, unit: str = "replicates") -> str:
    """Return the human-readable caveat for a below-minimum replicate count."""
    return (
        f"{count} {unit} is below the recommended minimum of "
        f"{MIN_RECOMMENDED_REPLICATES}. Single-seed and other low-replication "
        "runs can report effects that disappear once more seeds are added; "
        "treat the aggregate as exploratory."
    )


def check_replication(
    count: int,
    *,
    require_min_replicates: bool = False,
    unit: str = "replicates",
) -> Optional[str]:
    """Warn, or raise, when *count* is below the recommended replicate floor.

    Returns the warning string when ``count < MIN_RECOMMENDED_REPLICATES``
    and ``require_min_replicates`` is false. Returns ``None`` when the
    count meets the floor. Raises :class:`ValueError` when the floor is
    required and not met.
    """
    if count >= MIN_RECOMMENDED_REPLICATES:
        return None

    message = low_replication_message(count, unit=unit)
    if require_min_replicates:
        raise ValueError(
            f"{message} Configure at least {MIN_RECOMMENDED_REPLICATES} {unit}, "
            "or omit require_min_replicates / --require-min-replicates to warn instead."
        )

    logger.warning(
        "low_replication",
        count=count,
        unit=unit,
        min_recommended=MIN_RECOMMENDED_REPLICATES,
        message=message,
    )
    return message
