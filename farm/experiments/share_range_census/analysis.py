"""Primary analysis for the share-range census study."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from farm.experiments.share_range_census.constants import SMALLEST_EFFECT
from farm.stats import cohens_dz, paired_ttest


def verdict_from_interval(
    *,
    manipulation_ok: bool,
    ci_low: float,
    ci_high: float,
    smallest_effect: float = SMALLEST_EFFECT,
) -> str:
    """Return the first matching verdict from the frozen table.

    The primary contrast is local minus wide. The predicted direction is negative.
    """
    if not manipulation_ok:
        return "No verdict: the test did not happen"
    if abs(ci_low) < smallest_effect and abs(ci_high) < smallest_effect:
        return "No effect that matters"
    if ci_high < 0:
        return "Supported"
    if ci_low > 0:
        return "Contradicted"
    return "Unclear"


def analyze_paired_census(
    local: Sequence[float],
    wide: Sequence[float],
    *,
    manipulation_ok: bool,
    smallest_effect: float = SMALLEST_EFFECT,
) -> dict[str, Any]:
    if len(local) != len(wide):
        raise ValueError("paired arms must have the same length")
    test = paired_ttest(list(local), list(wide))
    verdict = verdict_from_interval(
        manipulation_ok=manipulation_ok,
        ci_low=float(test.ci_low),
        ci_high=float(test.ci_high),
        smallest_effect=smallest_effect,
    )
    return {
        "n": int(test.n_a),
        "mean_local": float(test.mean_a),
        "mean_wide": float(test.mean_b),
        "local_minus_wide": float(test.mean_diff),
        "ci_low": float(test.ci_low),
        "ci_high": float(test.ci_high),
        "p_value": float(test.pvalue),
        "statistic": float(test.statistic),
        "cohens_dz": float(cohens_dz(list(local), list(wide))),
        "smallest_effect": smallest_effect,
        "manipulation_ok": manipulation_ok,
        "verdict": verdict,
        "correction_method": "none; one primary comparison",
    }
