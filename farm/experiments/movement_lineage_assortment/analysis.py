"""Primary analysis for the movement-lineage assortment study."""

from __future__ import annotations

from typing import Any

from farm.experiments.movement_lineage_assortment.constants import SMALLEST_EFFECT
from farm.stats import cohens_dz, paired_ttest


def verdict_from_interval(
    *,
    manipulation_ok: bool,
    ci_low: float,
    ci_high: float,
    smallest_effect: float = SMALLEST_EFFECT,
) -> str:
    if not manipulation_ok:
        return "No verdict: the test did not happen"
    if abs(ci_low) < smallest_effect and abs(ci_high) < smallest_effect:
        return "No effect that matters"
    if ci_low > 0:
        return "Supported"
    if ci_high < 0:
        return "Contradicted"
    return "Unclear"


def analyze_pairs(slow: list[float], fast: list[float], *, manipulation_ok: bool) -> dict[str, Any]:
    test = paired_ttest(slow, fast)
    dz = cohens_dz(slow, fast)
    verdict = verdict_from_interval(
        manipulation_ok=manipulation_ok,
        ci_low=float(test.ci_low),
        ci_high=float(test.ci_high),
    )
    return {
        "n": int(test.n_a),
        "mean_slow": float(test.mean_a),
        "mean_fast": float(test.mean_b),
        "mean_diff_slow_minus_fast": float(test.mean_diff),
        "ci_low": float(test.ci_low),
        "ci_high": float(test.ci_high),
        "p_value": float(test.pvalue),
        "statistic": float(test.statistic),
        "cohens_dz": float(dz),
        "smallest_effect": SMALLEST_EFFECT,
        "manipulation_ok": manipulation_ok,
        "verdict": verdict,
    }
