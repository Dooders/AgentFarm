"""Pre-registered analysis for the learning-versus-no-learning census study."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from farm.experiments.learning_vs_nolearn.constants import SESOI_AGENTS
from farm.stats import cohens_dz, paired_ttest


def verdict_from_interval(
    ci_low: float,
    ci_high: float,
    *,
    manipulation_ok: bool,
    sesoi: float = SESOI_AGENTS,
) -> str:
    """Return the first matching verdict from the frozen table."""
    if not manipulation_ok:
        return "No verdict: the test did not happen"
    if max(abs(ci_low), abs(ci_high)) < sesoi and ci_low > -sesoi and ci_high < sesoi:
        return "No effect that matters"
    if ci_low > 0:
        return "Supported"
    if ci_high < 0:
        return "Contradicted"
    return "Unclear"


def analyze_pairs(
    learning: list[float],
    no_learning: list[float],
    *,
    manipulation_ok: bool,
    sesoi: float = SESOI_AGENTS,
) -> dict[str, Any]:
    result = paired_ttest(learning, no_learning)
    effect = cohens_dz(learning, no_learning)
    verdict = verdict_from_interval(
        result.ci_low,
        result.ci_high,
        manipulation_ok=manipulation_ok,
        sesoi=sesoi,
    )
    return {
        "n": result.n_a,
        "mean_learning": result.mean_a,
        "mean_no_learning": result.mean_b,
        "mean_diff": result.mean_diff,
        "ci_low": result.ci_low,
        "ci_high": result.ci_high,
        "pvalue": result.pvalue,
        "statistic": result.statistic,
        "dof": result.dof,
        "cohens_dz": float(effect),
        "sesoi": sesoi,
        "manipulation_ok": manipulation_ok,
        "verdict": verdict,
        "seed_learning": list(learning),
        "seed_no_learning": list(no_learning),
        "seed_diff": [a - b for a, b in zip(learning, no_learning, strict=True)],
    }


def load_arm_table(path: Path) -> list[dict[str, Any]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise TypeError(f"{path} must contain a list of run records")
    return rows


def analyze_results(results_path: Path, *, manipulation_ok: bool) -> dict[str, Any]:
    rows = load_arm_table(results_path)
    by_seed: dict[int, dict[str, dict[str, Any]]] = {}
    for row in rows:
        by_seed.setdefault(int(row["seed"]), {})[str(row["arm"])] = row
    seeds = sorted(by_seed)
    learning = []
    no_learning = []
    random_arm = []
    for seed in seeds:
        arms = by_seed[seed]
        if "learning" not in arms or "no_learning" not in arms:
            raise ValueError(f"seed {seed} is missing a primary arm")
        learning.append(float(arms["learning"]["late_census"]))
        no_learning.append(float(arms["no_learning"]["late_census"]))
        if "random" in arms:
            random_arm.append(float(arms["random"]["late_census"]))
    primary = analyze_pairs(learning, no_learning, manipulation_ok=manipulation_ok)
    secondary = {}
    if random_arm and len(random_arm) == len(no_learning):
        floor = paired_ttest(no_learning, random_arm)
        secondary["no_learning_minus_random"] = {
            "mean_diff": floor.mean_diff,
            "ci_low": floor.ci_low,
            "ci_high": floor.ci_high,
            "pvalue": floor.pvalue,
        }
    deaths_l = [float(by_seed[s]["learning"]["deaths"]) for s in seeds]
    deaths_n = [float(by_seed[s]["no_learning"]["deaths"]) for s in seeds]
    death_test = paired_ttest(deaths_l, deaths_n)
    gather_l = [float(by_seed[s]["learning"]["gather_share"]) for s in seeds]
    gather_n = [float(by_seed[s]["no_learning"]["gather_share"]) for s in seeds]
    gather_test = paired_ttest(gather_l, gather_n)
    secondary["deaths_learning_minus_no_learning"] = {
        "mean_diff": death_test.mean_diff,
        "ci_low": death_test.ci_low,
        "ci_high": death_test.ci_high,
        "pvalue": death_test.pvalue,
    }
    secondary["gather_share_learning_minus_no_learning"] = {
        "mean_diff": gather_test.mean_diff,
        "ci_low": gather_test.ci_low,
        "ci_high": gather_test.ci_high,
        "pvalue": gather_test.pvalue,
    }
    return {"primary": primary, "secondary": secondary, "seeds": seeds}
