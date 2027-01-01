#!/usr/bin/env python3
"""Rival checks named in the frozen design. Not a change to the primary test."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from farm.stats import paired_ttest

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def main() -> None:
    records = json.loads((RESULTS / "main_records.json").read_text(encoding="utf-8"))
    seeds = [int(s) for s in json.loads((ROOT / "main_seeds.json").read_text(encoding="utf-8"))]
    by_key = {(r["arm"], int(r["seed"])): r for r in records}
    assort_diff = []
    census_diff = []
    death_diff = []
    per_seed = []
    for seed in seeds:
        slow = by_key[("slow", seed)]
        fast = by_key[("fast", seed)]
        ad = float(slow["assortment_late"]) - float(fast["assortment_late"])
        cd = float(slow["census_window_mean"]) - float(fast["census_window_mean"])
        dd = float(slow["deaths_window"]) - float(fast["deaths_window"])
        assort_diff.append(ad)
        census_diff.append(cd)
        death_diff.append(dd)
        per_seed.append(
            {
                "seed": seed,
                "assortment_slow": slow["assortment_late"],
                "assortment_fast": fast["assortment_late"],
                "assortment_diff": ad,
                "census_diff": cd,
                "deaths_diff": dd,
            }
        )
    assort = np.asarray(assort_diff, dtype=float)
    census = np.asarray(census_diff, dtype=float)
    # Residualize paired assortment differences on paired census differences.
    if float(np.std(census, ddof=1)) == 0.0:
        resid = assort
        slope = 0.0
    else:
        slope = float(np.cov(assort, census, ddof=1)[0, 1] / np.var(census, ddof=1))
        resid = assort - slope * census
    resid_test = paired_ttest(resid.tolist(), [0.0] * len(resid))
    out = {
        "n_seeds_slow_higher": int(sum(1 for d in assort_diff if d > 0)),
        "n_seeds_fast_higher": int(sum(1 for d in assort_diff if d < 0)),
        "census_slope": slope,
        "residual_mean_after_census": float(resid_test.mean_a),
        "residual_ci_low": float(resid_test.ci_low),
        "residual_ci_high": float(resid_test.ci_high),
        "per_seed": per_seed,
    }
    (RESULTS / "rival_checks.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in out if k != "per_seed"}, indent=2))


if __name__ == "__main__":
    main()
