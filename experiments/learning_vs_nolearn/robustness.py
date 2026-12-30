#!/usr/bin/env python3
"""Leave-one-seed-out and one alternative census window. Reads saved records and DBs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from farm.experiments.learning_vs_nolearn.analysis import analyze_pairs
from farm.experiments.learning_vs_nolearn.measure import find_db, measure_run, resolve_run_dir
from farm.stats import paired_ttest

ROOT = Path(__file__).resolve().parent
RECORDS = ROOT / "results" / "main_records.json"
OUT = ROOT / "results" / "robustness.json"


def main() -> None:
    rows = json.loads(RECORDS.read_text(encoding="utf-8"))
    by_seed: dict[int, dict[str, dict]] = {}
    for row in rows:
        by_seed.setdefault(int(row["seed"]), {})[row["arm"]] = row
    seeds = sorted(by_seed)
    learning = [float(by_seed[s]["learning"]["late_census"]) for s in seeds]
    no_learning = [float(by_seed[s]["no_learning"]["late_census"]) for s in seeds]
    loso = []
    for i, seed in enumerate(seeds):
        left_l = learning[:i] + learning[i + 1 :]
        left_n = no_learning[:i] + no_learning[i + 1 :]
        result = analyze_pairs(left_l, left_n, manipulation_ok=True)
        loso.append(
            {
                "left_out": seed,
                "mean_diff": result["mean_diff"],
                "ci_low": result["ci_low"],
                "ci_high": result["ci_high"],
                "verdict": result["verdict"],
            }
        )
    # Alternative window: census at step 300, recomputed from the raw DBs.
    alt_l = []
    alt_n = []
    for seed in seeds:
        for arm, bucket in (("learning", alt_l), ("no_learning", alt_n)):
            run_dir = resolve_run_dir(
                by_seed[seed][arm]["output_path"],
                arm=arm,
                seed=seed,
                raw_main=ROOT / "raw" / "main",
            )
            db = find_db(run_dir)
            bucket.append(float(measure_run(db, 300)["late_census"]))
    alt = paired_ttest(alt_l, alt_n)
    payload = {
        "leave_one_seed_out": loso,
        "loso_all_supported": all(item["verdict"] == "Supported" for item in loso),
        "loso_min_mean_diff": min(item["mean_diff"] for item in loso),
        "loso_max_mean_diff": max(item["mean_diff"] for item in loso),
        "census_step_300": {
            "mean_learning": float(np.mean(alt_l)),
            "mean_no_learning": float(np.mean(alt_n)),
            "mean_diff": alt.mean_diff,
            "ci_low": alt.ci_low,
            "ci_high": alt.ci_high,
            "pvalue": alt.pvalue,
        },
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in payload if k != "leave_one_seed_out"}, indent=2))


if __name__ == "__main__":
    main()
