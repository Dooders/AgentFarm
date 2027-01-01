#!/usr/bin/env python3
"""Leave-one-seed-out and one alternative window. Fragility checks, not a new primary."""

from __future__ import annotations

import json
from pathlib import Path

from farm.experiments.movement_lineage_assortment.analysis import analyze_pairs

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def main() -> None:
    records = json.loads((RESULTS / "main_records.json").read_text(encoding="utf-8"))
    seeds = [int(s) for s in json.loads((ROOT / "main_seeds.json").read_text(encoding="utf-8"))]
    by_key = {(r["arm"], int(r["seed"])): r for r in records}
    late_slow = [float(by_key[("slow", s)]["assortment_late"]) for s in seeds]
    late_fast = [float(by_key[("fast", s)]["assortment_late"]) for s in seeds]
    early_slow = [float(by_key[("slow", s)]["assortment_early"]) for s in seeds]
    early_fast = [float(by_key[("fast", s)]["assortment_early"]) for s in seeds]
    loo = []
    for i, seed in enumerate(seeds):
        slow = late_slow[:i] + late_slow[i + 1 :]
        fast = late_fast[:i] + late_fast[i + 1 :]
        result = analyze_pairs(slow, fast, manipulation_ok=True)
        loo.append(
            {
                "left_out_seed": seed,
                "mean_diff": result["mean_diff_slow_minus_fast"],
                "ci_low": result["ci_low"],
                "ci_high": result["ci_high"],
                "verdict": result["verdict"],
            }
        )
    out = {
        "leave_one_out": loo,
        "early_window_50_99": analyze_pairs(early_slow, early_fast, manipulation_ok=True),
    }
    (RESULTS / "robustness.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"loo_verdicts": [row["verdict"] for row in loo], "early": out["early_window_50_99"]}, indent=2))


if __name__ == "__main__":
    main()
