#!/usr/bin/env python3
"""Summarize the pilot. These numbers are for design only, not evidence."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent
RECORDS = ROOT / "raw" / "pilot" / "records.json"
OUT = ROOT / "pilot_summary.json"
SESOI = 3.0


def main() -> None:
    records = json.loads(RECORDS.read_text(encoding="utf-8"))
    by_seed: dict[int, dict[str, dict]] = {}
    for row in records:
        by_seed.setdefault(int(row["seed"]), {})[row["arm"]] = row
    diffs = []
    health = []
    for seed, arms in sorted(by_seed.items()):
        learning = arms["learning"]
        no_learning = arms["no_learning"]
        diffs.append(learning["late_census"] - no_learning["late_census"])
        for arm, row in arms.items():
            last = row["training_last"]
            if arm == "learning":
                manip = last["training_enabled"] == last["alive"] and last["alive"] > 0
            else:
                manip = last["training_disabled"] == last["alive"] and last["training_enabled"] == 0
            health.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "late_census": row["late_census"],
                    "deaths": row["deaths"],
                    "max_census": row["max_census"],
                    "moved": row["agents_that_moved"],
                    "ate": row["resource_gain_events"],
                    "manipulation_ok": manip,
                    "wall_seconds": row["wall_seconds"],
                    "saved_gathering_range": row["saved_gathering_range"],
                    "saved_use_in_memory_db": row["saved_use_in_memory_db"],
                }
            )
    diffs_arr = np.asarray(diffs, dtype=float)
    sd = float(np.std(diffs_arr, ddof=1))
    # Two-sided 5% test, 80% power, normal approximation, then round up.
    z = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)
    n_raw = (z * sd / SESOI) ** 2 if sd > 0 else 2.0
    n_needed = int(math.ceil(n_raw))
    # Five-seed SD is noisy; inflate by 50% and keep a floor of 12.
    n_planned = max(12, int(math.ceil(n_needed * 1.5)))
    summary = {
        "n_pilot_seeds": len(diffs),
        "paired_diffs": diffs,
        "paired_sd": sd,
        "n_raw_80pct": n_raw,
        "n_needed_rounded": n_needed,
        "n_planned": n_planned,
        "all_manipulation_ok": all(item["manipulation_ok"] for item in health),
        "any_extinct": any(item["late_census"] == 0 for item in health),
        "any_at_cap": any(item["late_census"] >= 50 for item in health),
        "census_min": min(item["late_census"] for item in health),
        "census_max": max(item["late_census"] for item in health),
        "pilot_wall_seconds": sum(item["wall_seconds"] for item in health),
        "health": health,
    }
    OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in summary if k != "health"}, indent=2))


if __name__ == "__main__":
    main()
