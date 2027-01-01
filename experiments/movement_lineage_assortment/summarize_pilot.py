#!/usr/bin/env python3
"""Summarize pilot health and paired assortment variance. Not evidence."""

from __future__ import annotations

import json
import math
from pathlib import Path

from farm.experiments.movement_lineage_assortment.constants import ARMS, PILOT_SEEDS, SMALLEST_EFFECT

ROOT = Path(__file__).resolve().parent


def main() -> None:
    records = json.loads((ROOT / "pilot_records.json").read_text(encoding="utf-8"))
    by_key = {(r["arm"], int(r["seed"])): r for r in records}
    diffs = []
    health = []
    for seed in PILOT_SEEDS:
        slow = by_key[("slow", seed)]
        fast = by_key[("fast", seed)]
        diffs.append(float(slow["assortment_late"]) - float(fast["assortment_late"]))
        for rec in (slow, fast):
            health.append(
                {
                    "arm": rec["arm"],
                    "seed": rec["seed"],
                    "assortment_late": rec["assortment_late"],
                    "window_steps_used": rec["window_steps_used"],
                    "census_window_mean": rec["census_window_mean"],
                    "saved_max_movement": rec["saved_max_movement"],
                    "median_successful_move_distance": rec["median_successful_move_distance"],
                    "successful_moves": rec["successful_moves"],
                    "births": rec["births"],
                    "deaths": rec["deaths"],
                    "wall_seconds": rec["wall_seconds"],
                }
            )
    n = len(diffs)
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
    sd = math.sqrt(var)
    z = 1.95996398454 + 0.841621233573
    n_needed = math.ceil((z * sd / SMALLEST_EFFECT) ** 2) if sd > 0 else 5
    n_planned = max(20, n_needed)
    summary = {
        "n_pilot_pairs": n,
        "paired_diffs_slow_minus_fast": diffs,
        "paired_sd": sd,
        "n_needed_80pct_normal": n_needed,
        "n_planned_floor_20": n_planned,
        "health": health,
        "manipulation_config_ok": all(
            int(h["saved_max_movement"]) == ARMS[h["arm"]] for h in health if h["saved_max_movement"] is not None
        ),
        "manipulation_distance_ok": all(
            h["median_successful_move_distance"] == ARMS[h["arm"]] for h in health
        ),
        "window_complete": all(h["window_steps_used"] == 100 for h in health),
        "total_wall_seconds": sum(float(h["wall_seconds"]) for h in health),
    }
    (ROOT / "pilot_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in summary if k != "health"}, indent=2))


if __name__ == "__main__":
    main()
