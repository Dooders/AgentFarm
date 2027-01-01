#!/usr/bin/env python3
"""Frozen primary analysis. Do not edit after the freeze."""

from __future__ import annotations

import json
from pathlib import Path

from farm.experiments.movement_lineage_assortment.analysis import analyze_pairs
from farm.experiments.movement_lineage_assortment.constants import ARMS

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def manipulation_ok(records: list[dict]) -> bool:
    if not records:
        return False
    for rec in records:
        arm = rec["arm"]
        if rec.get("saved_max_movement") != ARMS[arm]:
            return False
        if rec.get("median_successful_move_distance") != float(ARMS[arm]):
            return False
        if rec.get("successful_moves", 0) < 1:
            return False
        if rec.get("assortment_late") is None:
            return False
        if rec.get("window_steps_used") != 100:
            return False
    return True


def main() -> None:
    records = json.loads((RESULTS / "main_records.json").read_text(encoding="utf-8"))
    seeds = json.loads((ROOT / "main_seeds.json").read_text(encoding="utf-8"))
    by_key = {(r["arm"], int(r["seed"])): r for r in records}
    slow = []
    fast = []
    missing = []
    for seed in seeds:
        seed = int(seed)
        if ("slow", seed) not in by_key or ("fast", seed) not in by_key:
            missing.append(seed)
            continue
        slow.append(float(by_key[("slow", seed)]["assortment_late"]))
        fast.append(float(by_key[("fast", seed)]["assortment_late"]))
    ok = manipulation_ok(records) and not missing
    result = analyze_pairs(slow, fast, manipulation_ok=ok)
    result["missing_seeds"] = missing
    result["n_records"] = len(records)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
