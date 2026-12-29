#!/usr/bin/env python3
"""Frozen primary analysis. Reads saved run records only."""

from __future__ import annotations

import json
from pathlib import Path

from farm.experiments.learning_vs_nolearn.analysis import analyze_results

ROOT = Path(__file__).resolve().parent
RECORDS = ROOT / "results" / "main_records.json"
OUT = ROOT / "results" / "results.json"


def main() -> None:
    rows = json.loads(RECORDS.read_text(encoding="utf-8"))
    manipulation_ok = True
    for row in rows:
        last = row["training_last"]
        if row["arm"] == "learning":
            ok = last["alive"] == 0 or (
                last["training_enabled"] == last["alive"] and last["training_disabled"] == 0
            )
        else:
            ok = last["alive"] == 0 or (
                last["training_disabled"] == last["alive"] and last["training_enabled"] == 0
            )
        if not ok:
            manipulation_ok = False
    result = analyze_results(RECORDS, manipulation_ok=manipulation_ok)
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["primary"], indent=2))


if __name__ == "__main__":
    main()
