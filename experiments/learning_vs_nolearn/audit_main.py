#!/usr/bin/env python3
"""Audit the finished main sample before analysis."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable, *sys.argv])

from farm.cpu_thread_bootstrap import pin_cpu_math_threads  # noqa: E402

pin_cpu_math_threads(1)

from farm.experiments.learning_vs_nolearn.constants import ARMS, ENGINE_COMMIT, MAIN_SEEDS  # noqa: E402
from farm.experiments.learning_vs_nolearn.runner import run_one  # noqa: E402

ROOT = Path(__file__).resolve().parent
RECORDS = ROOT / "results" / "main_records.json"
OUT = ROOT / "results" / "audit.json"
REPRO_DIR = ROOT / "raw" / "repro" / "learning__1001"


def main() -> None:
    rows = json.loads(RECORDS.read_text(encoding="utf-8"))
    cells = {(row["arm"], int(row["seed"])) for row in rows}
    planned = {(arm, seed) for seed in MAIN_SEEDS for arm in ARMS}
    missing = sorted(planned - cells)
    extra = sorted(cells - planned)
    census_by_arm = {arm: [] for arm in ARMS}
    problems = []
    for row in rows:
        census_by_arm[row["arm"]].append(row["late_census"])
        if row["commit"] != ENGINE_COMMIT:
            problems.append(f"commit mismatch {row['arm']} {row['seed']}")
        if row["saved_gathering_range"] != 6:
            problems.append(f"gathering_range {row['saved_gathering_range']} on {row['arm']} {row['seed']}")
        if row["saved_use_in_memory_db"] is not False:
            problems.append(f"in-memory db on {row['arm']} {row['seed']}")
        if row["agents_that_moved"] <= 0:
            problems.append(f"no movement {row['arm']} {row['seed']}")
        if row["resource_gain_events"] <= 0:
            problems.append(f"no eating {row['arm']} {row['seed']}")
        if row["deaths"] <= 0:
            problems.append(f"no deaths {row['arm']} {row['seed']}")
        check = row.get("training_check") or row["training_last"]
        if not check.get("alive"):
            problems.append(f"no living snapshot for manipulation check {row['arm']} {row['seed']}")
        elif row["arm"] == "learning":
            if check["training_enabled"] != check["alive"]:
                problems.append(f"learning flag {row['seed']}")
        elif check["training_enabled"] != 0 or check["training_disabled"] != check["alive"]:
            problems.append(f"{row['arm']} flag {row['seed']}")
    distinct = {arm: len(set(vals)) for arm, vals in census_by_arm.items()}
    original = next(row for row in rows if row["arm"] == "learning" and int(row["seed"]) == 1001)
    if REPRO_DIR.exists():
        for leftover in REPRO_DIR.glob("*"):
            leftover.unlink()
    repro = run_one(arm="learning", seed=1001, output_dir=REPRO_DIR, horizon=400)
    repro_match = (
        repro["late_census"] == original["late_census"]
        and repro["deaths"] == original["deaths"]
        and repro["births"] == original["births"]
        and repro["gather_share"] == original["gather_share"]
    )
    audit = {
        "n_records": len(rows),
        "missing_cells": missing,
        "extra_cells": extra,
        "distinct_census_values": distinct,
        "problems": problems,
        "repro_seed": 1001,
        "repro_arm": "learning",
        "repro_match": repro_match,
        "original_late_census": original["late_census"],
        "repro_late_census": repro["late_census"],
        "main_wall_seconds": sum(float(row["wall_seconds"]) for row in rows),
        "repro_wall_seconds": repro["wall_seconds"],
    }
    OUT.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))
    if missing or extra or problems or not repro_match:
        raise SystemExit("audit failed")
    if any(count < 2 for count in distinct.values()):
        raise SystemExit("seeds did not produce distinct census values")


if __name__ == "__main__":
    main()
