#!/usr/bin/env python3
"""Main runs. Call only after the freeze commit is pushed."""

from __future__ import annotations

import csv
import json
import os
import traceback
from datetime import UTC, datetime
from pathlib import Path

from farm.experiments.movement_lineage_assortment.constants import ARMS, ENGINE_COMMIT
from farm.experiments.movement_lineage_assortment.runner import run_one
from farm.provenance.preregistration import record_preregistration

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw" / "main"
RUNS = ROOT / "runs.csv"
RESULTS = ROOT / "results"
FIELDS = [
    "phase",
    "arm",
    "seed",
    "commit",
    "start",
    "end",
    "status",
    "output_path",
    "wall_seconds",
    "error",
]


def _append_run(row: dict) -> None:
    new_file = not RUNS.exists()
    with RUNS.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in FIELDS})


def _job(arm: str, seed: int) -> dict:
    out = RAW / f"{arm}_seed{seed}"
    start = datetime.now(UTC).isoformat()
    try:
        record = run_one(arm=arm, seed=seed, output_dir=out)
        return {
            "phase": "main",
            "arm": arm,
            "seed": seed,
            "commit": record["commit"],
            "start": record["start"],
            "end": record["end"],
            "status": "ok",
            "output_path": str(out),
            "wall_seconds": record["wall_seconds"],
            "error": "",
            "record": record,
        }
    except Exception as exc:
        return {
            "phase": "main",
            "arm": arm,
            "seed": seed,
            "commit": ENGINE_COMMIT,
            "start": start,
            "end": datetime.now(UTC).isoformat(),
            "status": "failed",
            "output_path": str(out),
            "wall_seconds": "",
            "error": f"{exc}\n{traceback.format_exc()}",
            "record": None,
        }


def main() -> None:
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise SystemExit("PYTHONHASHSEED must be 0")
    seeds = json.loads((ROOT / "main_seeds.json").read_text(encoding="utf-8"))
    RESULTS.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    record_preregistration(
        RESULTS,
        runner="farm.experiments.movement_lineage_assortment",
        primary_endpoint={
            "name": "late_founding_lineage_excess_assortment",
            "window": [300, 399],
            "contrast": "slow_minus_fast",
            "smallest_effect": 0.05,
        },
        arms=["fast", "slow"],
        seeds=seeds,
        planned_analysis="paired_ttest of slow minus fast late excess assortment; 95% interval; Cohen dz",
        correction_method="none; one primary comparison",
        parameters={
            "horizon": 400,
            "max_movement": {"fast": 8, "slow": 2},
            "k_neighbors": 4,
            "engine_commit": ENGINE_COMMIT,
        },
    )
    jobs = [(arm, int(seed)) for seed in seeds for arm in ARMS]
    records = []
    for arm, seed in jobs:
        row = _job(arm, seed)
        _append_run(row)
        records.append(row)
        print(f"{row['status']} {row['arm']} seed={row['seed']} wall={row['wall_seconds']}", flush=True)
        if row["status"] != "ok":
            print(row["error"], flush=True)
    ok = [r["record"] for r in records if r["record"] is not None]
    (RESULTS / "main_records.json").write_text(json.dumps(ok, indent=2) + "\n", encoding="utf-8")
    failed = [r for r in records if r["status"] != "ok"]
    if failed:
        raise SystemExit(f"{len(failed)} main runs failed")


if __name__ == "__main__":
    main()
