#!/usr/bin/env python3
"""Pilot runs. Seeds are never reused in the main study."""

from __future__ import annotations

import csv
import json
import os
import traceback
from datetime import UTC, datetime
from pathlib import Path

from farm.experiments.movement_lineage_assortment.constants import ARMS, PILOT_SEEDS
from farm.experiments.movement_lineage_assortment.runner import run_one

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw" / "pilot"
RUNS = ROOT / "runs.csv"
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
            "phase": "pilot",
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
            "phase": "pilot",
            "arm": arm,
            "seed": seed,
            "commit": "",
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
    RAW.mkdir(parents=True, exist_ok=True)
    jobs = [(arm, seed) for seed in PILOT_SEEDS for arm in ARMS]
    records = []
    # Sequential: two learning runs exhausted host memory and slowed steps by ~20x.
    for arm, seed in jobs:
        row = _job(arm, seed)
        _append_run(row)
        records.append(row)
        print(f"{row['status']} {row['arm']} seed={row['seed']} wall={row['wall_seconds']}", flush=True)
        if row["status"] != "ok":
            print(row["error"], flush=True)
    ok = [r["record"] for r in records if r["record"] is not None]
    (ROOT / "pilot_records.json").write_text(json.dumps(ok, indent=2) + "\n", encoding="utf-8")
    failed = [r for r in records if r["status"] != "ok"]
    if failed:
        raise SystemExit(f"{len(failed)} pilot runs failed")


if __name__ == "__main__":
    main()
