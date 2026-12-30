#!/usr/bin/env python3
"""Pilot: five unused seeds, both arms. Not evidence."""

from __future__ import annotations

import csv
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable, *sys.argv])

# Delayed so CPU math threads are pinned before numpy/torch import.
from farm.cpu_thread_bootstrap import pin_cpu_math_threads  # noqa: E402

pin_cpu_math_threads(1)

from farm.experiments.share_range_census.constants import ENGINE_COMMIT, PILOT_SEEDS  # noqa: E402
from farm.experiments.share_range_census.runner import run_one  # noqa: E402

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw" / "pilot"
RUNS = ROOT / "runs.csv"


def _append_run(row: dict) -> None:
    exists = RUNS.exists() and RUNS.stat().st_size > 0
    with RUNS.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["arm", "seed", "commit", "start", "end", "status", "output_path"],
        )
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    records = []
    for seed in PILOT_SEEDS:
        for arm in ("wide", "local"):
            out = RAW / arm / str(seed)
            start = datetime.now(UTC).isoformat()
            _append_run(
                {
                    "arm": arm,
                    "seed": seed,
                    "commit": ENGINE_COMMIT,
                    "start": start,
                    "end": "",
                    "status": "running",
                    "output_path": str(out),
                }
            )
            try:
                record = run_one(arm=arm, seed=seed, output_dir=out)
                status = "ok"
            except Exception as exc:
                record = {
                    "arm": arm,
                    "seed": seed,
                    "status": "failed",
                    "error": str(exc),
                    "output_path": str(out),
                }
                status = "failed"
            end = datetime.now(UTC).isoformat()
            _append_run(
                {
                    "arm": arm,
                    "seed": seed,
                    "commit": ENGINE_COMMIT,
                    "start": start,
                    "end": end,
                    "status": status,
                    "output_path": str(out),
                }
            )
            records.append(record)
            print(json.dumps({"arm": arm, "seed": seed, "status": status, "census": record.get("census")}))
    (ROOT / "pilot_records.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
