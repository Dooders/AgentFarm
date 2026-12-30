#!/usr/bin/env python3
"""Main runs for the frozen share-range census study."""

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

from farm.experiments.share_range_census.constants import ENGINE_COMMIT  # noqa: E402
from farm.experiments.share_range_census.runner import run_one  # noqa: E402
from farm.provenance.preregistration import record_preregistration  # noqa: E402

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw" / "main"
RUNS = ROOT / "runs.csv"
RESULTS = ROOT / "results"
SEEDS_PATH = ROOT / "main_seeds.json"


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
    seeds = json.loads(SEEDS_PATH.read_text(encoding="utf-8"))["seeds"]
    RESULTS.mkdir(parents=True, exist_ok=True)
    record_preregistration(
        RESULTS,
        runner="farm.experiments.share_range_census",
        arms=["wide", "local"],
        seeds=seeds,
        primary_endpoint={
            "name": "late_census",
            "formula": "count of agent_states rows at step 400",
            "contrast": "local minus wide",
            "horizon": 400,
        },
        planned_analysis="paired t-test of local minus wide census; 95 percent interval; Cohen dz",
        correction_method="none; one primary comparison",
        parameters={
            "wide_share_range": 30.0,
            "local_share_range": 6.0,
            "gathering_range": 6.0,
            "horizon": 400,
            "smallest_effect": 3.0,
            "engine_commit": ENGINE_COMMIT,
        },
    )
    RAW.mkdir(parents=True, exist_ok=True)
    records = []
    for seed in seeds:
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
                record = run_one(arm=arm, seed=int(seed), output_dir=out)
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
            print(json.dumps({"arm": arm, "seed": seed, "status": status}))
    (RESULTS / "main_records.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
