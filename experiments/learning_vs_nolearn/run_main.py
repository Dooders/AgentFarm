#!/usr/bin/env python3
"""Run the frozen main sample. Do not inspect the primary measure until all runs finish."""

from __future__ import annotations

import csv
import json
import os
import shutil
import sys
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable, *sys.argv])

from farm.cpu_thread_bootstrap import pin_cpu_math_threads  # noqa: E402

pin_cpu_math_threads(1)

from farm.experiments.learning_vs_nolearn.constants import (  # noqa: E402
    ARMS,
    CORRECTION_METHOD,
    ENGINE_COMMIT,
    HORIZON,
    MAIN_SEEDS,
    PLANNED_ANALYSIS,
    PRIMARY_ENDPOINT,
    RUNNER_NAME,
)
from farm.experiments.learning_vs_nolearn.runner import run_one  # noqa: E402
from farm.provenance.preregistration import record_preregistration  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "experiments" / "learning_vs_nolearn"
RAW = STUDY / "raw" / "main"
RESULTS = STUDY / "results"
RUNS_CSV = STUDY / "runs.csv"


def _append(row: dict) -> None:
    fieldnames = ["arm", "seed", "commit", "start", "end", "status", "output_path", "wall_seconds"]
    exists = RUNS_CSV.exists()
    with RUNS_CSV.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fieldnames})


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    record_preregistration(
        RESULTS,
        runner=RUNNER_NAME,
        arms=list(ARMS),
        seeds=list(MAIN_SEEDS),
        primary_endpoint=PRIMARY_ENDPOINT,
        planned_analysis=PLANNED_ANALYSIS,
        correction_method=CORRECTION_METHOD,
        parameters={"horizon": HORIZON, "engine_commit": ENGINE_COMMIT},
    )
    records = []
    for seed in MAIN_SEEDS:
        for arm in ARMS:
            dest = RAW / f"{arm}__{seed}"
            record_path = dest / "run_record.json"
            if record_path.exists():
                records.append(json.loads(record_path.read_text(encoding="utf-8")))
                print(json.dumps({"arm": arm, "seed": seed, "status": "skipped_existing"}), flush=True)
                continue
            print(json.dumps({"arm": arm, "seed": seed, "status": "starting"}), flush=True)
            try:
                record = run_one(arm=arm, seed=seed, output_dir=dest, horizon=HORIZON)
            except Exception as exc:
                _append(
                    {
                        "arm": arm,
                        "seed": seed,
                        "commit": ENGINE_COMMIT,
                        "start": "",
                        "end": "",
                        "status": f"failed:{type(exc).__name__}",
                        "output_path": str(dest),
                        "wall_seconds": "",
                    }
                )
                print(json.dumps({"arm": arm, "seed": seed, "status": "retry"}), flush=True)
                if dest.exists():
                    shutil.rmtree(dest)
                record = run_one(arm=arm, seed=seed, output_dir=dest, horizon=HORIZON)
            records.append(record)
            _append(
                {
                    "arm": arm,
                    "seed": seed,
                    "commit": ENGINE_COMMIT,
                    "start": record["start"],
                    "end": record["end"],
                    "status": record["status"],
                    "output_path": record["output_path"],
                    "wall_seconds": record["wall_seconds"],
                }
            )
            # Health only: finished, manipulation flags present. No census printed.
            print(
                json.dumps(
                    {
                        "arm": arm,
                        "seed": seed,
                        "status": record["status"],
                        "wall_seconds": record["wall_seconds"],
                        "training_last": record["training_last"],
                    }
                ),
                flush=True,
            )
    (RESULTS / "main_records.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
