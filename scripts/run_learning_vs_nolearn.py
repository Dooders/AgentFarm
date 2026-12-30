#!/usr/bin/env python3
"""CLI for the learning-versus-no-learning census study."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable, *sys.argv])

from farm.cpu_thread_bootstrap import pin_cpu_math_threads  # noqa: E402

pin_cpu_math_threads(1)

from farm.experiments.learning_vs_nolearn import constants as study_constants  # noqa: E402
from farm.experiments.learning_vs_nolearn.constants import (  # noqa: E402
    ARMS,
    CORRECTION_METHOD,
    ENGINE_COMMIT,
    HORIZON,
    PILOT_SEEDS,
    PLANNED_ANALYSIS,
    PRIMARY_ENDPOINT,
    RUNNER_NAME,
)
from farm.experiments.learning_vs_nolearn.runner import run_one  # noqa: E402
from farm.provenance.preregistration import record_preregistration  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS_CSV = ROOT / "experiments" / "learning_vs_nolearn" / "runs.csv"


def _append_run(row: dict) -> None:
    RUNS_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "arm",
        "seed",
        "commit",
        "start",
        "end",
        "status",
        "output_path",
        "wall_seconds",
        "late_census",
    ]
    exists = RUNS_CSV.exists()
    with RUNS_CSV.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fieldnames})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    if args.pilot:
        seeds = PILOT_SEEDS
        results_dir = ROOT / "experiments" / "learning_vs_nolearn" / "raw" / "pilot"
        arms = ARMS
        single_run = False
    else:
        if args.arm is None or args.seed is None or args.output_dir is None:
            raise SystemExit("pass --pilot, or --arm --seed --output-dir")
        seeds = (args.seed,)
        results_dir = args.output_dir
        arms = (args.arm,)
        single_run = True

    # Pilot runs are not evidence and are not the frozen main sample.
    if not args.pilot:
        record_preregistration(
            ROOT / "experiments" / "learning_vs_nolearn" / "results",
            runner=RUNNER_NAME,
            arms=list(ARMS),
            seeds=list(study_constants.MAIN_SEEDS),
            primary_endpoint=PRIMARY_ENDPOINT,
            planned_analysis=PLANNED_ANALYSIS,
            correction_method=CORRECTION_METHOD,
            parameters={"horizon": HORIZON, "engine_commit": ENGINE_COMMIT},
        )

    records = []
    for seed in seeds:
        for arm in arms:
            out = results_dir if single_run else results_dir / f"{arm}__{seed}"
            start_row = {
                "arm": arm,
                "seed": seed,
                "commit": "959013a8ff87cbf69033cd7f07cad1c805560a17",
                "start": "",
                "end": "",
                "status": "started",
                "output_path": str(out),
                "wall_seconds": "",
                "late_census": "",
            }
            try:
                record = run_one(arm=arm, seed=seed, output_dir=out, horizon=HORIZON)
                records.append(record)
                _append_run(record)
                print(json.dumps({"arm": arm, "seed": seed, "status": "ok", "late_census": record["late_census"]}))
            except Exception as exc:
                fail = {
                    **start_row,
                    "status": f"failed:{type(exc).__name__}",
                    "end": "",
                }
                _append_run(fail)
                raise
    summary_path = results_dir / "records.json"
    summary_path.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
