#!/usr/bin/env python3
"""Run the five pilot seeds. Pilot results are not evidence."""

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

from farm.experiments.learning_vs_nolearn.constants import ARMS, HORIZON, PILOT_SEEDS  # noqa: E402
from farm.experiments.learning_vs_nolearn.runner import run_one  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "learning_vs_nolearn" / "raw" / "pilot"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for seed in PILOT_SEEDS:
        for arm in ARMS:
            dest = OUT / f"{arm}__{seed}"
            record_path = dest / "run_record.json"
            if record_path.exists():
                records.append(json.loads(record_path.read_text(encoding="utf-8")))
                print(json.dumps({"arm": arm, "seed": seed, "status": "skipped_existing"}))
                continue
            print(json.dumps({"arm": arm, "seed": seed, "status": "starting", "horizon": HORIZON}), flush=True)
            record = run_one(arm=arm, seed=seed, output_dir=dest, horizon=HORIZON)
            records.append(record)
            print(
                json.dumps(
                    {
                        "arm": arm,
                        "seed": seed,
                        "status": record["status"],
                        "late_census": record["late_census"],
                        "deaths": record["deaths"],
                        "wall_seconds": record["wall_seconds"],
                        "training_last": record["training_last"],
                    }
                ),
                flush=True,
            )
    (OUT / "records.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
