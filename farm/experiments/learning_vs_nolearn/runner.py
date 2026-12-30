"""Run one arm and seed of the learning-versus-no-learning census study."""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from farm.config import SimulationConfig
from farm.core.simulation import run_simulation
from farm.experiments.learning_vs_nolearn.constants import ENGINE_COMMIT, HORIZON
from farm.experiments.learning_vs_nolearn.controls import apply_arm, training_snapshot
from farm.experiments.learning_vs_nolearn.measure import clear_simulation_databases, find_db, measure_run


def build_config(seed: int) -> SimulationConfig:
    config = SimulationConfig.from_centralized_config(environment="development")
    config.seed = seed
    config.database.use_in_memory_db = False
    config.database.persist_db_on_completion = True
    return config


def run_one(
    *,
    arm: str,
    seed: int,
    output_dir: Path,
    horizon: int = HORIZON,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    clear_simulation_databases(output_dir)
    started = datetime.now(UTC).isoformat()
    t0 = time.perf_counter()
    snapshots: list[dict[str, int]] = []

    def on_environment_ready(environment: Any) -> None:
        apply_arm(environment, arm, seed)
        snapshots.append(training_snapshot(environment))

    def on_step_end(environment: Any, _step: int) -> None:
        apply_arm(environment, arm, seed)
        snapshots.append(training_snapshot(environment))

    config = build_config(seed)
    run_simulation(
        num_steps=horizon,
        config=config,
        path=str(output_dir),
        save_config=True,
        seed=seed,
        disable_console_logging=True,
        on_environment_ready=on_environment_ready,
        on_step_end=on_step_end,
    )
    wall = time.perf_counter() - t0
    db_path = find_db(output_dir)
    measures = measure_run(db_path, horizon)
    last = snapshots[-1] if snapshots else {}
    living = [snapshot for snapshot in snapshots if snapshot.get("alive", 0) > 0]
    training_check = living[-1] if living else last
    record = {
        "arm": arm,
        "seed": seed,
        "commit": ENGINE_COMMIT,
        "horizon": horizon,
        "start": started,
        "end": datetime.now(UTC).isoformat(),
        "wall_seconds": wall,
        "status": "ok",
        "output_path": str(output_dir),
        "db_path": str(db_path),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "training_last": last,
        "training_check": training_check,
        "training_any_enabled": any(s.get("training_enabled", 0) > 0 for s in snapshots),
        "training_any_disabled": any(s.get("training_disabled", 0) > 0 for s in snapshots),
        **measures,
    }
    (output_dir / "run_record.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record
