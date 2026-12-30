"""Run one arm and seed of the share-range census study."""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from farm.config import SimulationConfig
from farm.core.simulation import run_simulation
from farm.experiments.share_range_census.constants import ARMS, ENGINE_COMMIT, GATHERING_RANGE, HORIZON
from farm.experiments.share_range_census.measure import find_db, measure_run


def build_config(seed: int, arm: str) -> SimulationConfig:
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    config = SimulationConfig.from_centralized_config(environment="development")
    config.seed = seed
    config.database.use_in_memory_db = False
    config.database.persist_db_on_completion = True
    config.agent_behavior.gathering_range = GATHERING_RANGE
    config.modules.share_range = ARMS[arm]
    return config


def run_one(
    *,
    arm: str,
    seed: int,
    output_dir: Path,
    horizon: int = HORIZON,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(UTC).isoformat()
    t0 = time.perf_counter()
    config = build_config(seed, arm)
    run_simulation(
        num_steps=horizon,
        config=config,
        path=str(output_dir),
        save_config=True,
        seed=seed,
        disable_console_logging=True,
    )
    wall = time.perf_counter() - t0
    db_path = find_db(output_dir)
    measures = measure_run(db_path, output_dir, horizon)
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
        **measures,
    }
    (output_dir / "run_record.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record
