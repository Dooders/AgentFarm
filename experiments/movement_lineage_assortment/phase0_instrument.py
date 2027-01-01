#!/usr/bin/env python3
"""Phase 0 instrument check: determinism, basic behaviors, and speed.

Writes JSON under experiments/_draft/phase0/. Does not look at any later
study's primary measure.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path

from farm.config import SimulationConfig
from farm.core.simulation import run_simulation

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "phase0"
RAW = ROOT / "raw" / "phase0"
SEED = 424242
DET_STEPS = 80
SPEED_STEPS = 200
COMMIT = "b176317fbd56b9804e07056bc9dce2181bd576fe"


def _config(seed: int) -> SimulationConfig:
    config = SimulationConfig.from_centralized_config(environment="development")
    config.seed = seed
    config.database.use_in_memory_db = False
    config.database.persist_db_on_completion = True
    return config


def _find_db(directory: Path) -> Path:
    dbs = sorted(directory.glob("simulation_*.db"))
    if not dbs:
        raise FileNotFoundError(f"no simulation_*.db in {directory}")
    return dbs[0]


def _digest_db(db_path: Path) -> str:
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            """
            SELECT step_number, agent_id, position_x, position_y, resource_level,
                   current_health, age
            FROM agent_states
            ORDER BY step_number, agent_id
            """
        ).fetchall()
        actions = conn.execute(
            """
            SELECT step_number, agent_id, action_type, action_target_id
            FROM agent_actions
            ORDER BY step_number, agent_id, action_type
            """
        ).fetchall()
    finally:
        conn.close()
    payload = json.dumps({"states": rows, "actions": actions}, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _behavior_counts(db_path: Path) -> dict:
    conn = sqlite3.connect(db_path)
    try:
        moved = conn.execute(
            """
            SELECT COUNT(DISTINCT a.agent_id)
            FROM agent_states a
            JOIN agent_states b
              ON a.agent_id = b.agent_id
             AND b.step_number = (
                    SELECT MIN(step_number) FROM agent_states s WHERE s.agent_id = a.agent_id
                 )
            WHERE a.position_x != b.position_x OR a.position_y != b.position_y
            """
        ).fetchone()[0]
        actions = dict(
            conn.execute(
                """
                SELECT action_type, COUNT(*)
                FROM agent_actions
                GROUP BY action_type
                """
            ).fetchall()
        )
        successful_gather = conn.execute(
            """
            SELECT COUNT(*) FROM agent_actions
            WHERE action_type = 'gather'
              AND details LIKE '%"success": true%'
            """
        ).fetchone()[0]
        # details may store success separately; also count gather rows with a target
        gather_with_target = conn.execute(
            """
            SELECT COUNT(*) FROM agent_actions
            WHERE action_type = 'gather' AND action_target_id IS NOT NULL
            """
        ).fetchone()[0]
        births = conn.execute(
            "SELECT COUNT(*) FROM agents WHERE birth_time > 0"
        ).fetchone()[0]
        deaths = conn.execute(
            "SELECT COUNT(*) FROM agents WHERE death_time IS NOT NULL"
        ).fetchone()[0]
        n_agents = conn.execute("SELECT COUNT(*) FROM agents").fetchone()[0]
        max_step = conn.execute("SELECT MAX(step_number) FROM agent_states").fetchone()[0]
        agent_steps = conn.execute("SELECT COUNT(*) FROM agent_states").fetchone()[0]
        census_end = conn.execute(
            "SELECT COUNT(*) FROM agent_states WHERE step_number = ?",
            (max_step,),
        ).fetchone()[0]
        sample_details = conn.execute(
            "SELECT action_type, details FROM agent_actions WHERE details IS NOT NULL LIMIT 8"
        ).fetchall()
        genome_sample = conn.execute(
            "SELECT agent_id, genome_id, generation, birth_time FROM agents LIMIT 8"
        ).fetchall()
    finally:
        conn.close()
    return {
        "agents_that_changed_position": int(moved),
        "action_counts": {str(k): int(v) for k, v in actions.items()},
        "successful_gather_like_success_true": int(successful_gather),
        "gather_with_target": int(gather_with_target),
        "births_after_step_0": int(births),
        "deaths": int(deaths),
        "n_agents_ever": int(n_agents),
        "max_step": int(max_step) if max_step is not None else None,
        "agent_steps": int(agent_steps),
        "census_at_last_logged_step": int(census_end),
        "sample_action_details": [
            {"action_type": a, "details": d} for a, d in sample_details
        ],
        "genome_sample": [
            {
                "agent_id": r[0],
                "genome_id": r[1],
                "generation": r[2],
                "birth_time": r[3],
            }
            for r in genome_sample
        ],
    }


def _run(label: str, seed: int, steps: int) -> dict:
    out_dir = RAW / label
    if out_dir.exists():
        for child in out_dir.iterdir():
            if child.is_file():
                child.unlink()
    out_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(UTC).isoformat()
    t0 = time.perf_counter()
    run_simulation(
        num_steps=steps,
        config=_config(seed),
        path=str(out_dir),
        save_config=True,
        seed=seed,
        disable_console_logging=True,
    )
    wall = time.perf_counter() - t0
    db_path = _find_db(out_dir)
    counts = _behavior_counts(db_path)
    digest = _digest_db(db_path)
    ms_per_agent_step = (wall * 1000.0) / max(counts["agent_steps"], 1)
    return {
        "label": label,
        "seed": seed,
        "steps": steps,
        "commit": COMMIT,
        "start": started,
        "end": datetime.now(UTC).isoformat(),
        "wall_seconds": wall,
        "digest": digest,
        "db_path": str(db_path),
        "ms_per_agent_step": ms_per_agent_step,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        **counts,
    }


def main() -> None:
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise SystemExit("PYTHONHASHSEED must be 0")
    OUT.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)

    det_a = _run("det_a", SEED, DET_STEPS)
    det_b = _run("det_b", SEED, DET_STEPS)
    speed = _run("speed", SEED + 1, SPEED_STEPS)

    report = {
        "commit": COMMIT,
        "determinism_match": det_a["digest"] == det_b["digest"],
        "det_a": det_a,
        "det_b": det_b,
        "speed": speed,
        "behaviors": {
            "moved": det_a["agents_that_changed_position"] > 0,
            "ate": det_a["gather_with_target"] > 0 or det_a["action_counts"].get("gather", 0) > 0,
            "reproduced": det_a["births_after_step_0"] > 0,
            "died": det_a["deaths"] > 0,
        },
    }
    (OUT / "phase0_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "determinism_match": report["determinism_match"],
        "behaviors": report["behaviors"],
        "speed_ms_per_agent_step": speed["ms_per_agent_step"],
        "speed_wall_seconds": speed["wall_seconds"],
        "speed_agent_steps": speed["agent_steps"],
        "det_a_moved": det_a["agents_that_changed_position"],
        "det_a_births": det_a["births_after_step_0"],
        "det_a_deaths": det_a["deaths"],
        "det_a_actions": det_a["action_counts"],
    }, indent=2))


if __name__ == "__main__":
    main()
