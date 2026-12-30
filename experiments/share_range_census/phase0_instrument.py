#!/usr/bin/env python3
"""Phase 0 instrument check: determinism, basic behaviors, and speed.

Must be launched with PYTHONHASHSEED=0. Pins CPU math threads before importing
numpy/torch, matching run_simulation.py.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

if os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable, *sys.argv])

# Delayed so CPU math threads are pinned before numpy/torch import.
from farm.cpu_thread_bootstrap import pin_cpu_math_threads  # noqa: E402

pin_cpu_math_threads(1)

from farm.config import SimulationConfig  # noqa: E402
from farm.core.simulation import run_simulation  # noqa: E402

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw" / "phase0"
SEED = 424242
DET_STEPS = 80
SPEED_STEPS = 200
ENGINE_COMMIT = "b176317fbd56b9804e07056bc9dce2181bd576fe"


def _config() -> SimulationConfig:
    config = SimulationConfig.from_centralized_config(environment="development")
    config.seed = SEED
    config.database.use_in_memory_db = False
    config.database.persist_db_on_completion = True
    return config


def _find_db(run_dir: Path) -> Path:
    matches = sorted(run_dir.glob("simulation_*.db"))
    if not matches:
        raise FileNotFoundError(f"no simulation_*.db in {run_dir}")
    return matches[0]


def _digest_run(db_path: Path) -> dict:
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    states = list(
        con.execute(
            """
            SELECT step_number, agent_id, position_x, position_y,
                   resource_level, current_health, age
            FROM agent_states
            ORDER BY step_number, agent_id
            """
        )
    )
    actions = list(
        con.execute(
            """
            SELECT step_number, agent_id, action_type, reward
            FROM agent_actions
            ORDER BY step_number, agent_id, action_id
            """
        )
    )
    agents = list(
        con.execute(
            """
            SELECT agent_id, birth_time, death_time, position_x, position_y
            FROM agents
            ORDER BY agent_id
            """
        )
    )
    resources = list(
        con.execute(
            """
            SELECT step_number, resource_id, amount
            FROM resource_states
            ORDER BY step_number, resource_id
            """
        )
    )
    hasher = hashlib.sha256()
    for row in states:
        hasher.update(repr(tuple(row)).encode())
    for row in actions:
        hasher.update(repr(tuple(row)).encode())
    for row in agents:
        hasher.update(repr(tuple(row)).encode())
    for row in resources:
        hasher.update(repr(tuple(row)).encode())

    moved = 0
    first_pos: dict[str, tuple[float, float]] = {}
    last_pos: dict[str, tuple[float, float]] = {}
    resource_gain_events = 0
    prev_resources: dict[str, float] = {}
    for row in states:
        agent_id = row["agent_id"]
        pos = (float(row["position_x"]), float(row["position_y"]))
        if agent_id not in first_pos:
            first_pos[agent_id] = pos
        last_pos[agent_id] = pos
        prev = prev_resources.get(agent_id)
        if prev is not None and float(row["resource_level"]) > prev:
            resource_gain_events += 1
        prev_resources[agent_id] = float(row["resource_level"])
    for agent_id, start in first_pos.items():
        if last_pos[agent_id] != start:
            moved += 1

    action_counts: dict[str, int] = {}
    gather_positive = 0
    gather_rows = 0
    for row in actions:
        action = str(row["action_type"])
        action_counts[action] = action_counts.get(action, 0) + 1
        if action == "gather":
            gather_rows += 1
            if row["reward"] is not None and float(row["reward"]) > 0:
                gather_positive += 1

    births_after_start = sum(1 for row in agents if int(row["birth_time"] or 0) > 0)
    deaths = [row for row in agents if row["death_time"] is not None]
    death_steps = [int(row["death_time"]) for row in deaths]
    last_step = max((int(row["step_number"]) for row in states), default=-1)
    census_last = sum(1 for row in states if int(row["step_number"]) == last_step)
    agent_states = len(states)
    con.close()
    return {
        "digest": hasher.hexdigest(),
        "n_agents": len(agents),
        "n_moved": moved,
        "resource_gain_events": resource_gain_events,
        "gather_rows": gather_rows,
        "gather_positive_reward": gather_positive,
        "births_after_start": births_after_start,
        "n_deaths": len(deaths),
        "first_death_step": min(death_steps) if death_steps else None,
        "last_death_step": max(death_steps) if death_steps else None,
        "last_step": last_step,
        "census_last": census_last,
        "agent_states": agent_states,
        "action_counts": action_counts,
    }


def _run(label: str, steps: int) -> dict:
    run_dir = RAW / label
    if run_dir.exists():
        for child in run_dir.rglob("*"):
            if child.is_file():
                child.unlink()
    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    run_simulation(
        num_steps=steps,
        config=_config(),
        path=str(run_dir),
        save_config=True,
        seed=SEED,
        disable_console_logging=True,
    )
    wall = time.perf_counter() - t0
    db_path = _find_db(run_dir)
    measures = _digest_run(db_path)
    return {
        "label": label,
        "steps": steps,
        "seed": SEED,
        "commit": ENGINE_COMMIT,
        "wall_seconds": wall,
        "db_path": str(db_path),
        **measures,
    }


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    first = _run("det_a", DET_STEPS)
    second = _run("det_b", DET_STEPS)
    speed = _run("speed", SPEED_STEPS)
    ms_per_agent_step = (speed["wall_seconds"] * 1000.0) / max(speed["agent_states"], 1)
    report = {
        "engine_commit": ENGINE_COMMIT,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "determinism_match": first["digest"] == second["digest"],
        "det_a": first,
        "det_b": second,
        "speed": speed,
        "ms_per_agent_step": ms_per_agent_step,
        "phase0_wall_seconds": first["wall_seconds"] + second["wall_seconds"] + speed["wall_seconds"],
    }
    out = RAW / "phase0_report.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("determinism_match", "ms_per_agent_step", "phase0_wall_seconds")}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
