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

from farm.cpu_thread_bootstrap import pin_cpu_math_threads  # noqa: E402

pin_cpu_math_threads(1)

from farm.config import SimulationConfig  # noqa: E402
from farm.core.simulation import run_simulation  # noqa: E402

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw" / "phase0"
SEED = 424242
DET_STEPS = 80
SPEED_STEPS = 200


def _config() -> SimulationConfig:
    config = SimulationConfig.from_centralized_config(environment="development")
    config.seed = SEED
    # Nested database fields: a flat setattr on SimulationConfig is ignored.
    config.database.use_in_memory_db = False
    config.database.persist_db_on_completion = True
    return config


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
        aid = row["agent_id"]
        pos = (row["position_x"], row["position_y"])
        if aid not in first_pos:
            first_pos[aid] = pos
        last_pos[aid] = pos
        prev = prev_resources.get(aid)
        if prev is not None and row["resource_level"] > prev + 1e-9:
            resource_gain_events += 1
        prev_resources[aid] = row["resource_level"]
    for aid, start in first_pos.items():
        end = last_pos[aid]
        if abs(end[0] - start[0]) > 1e-9 or abs(end[1] - start[1]) > 1e-9:
            moved += 1

    action_counts: dict[str, int] = {}
    gather_success = 0
    for row in actions:
        action_counts[row["action_type"]] = action_counts.get(row["action_type"], 0) + 1
        if row["action_type"] == "gather" and (row["reward"] or 0) > 0:
            gather_success += 1

    births = sum(1 for row in agents if (row["birth_time"] or 0) > 0)
    deaths = sum(1 for row in agents if row["death_time"] is not None)
    n_agents = len(agents)
    n_states = len(states)
    n_actions = len(actions)
    max_step = max((row["step_number"] for row in states), default=-1)
    con.close()
    return {
        "digest": hasher.hexdigest(),
        "n_agents": n_agents,
        "n_states": n_states,
        "n_actions": n_actions,
        "max_step": max_step,
        "agents_that_moved": moved,
        "resource_gain_events": resource_gain_events,
        "gather_actions": action_counts.get("gather", 0),
        "gather_success_reward_positive": gather_success,
        "reproduce_actions": action_counts.get("reproduce", 0),
        "births_after_start": births,
        "deaths": deaths,
        "action_counts": action_counts,
    }


def _run(label: str, steps: int) -> dict:
    out_dir = RAW / label
    out_dir.mkdir(parents=True, exist_ok=True)
    config = _config()
    t0 = time.perf_counter()
    env = run_simulation(
        num_steps=steps,
        config=config,
        path=str(out_dir),
        save_config=True,
        seed=SEED,
        disable_console_logging=True,
    )
    wall = time.perf_counter() - t0
    db_candidates = sorted(out_dir.glob("simulation_*.db")) + sorted(out_dir.glob("*.db"))
    db_path = None
    for candidate in db_candidates:
        if candidate.name.endswith(".db"):
            db_path = candidate
            break
    if db_path is None:
        db_attr = getattr(env, "db_path", None) or getattr(getattr(env, "db", None), "db_path", None)
        if db_attr:
            db_path = Path(db_attr)
    if db_path is None or not Path(db_path).exists():
        listing = [p.name for p in out_dir.rglob("*")]
        raise FileNotFoundError(f"No simulation DB in {out_dir}: {listing}")
    summary = _digest_run(Path(db_path))
    summary["wall_seconds"] = wall
    summary["steps"] = steps
    summary["db_path"] = str(db_path)
    summary["label"] = label
    agent_steps = summary["n_states"]
    summary["agent_steps"] = agent_steps
    summary["ms_per_agent_step"] = (wall * 1000.0 / agent_steps) if agent_steps else None
    return summary


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    run_a = _run("determinism_a", DET_STEPS)
    run_b = _run("determinism_b", DET_STEPS)
    speed = _run("speed", SPEED_STEPS)
    match = run_a["digest"] == run_b["digest"]
    report = {
        "seed": SEED,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "determinism_match": match,
        "run_a": run_a,
        "run_b": run_b,
        "speed": speed,
        "behaviors": {
            "moved": run_a["agents_that_moved"] > 0,
            "ate": run_a["resource_gain_events"] > 0 or run_a["gather_success_reward_positive"] > 0,
            "reproduced": run_a["births_after_start"] > 0 or run_a["reproduce_actions"] > 0,
            "died": run_a["deaths"] > 0 or speed["deaths"] > 0,
        },
    }
    out = ROOT / "raw" / "phase0_report.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not match:
        raise SystemExit("Determinism check failed: digests differ")
    missing = [name for name, ok in report["behaviors"].items() if not ok]
    if missing:
        raise SystemExit(f"Missing behaviors: {missing}")


if __name__ == "__main__":
    main()
