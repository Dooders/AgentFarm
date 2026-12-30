"""Read one finished run database and config into the study measures."""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Any


def find_db(run_dir: Path) -> Path:
    matches = sorted(run_dir.glob("simulation_*.db"))
    if not matches:
        raise FileNotFoundError(f"no simulation_*.db in {run_dir}")
    return matches[0]


def load_saved_config(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "config.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_details(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return payload if isinstance(payload, dict) else {}


def measure_run(db_path: Path, run_dir: Path, horizon: int) -> dict[str, Any]:
    saved = load_saved_config(run_dir)
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    census = con.execute(
        "SELECT COUNT(*) FROM agent_states WHERE step_number = ?",
        (horizon,),
    ).fetchone()[0]
    deaths = con.execute(
        "SELECT COUNT(*) FROM agents WHERE death_time IS NOT NULL AND death_time <= ?",
        (horizon,),
    ).fetchone()[0]
    births = con.execute(
        "SELECT COUNT(*) FROM agents WHERE birth_time IS NOT NULL AND birth_time > 0 AND birth_time <= ?",
        (horizon,),
    ).fetchone()[0]
    positions = {
        (int(row["step_number"]), str(row["agent_id"])): (
            float(row["position_x"]),
            float(row["position_y"]),
        )
        for row in con.execute(
            """
            SELECT step_number, agent_id, position_x, position_y
            FROM agent_states
            WHERE step_number <= ?
            """,
            (horizon,),
        )
    }
    share_rows = list(
        con.execute(
            """
            SELECT step_number, agent_id, action_target_id, details
            FROM agent_actions
            WHERE action_type = 'share' AND step_number <= ?
            """,
            (horizon,),
        )
    )
    moved = 0
    first_pos: dict[str, tuple[float, float]] = {}
    last_pos: dict[str, tuple[float, float]] = {}
    for (step, agent_id), pos in positions.items():
        if agent_id not in first_pos:
            first_pos[agent_id] = pos
        last_pos[agent_id] = pos
    for agent_id, start in first_pos.items():
        if last_pos[agent_id] != start:
            moved += 1
    con.close()

    successful = 0
    failed = 0
    failed_no_target = 0
    failed_insufficient = 0
    distances: list[float] = []
    success_beyond_6 = 0
    success_beyond_arm_range = 0
    logged_range_mismatch = 0
    saved_range = float(saved.get("modules.share_range"))
    for row in share_rows:
        details = _parse_details(row["details"])
        target_id = details.get("target_id") or row["action_target_id"]
        if details.get("amount_shared") is not None and target_id:
            successful += 1
            logged_range = details.get("share_range")
            if logged_range is None or abs(float(logged_range) - saved_range) > 1e-9:
                logged_range_mismatch += 1
            donor = positions.get((int(row["step_number"]), str(row["agent_id"])))
            target = positions.get((int(row["step_number"]), str(target_id)))
            if donor is not None and target is not None:
                dist = math.hypot(donor[0] - target[0], donor[1] - target[1])
                distances.append(dist)
                if dist > 6.0:
                    success_beyond_6 += 1
                if dist > saved_range + 1e-6:
                    success_beyond_arm_range += 1
        else:
            failed += 1
            error = str(details.get("error") or "")
            if "share_range" in details or "No valid targets" in error:
                failed_no_target += 1
            if "Insufficient resources" in error or "required_total" in details:
                failed_insufficient += 1

    return {
        "census": int(census),
        "deaths": int(deaths),
        "births": int(births),
        "share_attempts": len(share_rows),
        "successful_shares": successful,
        "failed_shares": failed,
        "failed_no_target": failed_no_target,
        "failed_insufficient": failed_insufficient,
        "success_beyond_6": success_beyond_6,
        "success_beyond_arm_range": success_beyond_arm_range,
        "logged_range_mismatch": logged_range_mismatch,
        "max_success_distance": max(distances) if distances else None,
        "mean_success_distance": (sum(distances) / len(distances)) if distances else None,
        "agents_moved": moved,
        "agents_seen": len(first_pos),
        "saved_share_range": saved_range,
        "saved_gathering_range": saved.get("agent_behavior.gathering_range"),
        "saved_max_population": saved.get("population.max_population"),
        "extinct": int(census) == 0,
        "at_cap": int(census) == int(saved.get("population.max_population") or 0),
    }
