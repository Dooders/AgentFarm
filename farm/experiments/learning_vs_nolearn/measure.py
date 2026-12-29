"""Read the pre-registered measures from a finished run database."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


def find_db(run_dir: Path) -> Path:
    candidates = sorted(run_dir.glob("simulation_*.db"))
    if not candidates:
        raise FileNotFoundError(f"no simulation DB in {run_dir}")
    return candidates[0]


def measure_run(db_path: Path, horizon: int) -> dict[str, Any]:
    con = sqlite3.connect(db_path)
    census = con.execute(
        "SELECT COUNT(*) FROM agent_states WHERE step_number = ?",
        (horizon,),
    ).fetchone()[0]
    deaths = con.execute(
        "SELECT COUNT(*) FROM agents WHERE death_time IS NOT NULL AND death_time <= ?",
        (horizon,),
    ).fetchone()[0]
    births = con.execute(
        "SELECT COUNT(*) FROM agents WHERE birth_time > 0 AND birth_time <= ?",
        (horizon,),
    ).fetchone()[0]
    action_rows = con.execute(
        """
        SELECT action_type, COUNT(*)
        FROM agent_actions
        WHERE step_number <= ?
        GROUP BY action_type
        """,
        (horizon,),
    ).fetchall()
    moved = con.execute(
        """
        SELECT COUNT(*) FROM (
            SELECT agent_id
            FROM agent_states
            GROUP BY agent_id
            HAVING MIN(position_x) != MAX(position_x) OR MIN(position_y) != MAX(position_y)
        )
        """
    ).fetchone()[0]
    ate = con.execute(
        """
        SELECT COUNT(*) FROM (
            SELECT agent_id, resource_level,
                   LAG(resource_level) OVER (PARTITION BY agent_id ORDER BY step_number) AS prev
            FROM agent_states
        )
        WHERE prev IS NOT NULL AND resource_level > prev
        """
    ).fetchone()[0]
    max_census = con.execute(
        """
        SELECT MAX(n) FROM (
            SELECT step_number, COUNT(*) AS n
            FROM agent_states
            GROUP BY step_number
        )
        """
    ).fetchone()[0]
    saved_config = {}
    config_path = db_path.parent / "config.json"
    if config_path.exists():
        saved_config = json.loads(config_path.read_text(encoding="utf-8"))
    con.close()
    counts = {name: int(n) for name, n in action_rows}
    total_actions = sum(counts.values())
    gather = counts.get("gather", 0)
    return {
        "late_census": int(census),
        "deaths": int(deaths),
        "births": int(births),
        "agents_that_moved": int(moved),
        "resource_gain_events": int(ate),
        "max_census": int(max_census or 0),
        "action_counts": counts,
        "total_actions": total_actions,
        "gather_share": (gather / total_actions) if total_actions else None,
        "saved_seed": saved_config.get("seed"),
        "saved_max_population": saved_config.get("population.max_population", saved_config.get("max_population")),
        "saved_gathering_range": saved_config.get("agent_behavior.gathering_range"),
        "saved_use_in_memory_db": saved_config.get("database.use_in_memory_db"),
    }
