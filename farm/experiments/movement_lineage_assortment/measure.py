"""Measure founding-lineage spatial assortment from a finished run database."""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import Any

from farm.experiments.movement_lineage_assortment.constants import (
    EARLY_WINDOW_END,
    EARLY_WINDOW_START,
    K_NEIGHBORS,
    MIN_LIVING,
    WINDOW_END,
    WINDOW_START,
)


def find_db(directory: Path) -> Path:
    dbs = sorted(directory.glob("simulation_*.db"))
    if not dbs:
        raise FileNotFoundError(f"no simulation_*.db in {directory}")
    return dbs[0]


def founding_lineage_map(agents: list[tuple[str, str]]) -> dict[str, str]:
    """Map each agent_id to its generation-0 ancestor agent_id."""
    genome_of = {agent_id: genome_id for agent_id, genome_id in agents}
    founder_of_genome: dict[str, str] = {}
    for agent_id, genome_id in agents:
        if genome_id.startswith("::"):
            founder_of_genome[genome_id] = agent_id

    cache: dict[str, str] = {}

    def resolve(agent_id: str) -> str:
        if agent_id in cache:
            return cache[agent_id]
        genome_id = genome_of.get(agent_id)
        if genome_id is None:
            cache[agent_id] = agent_id
            return agent_id
        if genome_id.startswith("::"):
            cache[agent_id] = agent_id
            return agent_id
        parent_id = genome_id.rsplit(":", 1)[0]
        if parent_id not in genome_of:
            cache[agent_id] = parent_id
            return parent_id
        founder = resolve(parent_id)
        cache[agent_id] = founder
        return founder

    return {agent_id: resolve(agent_id) for agent_id, _genome in agents}


def excess_assortment_at_step(
    positions: list[tuple[str, float, float]],
    lineage_of: dict[str, str],
    *,
    k: int = K_NEIGHBORS,
    min_living: int = MIN_LIVING,
) -> float | None:
    n = len(positions)
    if n < min_living:
        return None
    lineage_counts: dict[str, int] = {}
    for agent_id, _x, _y in positions:
        lineage = lineage_of[agent_id]
        lineage_counts[lineage] = lineage_counts.get(lineage, 0) + 1
    k_use = min(k, n - 1)
    observed: list[float] = []
    chance: list[float] = []
    for i, (agent_id, x, y) in enumerate(positions):
        lineage = lineage_of[agent_id]
        dists: list[tuple[float, str]] = []
        for j, (other_id, ox, oy) in enumerate(positions):
            if i == j:
                continue
            dist = math.hypot(x - ox, y - oy)
            dists.append((dist, other_id))
        dists.sort(key=lambda item: (item[0], item[1]))
        neighbours = dists[:k_use]
        same = sum(1 for _d, other_id in neighbours if lineage_of[other_id] == lineage)
        observed.append(same / k_use)
        chance.append((lineage_counts[lineage] - 1) / (n - 1))
    return float(sum(observed) / n - sum(chance) / n)


def _window_mean(step_values: dict[int, float | None], start: int, end: int) -> float | None:
    vals = [step_values[s] for s in range(start, end + 1) if step_values.get(s) is not None]
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def measure_run(db_path: Path, output_dir: Path, horizon: int) -> dict[str, Any]:
    conn = sqlite3.connect(db_path)
    try:
        agents = conn.execute("SELECT agent_id, genome_id FROM agents").fetchall()
        lineage_of = founding_lineage_map([(str(a), str(g)) for a, g in agents])
        states = conn.execute(
            """
            SELECT step_number, agent_id, position_x, position_y
            FROM agent_states
            WHERE step_number BETWEEN ? AND ?
            ORDER BY step_number, agent_id
            """,
            (EARLY_WINDOW_START, WINDOW_END),
        ).fetchall()
        census_rows = conn.execute(
            """
            SELECT step_number, COUNT(*)
            FROM agent_states
            WHERE step_number BETWEEN ? AND ?
            GROUP BY step_number
            """,
            (WINDOW_START, WINDOW_END),
        ).fetchall()
        deaths_window = conn.execute(
            """
            SELECT COUNT(*) FROM agents
            WHERE death_time IS NOT NULL AND death_time BETWEEN ? AND ?
            """,
            (WINDOW_START, WINDOW_END),
        ).fetchone()[0]
        move_rows = conn.execute(
            """
            SELECT details FROM agent_actions
            WHERE action_type = 'move' AND details IS NOT NULL
            """
        ).fetchall()
        share_rows = conn.execute(
            """
            SELECT agent_id, action_target_id, details
            FROM agent_actions
            WHERE action_type = 'share'
              AND step_number BETWEEN ? AND ?
            """,
            (WINDOW_START, WINDOW_END),
        ).fetchall()
        births = conn.execute("SELECT COUNT(*) FROM agents WHERE birth_time > 0").fetchone()[0]
        deaths = conn.execute("SELECT COUNT(*) FROM agents WHERE death_time IS NOT NULL").fetchone()[0]
        moved = conn.execute(
            """
            SELECT COUNT(*) FROM agent_actions
            WHERE action_type = 'move'
            """
        ).fetchone()[0]
    finally:
        conn.close()

    by_step: dict[int, list[tuple[str, float, float]]] = {}
    for step, agent_id, x, y in states:
        by_step.setdefault(int(step), []).append((str(agent_id), float(x), float(y)))

    assortment_by_step: dict[int, float | None] = {}
    for step, positions in by_step.items():
        assortment_by_step[step] = excess_assortment_at_step(positions, lineage_of)

    move_distances: list[float] = []
    successful_moves = 0
    for (details,) in move_rows:
        try:
            payload = json.loads(details)
        except json.JSONDecodeError:
            continue
        if payload.get("position_changed") is True:
            successful_moves += 1
            if "distance" in payload:
                move_distances.append(float(payload["distance"]))

    kin_shares = 0
    successful_shares = 0
    for donor_id, target_id, details in share_rows:
        parsed: dict[str, Any] = {}
        if details:
            try:
                parsed = json.loads(details)
            except json.JSONDecodeError:
                parsed = {}
        target = target_id or parsed.get("target_id")
        if not target:
            continue
        successful_shares += 1
        if lineage_of.get(str(donor_id)) == lineage_of.get(str(target)):
            kin_shares += 1

    config_path = output_dir / "config.json"
    saved_max_movement = None
    if config_path.exists():
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        saved_max_movement = saved.get("agent_behavior.max_movement", saved.get("max_movement"))

    census_vals = [int(c) for _s, c in census_rows]
    return {
        "assortment_late": _window_mean(assortment_by_step, WINDOW_START, WINDOW_END),
        "assortment_early": _window_mean(assortment_by_step, EARLY_WINDOW_START, EARLY_WINDOW_END),
        "window_steps_used": sum(
            1 for s in range(WINDOW_START, WINDOW_END + 1) if assortment_by_step.get(s) is not None
        ),
        "census_window_mean": float(sum(census_vals) / len(census_vals)) if census_vals else None,
        "deaths_window": int(deaths_window),
        "births": int(births),
        "deaths": int(deaths),
        "move_actions": int(moved),
        "successful_moves": successful_moves,
        "median_successful_move_distance": (
            float(sorted(move_distances)[len(move_distances) // 2]) if move_distances else None
        ),
        "successful_shares_window": successful_shares,
        "kin_share_fraction_window": (
            float(kin_shares / successful_shares) if successful_shares else None
        ),
        "saved_max_movement": saved_max_movement,
        "horizon": horizon,
        "n_founding_lineages": len(set(lineage_of.values())),
    }
