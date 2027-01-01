#!/usr/bin/env python3
"""Independent recompute of the primary contrast from raw databases.

This script does not import the study measure module. It re-reads positions
and genome ids, rebuilds founding lineages, and recomputes excess assortment.
"""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path

from farm.stats import paired_ttest

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw" / "main"
RESULTS = ROOT / "results"


def find_db(directory: Path) -> Path:
    dbs = sorted(directory.glob("simulation_*.db"))
    if not dbs:
        raise FileNotFoundError(directory)
    return dbs[0]


def founders(conn: sqlite3.Connection) -> dict[str, str]:
    rows = conn.execute("SELECT agent_id, genome_id FROM agents").fetchall()
    genome = {str(agent_id): str(genome_id) for agent_id, genome_id in rows}
    memo: dict[str, str] = {}

    def walk(agent_id: str) -> str:
        if agent_id in memo:
            return memo[agent_id]
        gid = genome.get(agent_id, "")
        if gid.startswith("::") or ":" not in gid:
            memo[agent_id] = agent_id
            return agent_id
        parent = gid.rsplit(":", 1)[0]
        memo[agent_id] = walk(parent) if parent in genome else parent
        return memo[agent_id]

    return {agent_id: walk(agent_id) for agent_id in genome}


def step_assortment(points: list[tuple[str, float, float]], lineage: dict[str, str]) -> float | None:
    n = len(points)
    if n < 3:
        return None
    counts: dict[str, int] = {}
    for agent_id, _x, _y in points:
        key = lineage[agent_id]
        counts[key] = counts.get(key, 0) + 1
    k = min(4, n - 1)
    obs = 0.0
    exp = 0.0
    for i, (agent_id, x, y) in enumerate(points):
        key = lineage[agent_id]
        ranked = []
        for j, (other_id, ox, oy) in enumerate(points):
            if i == j:
                continue
            ranked.append((math.hypot(x - ox, y - oy), other_id))
        ranked.sort()
        same = 0
        for _d, other_id in ranked[:k]:
            if lineage[other_id] == key:
                same += 1
        obs += same / k
        exp += (counts[key] - 1) / (n - 1)
    return obs / n - exp / n


def assortment_late(db_path: Path) -> float:
    conn = sqlite3.connect(db_path)
    try:
        lineage = founders(conn)
        rows = conn.execute(
            """
            SELECT step_number, agent_id, position_x, position_y
            FROM agent_states
            WHERE step_number BETWEEN 300 AND 399
            """
        ).fetchall()
    finally:
        conn.close()
    by_step: dict[int, list[tuple[str, float, float]]] = {}
    for step, agent_id, x, y in rows:
        by_step.setdefault(int(step), []).append((str(agent_id), float(x), float(y)))
    values = []
    for step in range(300, 400):
        value = step_assortment(by_step.get(step, []), lineage)
        if value is not None:
            values.append(value)
    if len(values) != 100:
        raise RuntimeError(f"{db_path} has {len(values)} usable window steps")
    return float(sum(values) / len(values))


def main() -> None:
    seeds = json.loads((ROOT / "main_seeds.json").read_text(encoding="utf-8"))
    slow = []
    fast = []
    per_seed = []
    for seed in seeds:
        seed = int(seed)
        s = assortment_late(find_db(RAW / f"slow_seed{seed}"))
        f = assortment_late(find_db(RAW / f"fast_seed{seed}"))
        slow.append(s)
        fast.append(f)
        per_seed.append({"seed": seed, "slow": s, "fast": f, "diff": s - f})
    test = paired_ttest(slow, fast)
    out = {
        "n": int(test.n_a),
        "mean_slow": float(test.mean_a),
        "mean_fast": float(test.mean_b),
        "mean_diff_slow_minus_fast": float(test.mean_diff),
        "ci_low": float(test.ci_low),
        "ci_high": float(test.ci_high),
        "p_value": float(test.pvalue),
        "per_seed": per_seed,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "recompute_primary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in out if k != "per_seed"}, indent=2))


if __name__ == "__main__":
    main()
