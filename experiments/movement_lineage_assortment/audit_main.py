#!/usr/bin/env python3
"""Audit main-run completeness, configs, and basic behaviors. Does not print assortment."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from farm.experiments.movement_lineage_assortment.constants import ARMS
from farm.experiments.movement_lineage_assortment.measure import find_db

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw" / "main"
RESULTS = ROOT / "results"


def main() -> None:
    seeds = [int(s) for s in json.loads((ROOT / "main_seeds.json").read_text(encoding="utf-8"))]
    records = json.loads((RESULTS / "main_records.json").read_text(encoding="utf-8"))
    by_key = {(r["arm"], int(r["seed"])): r for r in records}
    missing = []
    problems = []
    digests = []
    for seed in seeds:
        for arm in ARMS:
            key = (arm, seed)
            if key not in by_key:
                missing.append({"arm": arm, "seed": seed})
                continue
            rec = by_key[key]
            if rec.get("saved_max_movement") != ARMS[arm]:
                problems.append({"arm": arm, "seed": seed, "issue": "saved max_movement mismatch"})
            if rec.get("median_successful_move_distance") != float(ARMS[arm]):
                problems.append({"arm": arm, "seed": seed, "issue": "median move distance mismatch"})
            db = find_db(RAW / f"{arm}_seed{seed}")
            conn = sqlite3.connect(db)
            try:
                births = conn.execute("SELECT COUNT(*) FROM agents WHERE birth_time > 0").fetchone()[0]
                deaths = conn.execute("SELECT COUNT(*) FROM agents WHERE death_time IS NOT NULL").fetchone()[0]
                gathers = conn.execute(
                    "SELECT COUNT(*) FROM agent_actions WHERE action_type = 'gather'"
                ).fetchone()[0]
                moved = conn.execute(
                    """
                    SELECT COUNT(DISTINCT agent_id) FROM agent_states s
                    WHERE EXISTS (
                      SELECT 1 FROM agent_states t
                      WHERE t.agent_id = s.agent_id
                        AND (t.position_x != s.position_x OR t.position_y != s.position_y)
                    )
                    """
                ).fetchone()[0]
            finally:
                conn.close()
            if births < 1 or deaths < 1 or gathers < 1 or moved < 1:
                problems.append(
                    {
                        "arm": arm,
                        "seed": seed,
                        "issue": "missing birth, death, gather, or movement",
                        "births": births,
                        "deaths": deaths,
                        "gathers": gathers,
                        "moved": moved,
                    }
                )
            digests.append((arm, seed, rec.get("window_steps_used"), rec.get("successful_moves")))
    # different seeds should not all share one successful-move count
    move_counts = [row[3] for row in digests]
    out = {
        "n_records": len(records),
        "missing": missing,
        "problems": problems,
        "distinct_successful_move_counts": len(set(move_counts)),
        "ok": not missing and not problems and len(set(move_counts)) > 1,
    }
    (RESULTS / "audit.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    if not out["ok"]:
        raise SystemExit("audit failed")


if __name__ == "__main__":
    main()
