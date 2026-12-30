#!/usr/bin/env python3
"""Read Phase 0 saved outputs and print the numbers used in baseline.md."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "raw" / "phase0_report.json"


def _db_facts(db_path: str) -> dict:
    con = sqlite3.connect(db_path)
    deaths = con.execute("SELECT COUNT(*) FROM agents WHERE death_time IS NOT NULL").fetchone()[0]
    death_span = con.execute(
        "SELECT MIN(death_time), MAX(death_time) FROM agents WHERE death_time IS NOT NULL"
    ).fetchone()
    max_step = con.execute("SELECT MAX(step_number) FROM agent_states").fetchone()[0]
    final_census = con.execute(
        "SELECT COUNT(*) FROM agent_states WHERE step_number = ?", (max_step,)
    ).fetchone()[0]
    shares = con.execute("SELECT COUNT(*) FROM agent_actions WHERE action_type = 'share'").fetchone()[0]
    attacks = con.execute("SELECT COUNT(*) FROM agent_actions WHERE action_type = 'attack'").fetchone()[0]
    communicates = con.execute(
        "SELECT COUNT(*) FROM agent_actions WHERE action_type = 'communicate'"
    ).fetchone()[0]
    con.close()
    return {
        "deaths": deaths,
        "death_span": death_span,
        "max_step": max_step,
        "final_census": final_census,
        "share_rows": shares,
        "attack_rows": attacks,
        "communicate_rows": communicates,
    }


def main() -> None:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    speed = report["speed"]
    facts = _db_facts(speed["db_path"])
    summary = {
        "determinism_match": report["determinism_match"],
        "digest": report["run_a"]["digest"],
        "run_a_moved": report["run_a"]["agents_that_moved"],
        "run_a_resource_gain_events": report["run_a"]["resource_gain_events"],
        "run_a_births_after_start": report["run_a"]["births_after_start"],
        "run_a_deaths": report["run_a"]["deaths"],
        "speed_wall_seconds": speed["wall_seconds"],
        "speed_agent_steps": speed["agent_steps"],
        "speed_ms_per_agent_step": speed["ms_per_agent_step"],
        "speed_deaths": facts["deaths"],
        "speed_death_span": facts["death_span"],
        "speed_final_census": facts["final_census"],
        "speed_share_rows": facts["share_rows"],
        "speed_attack_rows": facts["attack_rows"],
        "speed_communicate_rows": facts["communicate_rows"],
        "det_a_wall_seconds": report["run_a"]["wall_seconds"],
        "det_b_wall_seconds": report["run_b"]["wall_seconds"],
    }
    out = ROOT / "raw" / "phase0_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
