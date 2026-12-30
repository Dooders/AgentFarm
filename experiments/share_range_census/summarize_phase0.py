#!/usr/bin/env python3
"""Print Phase 0 numbers from the saved instrument report."""

from __future__ import annotations

import json
from pathlib import Path

REPORT = Path(__file__).resolve().parent / "raw" / "phase0" / "phase0_report.json"


def main() -> None:
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    det_a = report["det_a"]
    det_b = report["det_b"]
    speed = report["speed"]
    summary = {
        "engine_commit": report["engine_commit"],
        "pythonhashseed": report["pythonhashseed"],
        "determinism_match": report["determinism_match"],
        "digest": det_a["digest"],
        "digest_b": det_b["digest"],
        "det_wall_a": det_a["wall_seconds"],
        "det_wall_b": det_b["wall_seconds"],
        "det_moved": det_a["n_moved"],
        "det_agents": det_a["n_agents"],
        "det_resource_gain_events": det_a["resource_gain_events"],
        "det_gather_positive": det_a["gather_positive_reward"],
        "det_gather_rows": det_a["gather_rows"],
        "det_births_after_start": det_a["births_after_start"],
        "det_deaths": det_a["n_deaths"],
        "speed_wall_seconds": speed["wall_seconds"],
        "speed_agent_states": speed["agent_states"],
        "speed_deaths": speed["n_deaths"],
        "speed_first_death_step": speed["first_death_step"],
        "speed_last_death_step": speed["last_death_step"],
        "speed_census_last": speed["census_last"],
        "speed_moved": speed["n_moved"],
        "speed_agents": speed["n_agents"],
        "speed_births_after_start": speed["births_after_start"],
        "ms_per_agent_step": report["ms_per_agent_step"],
        "phase0_wall_seconds": report["phase0_wall_seconds"],
        "phase0_core_hours": report["phase0_wall_seconds"] / 3600.0,
        "action_counts_speed": speed["action_counts"],
    }
    out = Path(__file__).resolve().parent / "raw" / "phase0" / "phase0_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
