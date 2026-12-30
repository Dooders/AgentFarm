#!/usr/bin/env python3
"""Print every headline number used in RESULTS.md from saved files."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def main() -> None:
    primary = json.loads((RESULTS / "results.json").read_text(encoding="utf-8"))
    recompute = json.loads((RESULTS / "recompute_primary.json").read_text(encoding="utf-8"))
    secondary = json.loads((RESULTS / "secondary.json").read_text(encoding="utf-8"))
    robustness = json.loads((RESULTS / "robustness.json").read_text(encoding="utf-8"))
    audit = json.loads((RESULTS / "audit.json").read_text(encoding="utf-8"))
    phase0 = json.loads((ROOT / "raw" / "phase0" / "phase0_summary.json").read_text(encoding="utf-8"))
    pilot = json.loads((ROOT / "pilot_summary.json").read_text(encoding="utf-8"))
    lines = [
        f"verdict: {primary['verdict']}",
        f"n: {primary['n']}",
        f"mean_local: {primary['mean_local']}",
        f"mean_wide: {primary['mean_wide']}",
        f"local_minus_wide: {primary['local_minus_wide']}",
        f"ci: {primary['ci_low']} to {primary['ci_high']}",
        f"p: {primary['p_value']}",
        f"dz: {primary['cohens_dz']}",
        f"recompute_diff: {recompute['local_minus_wide']}",
        f"shares: {secondary['successful_shares']['local_minus_wide']} [{secondary['successful_shares']['ci_low']}, {secondary['successful_shares']['ci_high']}]",
        f"deaths: {secondary['deaths']['local_minus_wide']} [{secondary['deaths']['ci_low']}, {secondary['deaths']['ci_high']}]",
        f"no_target: {secondary['failed_no_target']['local_minus_wide']} [{secondary['failed_no_target']['ci_low']}, {secondary['failed_no_target']['ci_high']}]",
        f"births: {secondary['births']['local_minus_wide']} [{secondary['births']['ci_low']}, {secondary['births']['ci_high']}]",
        f"loo: {robustness['loo_min']} to {robustness['loo_max']}",
        f"step300: {robustness['census_step_300']['local_minus_wide']} [{robustness['census_step_300']['ci_low']}, {robustness['census_step_300']['ci_high']}]",
        f"audit_cells: {audit['present_cells']}/{audit['planned_cells']}",
        f"main_wall_seconds: {audit['wall_seconds']}",
        f"phase0_core_hours: {phase0['phase0_core_hours']}",
        f"pilot_core_hours: {pilot['pilot_core_hours']}",
        f"ms_per_agent_step: {phase0['ms_per_agent_step']}",
    ]
    text = "\n".join(lines) + "\n"
    (RESULTS / "report_numbers.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

