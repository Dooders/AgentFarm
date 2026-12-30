#!/usr/bin/env python3
"""Print the rounded numbers used in RESULTS.md and the devlog."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = json.loads((ROOT / "results" / "results.json").read_text(encoding="utf-8"))
ROBUST = json.loads((ROOT / "results" / "robustness.json").read_text(encoding="utf-8"))
AUDIT = json.loads((ROOT / "results" / "audit.json").read_text(encoding="utf-8"))
PILOT = json.loads((ROOT / "pilot_summary.json").read_text(encoding="utf-8"))
PHASE0 = json.loads((ROOT / "phase0" / "phase0_summary.json").read_text(encoding="utf-8"))
FAKE = json.loads((ROOT / "fake_data_check.json").read_text(encoding="utf-8"))


def r(x: float, n: int = 2) -> str:
    return f"{x:.{n}f}"


def main() -> None:
    p = RESULTS["primary"]
    s = RESULTS["secondary"]
    lines = [
        f"verdict={p['verdict']}",
        f"n={p['n']}",
        f"mean_learning={r(p['mean_learning'])}",
        f"mean_no_learning={r(p['mean_no_learning'])}",
        f"mean_diff={r(p['mean_diff'])}",
        f"ci_low={r(p['ci_low'])}",
        f"ci_high={r(p['ci_high'])}",
        f"pvalue={p['pvalue']:.4f}",
        f"cohens_dz={r(p['cohens_dz'])}",
        f"deaths_diff={r(s['deaths_learning_minus_no_learning']['mean_diff'])}",
        f"deaths_ci=[{r(s['deaths_learning_minus_no_learning']['ci_low'])}, {r(s['deaths_learning_minus_no_learning']['ci_high'])}]",
        f"gather_diff={r(s['gather_share_learning_minus_no_learning']['mean_diff'], 3)}",
        f"gather_ci=[{r(s['gather_share_learning_minus_no_learning']['ci_low'], 3)}, {r(s['gather_share_learning_minus_no_learning']['ci_high'], 3)}]",
        f"floor_diff={r(s['no_learning_minus_random']['mean_diff'])}",
        f"floor_ci=[{r(s['no_learning_minus_random']['ci_low'])}, {r(s['no_learning_minus_random']['ci_high'])}]",
        f"loso_min={r(ROBUST['loso_min_mean_diff'])}",
        f"loso_max={r(ROBUST['loso_max_mean_diff'])}",
        f"step300_diff={r(ROBUST['census_step_300']['mean_diff'])}",
        f"step300_ci=[{r(ROBUST['census_step_300']['ci_low'])}, {r(ROBUST['census_step_300']['ci_high'])}]",
        f"main_wall_h={AUDIT['main_wall_seconds']/3600:.2f}",
        f"pilot_wall_h={PILOT['pilot_wall_seconds']/3600:.2f}",
        f"repro_match={AUDIT['repro_match']}",
        f"phase0_ms={r(PHASE0['speed_ms_per_agent_step'])}",
        f"fake_detect={FAKE['supported_when_effect_present']}",
        f"fake_alarm={FAKE['directional_alarm_when_null']}",
        f"wrong_way_seeds={[seed for seed, diff in zip(RESULTS['seeds'], p['seed_diff'], strict=True) if diff < 0]}",
    ]
    text = "\n".join(lines) + "\n"
    (ROOT / "results" / "report_numbers.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
