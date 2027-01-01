#!/usr/bin/env python3
"""Print every headline number from saved result files."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def main() -> None:
    results = json.loads((RESULTS / "results.json").read_text(encoding="utf-8"))
    recompute = json.loads((RESULTS / "recompute_primary.json").read_text(encoding="utf-8"))
    secondary = json.loads((RESULTS / "secondary.json").read_text(encoding="utf-8"))
    robustness = json.loads((RESULTS / "robustness.json").read_text(encoding="utf-8"))
    rival = json.loads((RESULTS / "rival_checks.json").read_text(encoding="utf-8"))
    lines = [
        f"verdict: {results['verdict']}",
        f"n: {results['n']}",
        f"mean_slow: {results['mean_slow']}",
        f"mean_fast: {results['mean_fast']}",
        f"mean_diff_slow_minus_fast: {results['mean_diff_slow_minus_fast']}",
        f"ci_low: {results['ci_low']}",
        f"ci_high: {results['ci_high']}",
        f"p_value: {results['p_value']}",
        f"cohens_dz: {results['cohens_dz']}",
        f"display_diff: {results['mean_diff_slow_minus_fast']:.4f}",
        f"display_ci: {results['ci_low']:.4f} to {results['ci_high']:.4f}",
        f"display_diff_headline: {results['mean_diff_slow_minus_fast']:.4f}",
        f"recompute_diff: {recompute['mean_diff_slow_minus_fast']}",
        f"recompute_ci: {recompute['ci_low']} to {recompute['ci_high']}",
        f"census_diff: {secondary['census_window_mean']}",
        f"deaths_diff: {secondary['deaths_window']}",
        f"kin_share_diff: {secondary['kin_share_fraction_window']}",
        f"early_diff: {secondary['assortment_early']}",
        f"early_robustness_verdict: {robustness['early_window_50_99']['verdict']}",
        f"loo_verdicts: {[row['verdict'] for row in robustness['leave_one_out']]}",
        f"n_seeds_slow_higher: {rival['n_seeds_slow_higher']}",
        f"residual_after_census: {rival['residual_mean_after_census']}",
        f"residual_ci: {rival['residual_ci_low']} to {rival['residual_ci_high']}",
    ]
    text = "\n".join(lines) + "\n"
    (RESULTS / "report_numbers.txt").write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
