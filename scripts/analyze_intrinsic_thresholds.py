#!/usr/bin/env python3
"""Analyze an intrinsic-evolution threshold experiment from disk.

Reads ``intrinsic_threshold_summary.json`` written by
``scripts/run_intrinsic_threshold_experiment.py`` and emits:

- ``threshold_persistence.png`` — persistence probability vs driver
- ``threshold_population.png`` — mean final population vs driver
- ``threshold_analysis.json`` — machine-readable rollup
- ``threshold_analysis.md`` — short human-readable report
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_repo_root = Path(__file__).resolve().parent.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from farm.analysis.intrinsic_thresholds import aggregate_family_sweep  # noqa: E402


def _load_summary(sweep_dir: Path) -> Dict[str, Any]:
    path = sweep_dir / "intrinsic_threshold_summary.json"
    if not path.exists():
        raise FileNotFoundError(f"missing summary: {path}")
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _plot_family_curves(
    family_summaries: Dict[str, Any],
    output_dir: Path,
) -> List[str]:
    written: List[str] = []
    families = list(family_summaries)
    if not families:
        return written

    fig, axes = plt.subplots(1, len(families), figsize=(4.2 * len(families), 3.6), squeeze=False)
    for index, family in enumerate(families):
        ax = axes[0][index]
        levels = family_summaries[family].get("levels") or []
        xs = [row["driver_value"] for row in levels]
        ys = [row["persistence_probability"] for row in levels]
        ax.plot(xs, ys, marker="o", color="#1F4E79")
        threshold = (family_summaries[family].get("threshold") or {}).get(
            "driver_at_threshold"
        )
        if threshold is not None:
            ax.axvline(threshold, color="#B8580E", linestyle="--", label="threshold")
            ax.legend()
        ax.set_ylim(-0.05, 1.05)
        ax.set_title(family.replace("_", " "))
        ax.set_xlabel("driver")
        ax.set_ylabel("persistence probability")
    fig.tight_layout()
    persistence_path = output_dir / "threshold_persistence.png"
    fig.savefig(persistence_path, dpi=120)
    plt.close(fig)
    written.append(str(persistence_path))

    fig, axes = plt.subplots(1, len(families), figsize=(4.2 * len(families), 3.6), squeeze=False)
    for index, family in enumerate(families):
        ax = axes[0][index]
        levels = family_summaries[family].get("levels") or []
        xs = [row["driver_value"] for row in levels]
        ys = [row["mean_final_population"] for row in levels]
        ax.plot(xs, ys, marker="o", color="#2E7D32")
        ax.set_title(family.replace("_", " "))
        ax.set_xlabel("driver")
        ax.set_ylabel("mean final population")
    fig.tight_layout()
    population_path = output_dir / "threshold_population.png"
    fig.savefig(population_path, dpi=120)
    plt.close(fig)
    written.append(str(population_path))
    return written


def _write_markdown(summary: Dict[str, Any], analysis: Dict[str, Any], path: Path) -> None:
    lines = [
        "# Intrinsic threshold analysis",
        "",
        f"Runs summarized: {summary.get('n_runs', 0)}",
        "",
        "## Sweep thresholds",
        "",
    ]
    for family, family_summary in (analysis.get("family_summaries") or {}).items():
        threshold = family_summary.get("threshold") or {}
        driver = threshold.get("driver_at_threshold")
        rule = threshold.get("crossing_rule")
        notes = threshold.get("notes") or ""
        lines.append(f"### {family}")
        lines.append("")
        if driver is None:
            lines.append(f"No persistence crossing detected ({rule}). {notes}")
        else:
            lines.append(
                f"Estimated threshold at driver `{driver}` via `{rule}`. {notes}"
            )
        lines.append("")
        lines.append(
            "| driver | persistence | collapse | mean final population | extinction | diversity | isolation |"
        )
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for row in family_summary.get("levels") or []:
            collapse = float(row.get("collapse_probability") or 0.0)
            diversity = float(row.get("mean_type_diversity") or 0.0)
            isolation = float(row.get("mean_isolation_index") or 0.0)
            lines.append(
                f"| {row['driver_value']} | {row['persistence_probability']:.2f} | "
                f"{collapse:.2f} | {row['mean_final_population']:.2f} | "
                f"{row['extinction_probability']:.2f} | {diversity:.2f} | {isolation:.2f} |"
            )
        lines.append("")

    hysteresis = analysis.get("hysteresis") or {}
    if hysteresis:
        lines.append("## Hysteresis")
        lines.append("")
        for family, block in hysteresis.items():
            lines.append(f"### {family}")
            lines.append("")
            lines.append(
                f"- Healthy mean final population: {block['mean_healthy_final_population']:.2f}"
            )
            lines.append(
                f"- Degraded mean final population: {block['mean_degraded_final_population']:.2f}"
            )
            lines.append(
                f"- Restored mean final population: {block['mean_restored_final_population']:.2f}"
            )
            lines.append(f"- Recovery fraction: {block['recovery_fraction']:.2f}")
            lines.append(f"- Irreversible under the 50% rule: {block['irreversible']}")
            lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analyze intrinsic-evolution threshold experiment artifacts."
    )
    parser.add_argument(
        "--sweep-dir",
        type=str,
        default="experiments/intrinsic_thresholds",
    )
    args = parser.parse_args(argv)
    sweep_dir = Path(args.sweep_dir)
    summary = _load_summary(sweep_dir)

    family_summaries = dict(summary.get("family_summaries") or {})
    # Recompute from per-run rows when present so analysis stays reproducible
    # even if an older summary omitted a family block.
    runs = summary.get("runs") or []
    if runs:
        families = sorted({row.get("family") for row in runs if row.get("family")})
        for family in families:
            sweep_rows = [
                row
                for row in runs
                if row.get("family") == family and row.get("protocol") == "sweep"
            ]
            if sweep_rows:
                family_summaries[family] = aggregate_family_sweep(
                    family, sweep_rows
                ).to_dict()

    analysis = {
        "family_summaries": family_summaries,
        "hysteresis": summary.get("hysteresis") or {},
        "n_runs": summary.get("n_runs", len(runs)),
        "article": summary.get("article"),
    }
    figures = _plot_family_curves(family_summaries, sweep_dir)
    analysis["figures"] = figures

    json_path = sweep_dir / "threshold_analysis.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(analysis, handle, indent=2)
    _write_markdown(summary, analysis, sweep_dir / "threshold_analysis.md")
    print(f"Wrote {json_path}")
    for figure in figures:
        print(f"Wrote {figure}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
