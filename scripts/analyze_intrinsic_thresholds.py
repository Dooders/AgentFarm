#!/usr/bin/env python3
"""Analyze an intrinsic-evolution threshold experiment from disk.

Reads ``intrinsic_threshold_summary.json`` written by
``scripts/run_intrinsic_threshold_experiment.py`` and emits:

- ``threshold_persistence.png`` — persistence probability vs driver
- ``threshold_population.png`` — mean final population vs driver
- ``threshold_trajectories.png`` — mean population through time
- ``threshold_resources.png`` — mean resource stock through time
- ``threshold_hysteresis.png`` — healthy, degraded, and restore trajectories
- ``threshold_early_warning.png`` — rolling variance and lag-1 autocorrelation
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

from farm.analysis.intrinsic_thresholds import (  # noqa: E402
    aggregate_family_sweep,
    mean_trajectory,
    rolling_early_warning,
)


def _load_summary(sweep_dir: Path) -> Dict[str, Any]:
    path = sweep_dir / "intrinsic_threshold_summary.json"
    if not path.exists():
        raise FileNotFoundError(f"missing summary: {path}")
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _driver_token(driver_value: float) -> str:
    return f"{float(driver_value):.4g}".replace(".", "p")


def _trajectory_path(sweep_dir: Path, row: Dict[str, Any]) -> Path | None:
    output_dir = row.get("output_dir")
    if output_dir:
        candidate = Path(str(output_dir)) / "threshold_trajectory.jsonl"
        if candidate.exists():
            return candidate
    family = row.get("family")
    protocol = row.get("protocol")
    phase = row.get("phase")
    seed = row.get("seed")
    driver = row.get("driver_value")
    if None in (family, protocol, phase, seed, driver):
        return None
    return (
        sweep_dir
        / str(family)
        / str(protocol)
        / str(phase)
        / f"driver_{_driver_token(float(driver))}"
        / f"seed_{int(seed)}"
        / "threshold_trajectory.jsonl"
    )


def _hydrate_runs(sweep_dir: Path, runs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Attach population and resource series from per-cell trajectories."""
    hydrated: List[Dict[str, Any]] = []
    for row in runs:
        item = dict(row)
        if item.get("population_series"):
            hydrated.append(item)
            continue
        path = _trajectory_path(sweep_dir, item)
        populations: List[int] = []
        resources: List[float] = []
        if path is not None and path.exists():
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    record = json.loads(line)
                    populations.append(int(record.get("n_alive", 0)))
                    if record.get("total_resources") is not None:
                        resources.append(float(record["total_resources"]))
        item["population_series"] = populations
        if resources:
            item["resource_series"] = resources
        hydrated.append(item)
    return hydrated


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


def _series_by_driver(
    runs: List[Dict[str, Any]],
    family: str,
    *,
    protocol: str = "sweep",
    phase: str | None = None,
    field: str = "population_series",
) -> Dict[float, List[List[float]]]:
    grouped: Dict[float, List[List[float]]] = {}
    for row in runs:
        if row.get("family") != family or row.get("protocol") != protocol:
            continue
        if phase is not None and row.get("phase") != phase:
            continue
        series = row.get(field) or []
        if not series:
            continue
        grouped.setdefault(float(row["driver_value"]), []).append(
            [float(v) for v in series]
        )
    return grouped


def _plot_sweep_trajectories(runs: List[Dict[str, Any]], output_dir: Path) -> List[str]:
    families = sorted({str(row.get("family")) for row in runs if row.get("protocol") == "sweep"})
    if not families:
        return []
    written: List[str] = []
    fig, axes = plt.subplots(1, len(families), figsize=(4.4 * len(families), 3.8), squeeze=False)
    for index, family in enumerate(families):
        ax = axes[0][index]
        grouped = _series_by_driver(runs, family)
        for driver in sorted(grouped):
            mean = mean_trajectory(grouped[driver])
            ax.plot(range(len(mean)), mean, label=f"{driver:g}")
        ax.set_title(family.replace("_", " "))
        ax.set_xlabel("step")
        ax.set_ylabel("mean population")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    path = output_dir / "threshold_trajectories.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    written.append(str(path))

    resource_families = [
        family
        for family in families
        if any(
            row.get("resource_series")
            for row in runs
            if row.get("family") == family and row.get("protocol") == "sweep"
        )
    ]
    if resource_families:
        fig, axes = plt.subplots(
            1, len(resource_families), figsize=(4.4 * len(resource_families), 3.8), squeeze=False
        )
        for index, family in enumerate(resource_families):
            ax = axes[0][index]
            grouped = _series_by_driver(runs, family, field="resource_series")
            for driver in sorted(grouped):
                mean = mean_trajectory(grouped[driver])
                ax.plot(range(len(mean)), mean, label=f"{driver:g}")
            ax.set_title(family.replace("_", " "))
            ax.set_xlabel("step")
            ax.set_ylabel("mean resources")
            ax.legend(fontsize=7, loc="best")
        fig.tight_layout()
        resource_path = output_dir / "threshold_resources.png"
        fig.savefig(resource_path, dpi=120)
        plt.close(fig)
        written.append(str(resource_path))
    return written


def _plot_hysteresis_trajectories(runs: List[Dict[str, Any]], output_dir: Path) -> List[str]:
    families = sorted(
        {
            str(row.get("family"))
            for row in runs
            if row.get("protocol") == "hysteresis"
        }
    )
    if not families:
        return []
    fig, axes = plt.subplots(1, len(families), figsize=(4.6 * len(families), 3.8), squeeze=False)
    phases = (
        ("healthy_control", "#1F4E79"),
        ("degraded_control", "#B8580E"),
        ("restore", "#2E7D32"),
    )
    for index, family in enumerate(families):
        ax = axes[0][index]
        for phase, color in phases:
            series_list = []
            for row in runs:
                if (
                    row.get("family") == family
                    and row.get("protocol") == "hysteresis"
                    and row.get("phase") == phase
                ):
                    series = row.get("population_series") or []
                    if series:
                        series_list.append([float(v) for v in series])
            mean = mean_trajectory(series_list)
            if mean:
                ax.plot(range(len(mean)), mean, color=color, label=phase.replace("_", " "))
        horizon = max((len(row.get("population_series") or []) for row in runs), default=0)
        if horizon >= 3:
            ax.axvline(horizon / 3.0, color="#888888", linestyle=":", linewidth=1)
            ax.axvline(2.0 * horizon / 3.0, color="#888888", linestyle=":", linewidth=1)
        ax.set_title(family.replace("_", " "))
        ax.set_xlabel("step")
        ax.set_ylabel("mean population")
        ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    path = output_dir / "threshold_hysteresis.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return [str(path)]


def _plot_early_warning(runs: List[Dict[str, Any]], output_dir: Path) -> List[str]:
    rows = [
        row
        for row in runs
        if row.get("family") == "ecological_productivity" and row.get("protocol") == "sweep"
    ]
    if not rows:
        return []
    grouped: Dict[float, List[List[int]]] = {}
    for row in rows:
        series = row.get("population_series") or []
        if series:
            grouped.setdefault(float(row["driver_value"]), []).append([int(v) for v in series])
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), squeeze=False)
    for driver in sorted(grouped):
        variance_series = []
        lag_series = []
        for series in grouped[driver]:
            rolled = rolling_early_warning(series, window=20)
            variance_series.append(rolled["variance"])
            lag_series.append(rolled["lag1_autocorrelation"])
        variance = mean_trajectory(variance_series)
        lag1 = mean_trajectory(lag_series)
        axes[0][0].plot(range(len(variance)), variance, label=f"{driver:g}")
        axes[0][1].plot(range(len(lag1)), lag1, label=f"{driver:g}")
    axes[0][0].set_title("productivity variance")
    axes[0][1].set_title("productivity lag-1 autocorrelation")
    for ax in axes[0]:
        ax.set_xlabel("step")
        ax.legend(fontsize=7, loc="best")
    axes[0][0].set_ylabel("rolling variance")
    axes[0][1].set_ylabel("rolling lag-1")
    fig.tight_layout()
    path = output_dir / "threshold_early_warning.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return [str(path)]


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
    runs = _hydrate_runs(sweep_dir, list(summary.get("runs") or []))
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
    figures.extend(_plot_sweep_trajectories(runs, sweep_dir))
    figures.extend(_plot_hysteresis_trajectories(runs, sweep_dir))
    figures.extend(_plot_early_warning(runs, sweep_dir))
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
