#!/usr/bin/env python3
"""CLI entrypoint for the intrinsic-evolution ecological threshold experiment.

Sweeps wildlife-ecology driving variables (habitat productivity,
fragmentation, founding population, community mix) while agents evolve
hyperparameter chromosomes in situ. Writes per-cell trajectories and a
matrix summary that ``scripts/analyze_intrinsic_thresholds.py`` can plot.

Example::

    python scripts/run_intrinsic_threshold_experiment.py \\
        --num-steps 200 --seeds 42 7 19 \\
        --output-dir experiments/intrinsic_thresholds
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

_repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from farm.config import SimulationConfig  # noqa: E402
from farm.core.hyperparameter_chromosome import BoundaryMode, MutationMode  # noqa: E402
from farm.runners.intrinsic_threshold_experiment import (  # noqa: E402
    DEFAULT_DRIVER_LEVELS,
    DRIVER_FAMILIES,
    IntrinsicThresholdExperiment,
    IntrinsicThresholdExperimentConfig,
    copy_driver_levels,
)
from farm.runners.replication import (  # noqa: E402
    DEFAULT_EXPERIMENT_SEEDS,
    MIN_RECOMMENDED_REPLICATES,
)
from farm.utils.logging import configure_logging, get_logger  # noqa: E402


def _parse_levels(raw: str) -> tuple[float, ...]:
    values = tuple(float(part.strip()) for part in raw.split(",") if part.strip())
    if not values:
        raise argparse.ArgumentTypeError("driver level list must be non-empty")
    return values


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run an intrinsic-evolution threshold experiment. Agents evolve "
            "in a shared resource world while ecological drivers are swept "
            "across productivity, fragmentation, founding population, and "
            "community mix."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--environment", type=str, default="development")
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--num-steps", type=int, default=200)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_EXPERIMENT_SEEDS),
        help=(
            "Replicate seeds. "
            f"Fewer than {MIN_RECOMMENDED_REPLICATES} seeds emits a "
            "low-replication warning."
        ),
    )
    parser.add_argument(
        "--require-min-replicates",
        action="store_true",
        help=(
            "Fail instead of warning when fewer than "
            f"{MIN_RECOMMENDED_REPLICATES} seeds are configured."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="experiments/intrinsic_thresholds",
    )
    parser.add_argument(
        "--families",
        nargs="+",
        default=list(DRIVER_FAMILIES),
        choices=list(DRIVER_FAMILIES),
    )
    parser.add_argument(
        "--protocols",
        nargs="+",
        default=["sweep", "hysteresis"],
        choices=["sweep", "hysteresis"],
    )
    parser.add_argument(
        "--productivity-levels",
        type=_parse_levels,
        default=DEFAULT_DRIVER_LEVELS["ecological_productivity"],
        help="Comma-separated resource regeneration rates.",
    )
    parser.add_argument(
        "--fragmentation-levels",
        type=_parse_levels,
        default=DEFAULT_DRIVER_LEVELS["habitat_fragmentation"],
        help="Comma-separated fragmentation values in [0, 1].",
    )
    parser.add_argument(
        "--population-levels",
        type=_parse_levels,
        default=DEFAULT_DRIVER_LEVELS["population_mvp"],
        help="Comma-separated founding population sizes.",
    )
    parser.add_argument(
        "--community-levels",
        type=_parse_levels,
        default=DEFAULT_DRIVER_LEVELS["community_mix"],
        help="Comma-separated Control-agent fractions in [0, 1].",
    )
    parser.add_argument("--community-total", type=int, default=18)
    parser.add_argument("--mvp-floor", type=int, default=5)
    parser.add_argument("--allee-census", type=int, default=5)
    parser.add_argument("--habitat-regen-rate", type=float, default=0.16)
    parser.add_argument("--mutation-rate", type=float, default=0.15)
    parser.add_argument("--mutation-scale", type=float, default=0.1)
    parser.add_argument(
        "--mutation-mode",
        type=str,
        default=MutationMode.GAUSSIAN.value,
        choices=[mode.value for mode in MutationMode],
    )
    parser.add_argument(
        "--boundary-mode",
        type=str,
        default=BoundaryMode.REFLECT.value,
        choices=[mode.value for mode in BoundaryMode],
    )
    parser.add_argument("--initial-agent-resource-level", type=float, default=3.0)
    parser.add_argument("--initial-resource-count", type=int, default=8)
    parser.add_argument("--resource-regen-amount", type=int, default=1)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Tiny matrix for a fast end-to-end check (overrides steps/seeds/levels).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the planned cell matrix and exit without simulating.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse cells that already wrote threshold_run_metrics.json.",
    )
    return parser


def _config_from_args(args: argparse.Namespace) -> IntrinsicThresholdExperimentConfig:
    seeds = tuple(int(seed) for seed in args.seeds)
    families = tuple(args.families)
    protocols = tuple(args.protocols)
    num_steps = int(args.num_steps)
    driver_levels = copy_driver_levels(
        {
            "ecological_productivity": args.productivity_levels,
            "habitat_fragmentation": args.fragmentation_levels,
            "population_mvp": args.population_levels,
            "community_mix": args.community_levels,
        }
    )
    community_total = int(args.community_total)
    if args.smoke:
        num_steps = 12
        seeds = (42,)
        families = ("ecological_productivity", "habitat_fragmentation")
        protocols = ("sweep", "hysteresis")
        driver_levels = copy_driver_levels(
            {
                "ecological_productivity": (0.02, 0.16),
                "habitat_fragmentation": (0.0, 1.0),
            }
        )
        community_total = 9
    return IntrinsicThresholdExperimentConfig(
        num_steps=num_steps,
        seeds=seeds,
        require_min_replicates=bool(args.require_min_replicates),
        output_dir=args.output_dir,
        families=families,
        protocols=protocols,
        driver_levels=driver_levels,
        community_total=community_total,
        mvp_floor=int(args.mvp_floor),
        allee_census=int(args.allee_census),
        habitat_regen_rate=float(args.habitat_regen_rate),
        mutation_rate=float(args.mutation_rate),
        mutation_scale=float(args.mutation_scale),
        mutation_mode=MutationMode(args.mutation_mode),
        boundary_mode=BoundaryMode(args.boundary_mode),
        initial_agent_resource_level=float(args.initial_agent_resource_level),
        initial_resource_count=int(args.initial_resource_count),
        resource_regen_amount=int(args.resource_regen_amount),
        resume=bool(args.resume),
    )


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    configure_logging()
    logger = get_logger(__name__)

    config = _config_from_args(args)
    if config.require_min_replicates and len(config.seeds) < MIN_RECOMMENDED_REPLICATES:
        message = (
            f"{len(config.seeds)} seeds is below the recommended minimum of "
            f"{MIN_RECOMMENDED_REPLICATES}."
        )
        logger.error("intrinsic_threshold_cli_failed", error_message=message)
        print(f"Intrinsic-threshold experiment failed: {message}", file=sys.stderr)
        return 1

    base_config = SimulationConfig.from_centralized_config(
        environment=args.environment,
        profile=args.profile,
    )
    experiment = IntrinsicThresholdExperiment(base_config, config)
    cells = experiment.planned_cells()

    if args.dry_run:
        print(json.dumps({"n_cells": len(cells), "cells": cells}, indent=2))
        return 0

    started = time.time()
    try:
        result = experiment.run()
    except ValueError as exc:
        logger.error("intrinsic_threshold_cli_failed", error_message=str(exc))
        print(f"Intrinsic-threshold experiment failed: {exc}", file=sys.stderr)
        return 1
    elapsed = time.time() - started
    logger.info(
        "intrinsic_threshold_cli_finished",
        n_runs=len(result.runs),
        elapsed_seconds=round(elapsed, 2),
        output_dir=config.output_dir,
    )
    print(
        f"Completed {len(result.runs)} threshold cells in {elapsed:.1f}s. "
        f"Summary: {os.path.join(config.output_dir, 'intrinsic_threshold_summary.json')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
