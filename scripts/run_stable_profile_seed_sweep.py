#!/usr/bin/env python3
"""Seed sweep for stable resource profiles (conservative / balanced / buffered).

Runs the IntrinsicEvolutionExperiment across multiple seeds per sub-profile
to bracket the speciation-trajectory direction and learning_rate shift
established in the single-seed stable-profile comparison.

The sub-profile overrides applied on top of the ``stable`` preset are
defined once in :data:`farm.runners.intrinsic_evolution_experiment.STABLE_SUB_PROFILES`.

Outputs
-------
Per-run artifacts are written to::

    {output_dir}/stable_{profile}/seed_{seed}/

A machine-readable manifest covering all completed runs is written to::

    {output_dir}/sweep_manifest.json

After the sweep, run ``scripts/analyze_stable_profile_seed_sweep.py
--sweep-dir {output_dir}`` to aggregate results into summary stats and
comparison plots.

Example
-------
::

    # 4 seeds, all three profiles
    python scripts/run_stable_profile_seed_sweep.py \\
        --seeds 42 7 19 101 \\
        --output-dir experiments/stable_profile_sweep

    # Single profile, 8 seeds
    python scripts/run_stable_profile_seed_sweep.py \\
        --profiles conservative \\
        --seeds 42 7 19 101 137 256 512 999 \\
        --output-dir experiments/stable_profile_sweep

    # Print the planned matrix without running anything
    python scripts/run_stable_profile_seed_sweep.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Long learning-positive runs train many tiny per-agent DQNs. Pin BLAS/OpenMP
# pools before numpy/torch import (same fix as measure_transferable_signal.py).
for _thread_var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_thread_var, "1")

_repo_root = Path(__file__).resolve().parent.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from farm.config import SimulationConfig  # noqa: E402
from farm.core.hyperparameter_chromosome import (  # noqa: E402
    BoundaryMode,
    CrossoverMode,
    MutationMode,
)
from farm.core.initial_diversity import InitialDiversityConfig, SeedingMode  # noqa: E402
from scripts._learning_positive_regime import (  # noqa: E402
    maybe_apply_learning_positive_population,
)
from scripts._warmstart_cli import (  # noqa: E402
    add_warmstart_tuning_arguments,
    warmstart_tuning_kwargs,
)
from farm.runners.intrinsic_evolution_experiment import (  # noqa: E402
    STABLE_SUB_PROFILES,
    InitialConditionsConfig,
    IntrinsicEvolutionExperiment,
    IntrinsicEvolutionExperimentConfig,
    IntrinsicEvolutionPolicy,
    SpeciationConfig,
)
from farm.runners.intrinsic_evolution_checkpoint import has_resumable_checkpoint  # noqa: E402
from farm.utils.logging import configure_logging, get_logger  # noqa: E402

DEFAULT_SEEDS: List[int] = [42, 7, 19, 101, 137, 256]
DEFAULT_PROFILES: List[str] = ["conservative", "balanced", "buffered"]

CROSSOVER_MODES: List[str] = [m.value for m in CrossoverMode]
COPARENT_STRATEGIES: List[str] = [
    "nearest_alive_same_type",
    "random_alive_same_type",
]
INHERITANCE_MODES: List[str] = ["baldwinian", "lamarckian", "p2", "p3", "p4"]


def _configure_torch_threads() -> None:
    """Pin Torch thread counts to 1 for tiny-network DQN training."""
    try:
        import torch

        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            # Best-effort tuning: this can fail when Torch's thread pools are
            # already initialized; keep default inter-op threads in that case.
            pass
    except ImportError:
        # Torch is optional in some environments; if unavailable, skip thread pinning.
        return


def _read_completed_steps(run_dir: Path) -> Optional[int]:
    """Return ``num_steps_completed`` from metadata, or ``None`` if absent/invalid."""
    meta_path = run_dir / "intrinsic_evolution_metadata.json"
    if not meta_path.is_file():
        return None
    try:
        with meta_path.open(encoding="utf-8") as fh:
            meta = json.load(fh)
        completed = meta.get("num_steps_completed")
        if completed is None:
            return None
        return int(completed)
    except (json.JSONDecodeError, OSError, TypeError, ValueError):
        return None


def _prepare_run_dir_for_resume(run_dir: Path, num_steps: int, resume: bool) -> None:
    """Drop partial artifacts from interrupted runs so ``--resume`` can restart cleanly.

    Incomplete dirs that contain a valid mid-run checkpoint are kept so the
    intrinsic-evolution runner can continue from the last durable step.
    """
    if not resume or not run_dir.is_dir():
        return
    completed = _read_completed_steps(run_dir)
    if completed is not None and completed >= num_steps:
        return
    if has_resumable_checkpoint(str(run_dir), num_steps):
        print(
            f"  Keeping incomplete run dir {run_dir} for checkpoint resume "
            f"(completed={completed}, target={num_steps})",
            file=sys.stderr,
        )
        return
    # Never wipe a dir that still has checkpoint files: even if the meta fails
    # the resumable check, deleting is worse than a failed load + clean retry.
    checkpoint_meta = run_dir / "intrinsic_evolution_checkpoint.json"
    checkpoint_payload = run_dir / "intrinsic_evolution_checkpoint.pkl"
    if checkpoint_meta.is_file() or checkpoint_payload.is_file():
        print(
            f"  Keeping incomplete run dir {run_dir} "
            f"(checkpoint present but not auto-resumable; completed={completed})",
            file=sys.stderr,
        )
        return
    if any(run_dir.iterdir()):
        print(
            f"  Removing incomplete run dir {run_dir} "
            f"(completed={completed}, target={num_steps})",
            file=sys.stderr,
        )
        shutil.rmtree(run_dir)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Seed sweep for stable resource profiles.\n\n"
            "Runs IntrinsicEvolutionExperiment for each (profile, seed) pair "
            "and writes per-run artifacts under {output_dir}/stable_{profile}/seed_{seed}/."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--environment", type=str, default="development")
    parser.add_argument(
        "--profile",
        type=str,
        default=None,
        choices=["benchmark", "simulation", "research"],
        help="Optional centralized config profile (grid size, max_population, etc.).",
    )
    parser.add_argument(
        "--profiles",
        nargs="+",
        default=DEFAULT_PROFILES,
        choices=list(STABLE_SUB_PROFILES),
        metavar="PROFILE",
        help="Sub-profiles to run (conservative, balanced, buffered).",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=DEFAULT_SEEDS,
        metavar="SEED",
        help="Seeds to sweep over.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="experiments/stable_profile_sweep",
        help="Base directory for all run artifacts.",
    )
    parser.add_argument("--num-steps", type=int, default=1000)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--snapshot-interval", type=int, default=50)
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=None,
        help=(
            "Mid-run checkpoint cadence in steps (default: same as "
            "--snapshot-interval). Use a small value on Spot VMs."
        ),
    )
    parser.add_argument(
        "--population",
        type=int,
        default=None,
        help=(
            "When set, override to an independent-only learning-positive "
            "population of this size (0 system/control agents). Requires "
            "--max-population or defaults to population * 4."
        ),
    )
    parser.add_argument(
        "--max-population",
        type=int,
        default=None,
        help="Population cap when --population is set (default: population * 4).",
    )
    parser.add_argument("--mutation-rate", type=float, default=0.15)
    parser.add_argument("--mutation-scale", type=float, default=0.10)
    parser.add_argument("--selection-pressure", type=str, default="low")
    parser.add_argument(
        "--inheritance-mode",
        type=str,
        default="baldwinian",
        choices=INHERITANCE_MODES,
        help=(
            "Policy inheritance mode for offspring. "
            "'baldwinian' (default): cold-start. "
            "'lamarckian' (P1): weights only. "
            "'p2': weights + plasticity damping. "
            "'p3': weights + optimizer state + replay slice. "
            "'p4': gated/blended transfer."
        ),
    )
    add_warmstart_tuning_arguments(parser)
    parser.add_argument("--initial-diversity-mutation-rate", type=float, default=1.0)
    parser.add_argument("--initial-diversity-mutation-scale", type=float, default=0.25)
    parser.add_argument(
        "--log-level",
        type=str,
        default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Abort the entire sweep on the first run failure.",
    )
    parser.add_argument(
        "--disk-database",
        action="store_true",
        help=(
            "Use disk-backed SQLite instead of :memory: for each run (recommended for long "
            "horizons). Writes simulation_<id>.db under each seed output directory."
        ),
    )
    parser.add_argument(
        "--crossover-enabled",
        action="store_true",
        help=(
            "Enable in-situ chromosome crossover during reproduction. When set, each "
            "reproduction picks a co-parent and runs the configured crossover operator "
            "before mutation. When unset (default), reproduction inherits the parent's "
            "chromosome unchanged (modulo mutation)."
        ),
    )
    parser.add_argument(
        "--crossover-mode",
        type=str,
        default="uniform",
        choices=CROSSOVER_MODES,
        help="Crossover operator (only used when --crossover-enabled is set).",
    )
    parser.add_argument(
        "--blend-alpha",
        type=float,
        default=0.5,
        help="BLX-alpha for blend crossover (only used when --crossover-mode=blend).",
    )
    parser.add_argument(
        "--num-crossover-points",
        type=int,
        default=2,
        help=(
            "Number of pivots for multi-point crossover "
            "(only used when --crossover-mode=multi_point)."
        ),
    )
    parser.add_argument(
        "--coparent-strategy",
        type=str,
        default="nearest_alive_same_type",
        choices=COPARENT_STRATEGIES,
        help="How to pick the co-parent when crossover is enabled.",
    )
    parser.add_argument(
        "--coparent-max-radius",
        type=float,
        default=None,
        help="Spatial cap on the co-parent search (None = unbounded).",
    )
    parser.add_argument(
        "--allow-cross-type-pollination",
        action="store_true",
        help=(
            "Allow co-parents of any agent_type. When unset (default), only "
            "same-type agents are eligible."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Skip per-(profile, seed) runs whose output directory already contains "
            "a completed metadata file with num_steps_completed >= --num-steps. "
            "Incomplete dirs with a mid-run checkpoint are kept and continued; "
            "other incomplete dirs are removed and restarted."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the planned (profile, seed) matrix and resolved overrides, then exit.",
    )
    return parser


def _build_run(profile: str, seed: int, args: argparse.Namespace, run_dir: Path) -> IntrinsicEvolutionExperiment:
    """Construct (but do not execute) a single (profile, seed) experiment."""
    overrides = STABLE_SUB_PROFILES[profile]

    base_config = SimulationConfig.from_centralized_config(
        environment=args.environment,
        profile=getattr(args, "profile", None),
    )
    maybe_apply_learning_positive_population(
        base_config,
        getattr(args, "population", None),
        getattr(args, "max_population", None),
    )
    if getattr(args, "disk_database", False):
        base_config.database.use_in_memory_db = False
        base_config.database.persist_db_on_completion = True

    base_config.initial_diversity = InitialDiversityConfig(
        mode=SeedingMode.INDEPENDENT_MUTATION,
        mutation_rate=args.initial_diversity_mutation_rate,
        mutation_scale=args.initial_diversity_mutation_scale,
        mutation_mode=MutationMode.GAUSSIAN,
        boundary_mode=BoundaryMode.REFLECT,
        seed=seed,
        fixed_genes=tuple(getattr(args, "fixed_genes", ())),
    )

    policy = IntrinsicEvolutionPolicy(
        enabled=True,
        mutation_rate=args.mutation_rate,
        mutation_scale=args.mutation_scale,
        mutation_mode=MutationMode.GAUSSIAN,
        boundary_mode=BoundaryMode.REFLECT,
        crossover_enabled=bool(getattr(args, "crossover_enabled", False)),
        crossover_mode=CrossoverMode(getattr(args, "crossover_mode", "uniform")),
        blend_alpha=float(getattr(args, "blend_alpha", 0.5)),
        num_crossover_points=int(getattr(args, "num_crossover_points", 2)),
        coparent_strategy=getattr(args, "coparent_strategy", "nearest_alive_same_type"),
        coparent_max_radius=getattr(args, "coparent_max_radius", None),
        allow_cross_type_pollination=bool(
            getattr(args, "allow_cross_type_pollination", False)
        ),
        selection_pressure=args.selection_pressure,
        inheritance_mode=str(getattr(args, "inheritance_mode", "baldwinian")),
        **warmstart_tuning_kwargs(args),
        seed=seed,
    )

    initial_conditions = InitialConditionsConfig(
        profile="stable",
        warmup_steps=args.warmup_steps,
        **overrides,
    )

    speciation = SpeciationConfig(
        enabled=True,
        algorithm="gmm",
        max_k=4,
        seed=seed,
        scaler="none",
    )

    exp_config = IntrinsicEvolutionExperimentConfig(
        num_steps=args.num_steps,
        snapshot_interval=args.snapshot_interval,
        checkpoint_interval=getattr(args, "checkpoint_interval", None),
        install_default_initial_diversity=True,
        initial_conditions=initial_conditions,
        policy=policy,
        speciation=speciation,
        output_dir=str(run_dir),
        seed=seed,
        resume=bool(getattr(args, "resume", False)),
    )
    return IntrinsicEvolutionExperiment(base_config, exp_config)


def _maybe_resume_skip(
    run_dir: Path,
    args: argparse.Namespace,
    record: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """If ``args.resume`` and prior metadata shows a full run, return a completed record.

    Otherwise return ``None`` so the caller should execute the simulation.
    """
    if not getattr(args, "resume", False):
        return None
    completed = _read_completed_steps(run_dir)
    if completed is None:
        return None
    if completed < int(args.num_steps):
        return None
    try:
        with (run_dir / "intrinsic_evolution_metadata.json").open(encoding="utf-8") as fh:
            meta = json.load(fh)
        record.update(
            status="skipped_done",
            elapsed_seconds=0.0,
            num_steps_completed=int(completed),
            final_population=meta.get("final_population"),
            error=None,
        )
        return record
    except (json.JSONDecodeError, OSError, TypeError, ValueError):
        return None


def _run_one(
    profile: str,
    seed: int,
    args: argparse.Namespace,
    output_dir: Path,
    logger: Any,
) -> Tuple[bool, Dict[str, Any]]:
    """Execute a single (profile, seed) experiment and return its manifest record."""
    run_dir = output_dir / f"stable_{profile}" / f"seed_{seed}"

    record: Dict[str, Any] = {
        "profile": profile,
        "seed": seed,
        "run_dir": str(run_dir),
        "status": "pending",
        "elapsed_seconds": None,
        "num_steps_completed": None,
        "final_population": None,
        "error": None,
    }

    skipped = _maybe_resume_skip(run_dir, args, record)
    if skipped is not None:
        logger.info(
            "seed_sweep_run_skipped_resume",
            profile=profile,
            seed=seed,
            run_dir=str(run_dir),
            num_steps_completed=record.get("num_steps_completed"),
        )
        return True, record

    _prepare_run_dir_for_resume(run_dir, args.num_steps, getattr(args, "resume", False))
    run_dir.mkdir(parents=True, exist_ok=True)

    logger.info("seed_sweep_run_start", profile=profile, seed=seed, run_dir=str(run_dir))

    try:
        experiment = _build_run(profile, seed, args, run_dir)
        t0 = time.time()
        result = experiment.run()
        elapsed = time.time() - t0
        record.update(
            status="ok",
            elapsed_seconds=round(elapsed, 3),
            num_steps_completed=result.num_steps_completed,
            final_population=result.final_population,
        )
        logger.info(
            "seed_sweep_run_ok",
            profile=profile,
            seed=seed,
            elapsed=round(elapsed, 1),
            steps=result.num_steps_completed,
            population=result.final_population,
        )
        return True, record
    except Exception as exc:
        record.update(status="error", error=str(exc))
        logger.error("seed_sweep_run_failed", profile=profile, seed=seed, error=str(exc))
        traceback.print_exc(file=sys.stderr)
        return False, record


def _crossover_settings_dict(args: argparse.Namespace) -> Dict[str, Any]:
    """Snapshot of the resolved crossover-related CLI args for the manifest."""
    return {
        "crossover_enabled": bool(getattr(args, "crossover_enabled", False)),
        "crossover_mode": str(getattr(args, "crossover_mode", "uniform")),
        "blend_alpha": float(getattr(args, "blend_alpha", 0.5)),
        "num_crossover_points": int(getattr(args, "num_crossover_points", 2)),
        "coparent_strategy": str(
            getattr(args, "coparent_strategy", "nearest_alive_same_type")
        ),
        "coparent_max_radius": getattr(args, "coparent_max_radius", None),
        "allow_cross_type_pollination": bool(
            getattr(args, "allow_cross_type_pollination", False)
        ),
    }


def _inheritance_settings_dict(args: argparse.Namespace) -> Dict[str, Any]:
    """Snapshot of inheritance mode related args for the manifest."""
    return {
        "inheritance_mode": str(getattr(args, "inheritance_mode", "baldwinian")),
        **warmstart_tuning_kwargs(args),
    }


def _print_dry_run_plan(args: argparse.Namespace, output_dir: Path) -> None:
    print("Stable-profile seed sweep — DRY RUN")
    print(f"  output_dir : {output_dir}")
    print(f"  profiles   : {args.profiles}")
    print(f"  seeds      : {args.seeds}")
    print(f"  num_steps  : {args.num_steps} (warmup {args.warmup_steps}, "
          f"snapshot/{args.snapshot_interval})")
    if getattr(args, "population", None) is not None:
        cap = args.max_population if args.max_population is not None else args.population * 4
        print(f"  population : {args.population} independent-only (max {cap})")
    print(f"  disk_db    : {getattr(args, 'disk_database', False)}")
    print(f"  inheritance: {_inheritance_settings_dict(args)}")
    print(f"  crossover  : {_crossover_settings_dict(args)}")
    print(f"  total runs : {len(args.profiles) * len(args.seeds)}")
    print()
    print("Resolved sub-profile overrides:")
    for profile in args.profiles:
        overrides = STABLE_SUB_PROFILES[profile]
        print(f"  stable_{profile}: {overrides}")


def _load_existing_manifest_runs(manifest_path: Path) -> List[Dict[str, Any]]:
    """Return prior ``runs`` entries from an existing sweep manifest, if any."""
    if not manifest_path.is_file():
        return []
    try:
        with manifest_path.open(encoding="utf-8") as fh:
            existing = json.load(fh)
        runs = existing.get("runs", [])
        if isinstance(runs, list):
            return runs
    except (json.JSONDecodeError, OSError, TypeError) as exc:
        # Best-effort manifest reuse: if unreadable/invalid, continue with a fresh run list.
        print(
            f"Warning: unable to load existing sweep manifest at {manifest_path}: {exc}",
            file=sys.stderr,
        )
    return []


def _merge_sweep_records(
    existing_runs: List[Dict[str, Any]],
    new_records: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Merge per-run records keyed by (profile, seed), preferring newer entries."""
    by_key: Dict[Tuple[Any, Any], Dict[str, Any]] = {}
    for record in existing_runs:
        by_key[(record.get("profile"), record.get("seed"))] = record
    for record in new_records:
        by_key[(record.get("profile"), record.get("seed"))] = record
    return sorted(
        by_key.values(),
        key=lambda record: (str(record.get("profile")), int(record.get("seed", 0))),
    )


def _execute_sweep(
    args: argparse.Namespace, output_dir: Path, logger: Any
) -> Tuple[List[Dict[str, Any]], int, int]:
    """Run every (profile, seed) pair, honoring --fail-fast.

    Returns (records, n_ok, n_fail).  Extracted from main() so the
    abort-on-failure flow can be tested without replicating it inline.
    """
    sweep_records: List[Dict[str, Any]] = []
    n_ok = 0
    n_fail = 0
    for profile in args.profiles:
        for seed in args.seeds:
            success, record = _run_one(profile, seed, args, output_dir, logger)
            sweep_records.append(record)
            if success:
                n_ok += 1
                continue
            n_fail += 1
            if args.fail_fast:
                print("Aborting sweep (--fail-fast).", file=sys.stderr)
                return sweep_records, n_ok, n_fail
    return sweep_records, n_ok, n_fail


def main() -> int:
    args = _build_parser().parse_args()
    output_dir = Path(args.output_dir)

    if args.dry_run:
        _print_dry_run_plan(args, output_dir)
        return 0

    _configure_torch_threads()
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(
        environment=args.environment,
        log_dir="logs",
        log_level=args.log_level,
        disable_console=False,
    )
    logger = get_logger(__name__)

    total = len(args.profiles) * len(args.seeds)
    print(
        f"Stable-profile seed sweep: {len(args.profiles)} profile(s) × "
        f"{len(args.seeds)} seed(s) = {total} run(s)"
    )
    print(f"  profiles : {args.profiles}")
    print(f"  seeds    : {args.seeds}")
    print(f"  output   : {output_dir}")

    sweep_records, n_ok, n_fail = _execute_sweep(args, output_dir, logger)

    manifest_path = output_dir / "sweep_manifest.json"
    merged_runs = _merge_sweep_records(
        _load_existing_manifest_runs(manifest_path),
        sweep_records,
    )
    merged_seeds = sorted(
        {int(record["seed"]) for record in merged_runs if record.get("seed") is not None}
    )
    merged_n_ok = sum(
        1 for record in merged_runs if record.get("status") in ("ok", "skipped_done")
    )
    merged_n_fail = sum(1 for record in merged_runs if record.get("status") == "error")

    manifest = {
        "sweep_type": "stable_profile_seed_sweep",
        "environment": args.environment,
        "profile": args.profile,
        "profiles": args.profiles,
        "seeds": merged_seeds,
        "disk_database": getattr(args, "disk_database", False),
        "num_steps": args.num_steps,
        "warmup_steps": args.warmup_steps,
        "snapshot_interval": args.snapshot_interval,
        "population": getattr(args, "population", None),
        "max_population": getattr(args, "max_population", None),
        "mutation_rate": args.mutation_rate,
        "mutation_scale": args.mutation_scale,
        "selection_pressure": args.selection_pressure,
        "inheritance": _inheritance_settings_dict(args),
        "crossover": _crossover_settings_dict(args),
        "sub_profile_overrides": {p: STABLE_SUB_PROFILES[p] for p in args.profiles},
        "runs": merged_runs,
        "n_ok": merged_n_ok,
        "n_fail": merged_n_fail,
    }
    with manifest_path.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, default=str)

    print(f"\nSweep complete: {n_ok}/{total} runs succeeded.")
    print(f"Manifest: {manifest_path}")
    if n_fail:
        print(f"  {n_fail} run(s) failed — see manifest for details.")
    print(
        f"\nNext step: python scripts/analyze_stable_profile_seed_sweep.py "
        f"--sweep-dir {output_dir}"
    )
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
