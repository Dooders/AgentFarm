#!/usr/bin/env python3
"""Run the inheritance ladder: grow colonies, then test newborns in them or score them whole.

Protocol: docs/research/experiments/intrinsic_evolution/inheritance_dose_ladder.md

1. Grow colonies in both worlds. Every birth starts cold, and each colony keeps a
   checkpoint of its last step::

    PYTHONHASHSEED=0 python scripts/run_inheritance_ladder.py colonies \\
        --output-dir experiments/inheritance_dose_ladder/colonies --seeds 1 2 3

2. Check that food by age 50 tracks offspring by age 300::

    python scripts/run_inheritance_ladder.py food-check \\
        --colonies experiments/inheritance_dose_ladder/colonies

3. Restore each colony once per start and follow one newborn. ``--repeats`` does
   this several times with different luck::

    PYTHONHASHSEED=0 python scripts/run_inheritance_ladder.py newborns \\
        --colonies experiments/inheritance_dose_ladder/colonies \\
        --output-dir experiments/inheritance_dose_ladder/newborns --seeds 1 2 3 --repeats 10

4. After the pilot, check that Stage 1 is worth running. After Stage 1, run the
   protocol's tests::

    python scripts/run_inheritance_ladder.py pilot-check \\
        --newborns experiments/inheritance_dose_ladder/newborns
    python scripts/run_inheritance_ladder.py analyze \\
        --newborns experiments/inheritance_dose_ladder/newborns --output results.json

``newborns`` writes one file per seed and skips runs that are already in it, so it
can be stopped and restarted, and different seeds can run side by side. Raising
``--repeats`` later adds only the new ones.

Stage 2 compares whole colonies that grew under four birth rules. Give each rule its own
directory, score the finished colonies, then check the trial or run the tests::

    PYTHONHASHSEED=0 python scripts/run_inheritance_ladder.py colonies --births mixed \\
        --output-dir experiments/stage_2/colonies/mixed --seeds 7 8 9 10 \\
        --num-steps 4000 --max-population 96 --no-checkpoint
    python scripts/run_inheritance_ladder.py score \\
        --colonies experiments/stage_2/colonies --output-dir experiments/stage_2/scores
    python scripts/run_inheritance_ladder.py trial-check --scores experiments/stage_2/scores
    python scripts/run_inheritance_ladder.py analyze-colonies --scores MAIN --trial TRIAL
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# Pin the math libraries before numpy and torch start their thread pools: these
# runs train many tiny networks, which are fastest on one thread.
for _thread_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thread_var, "1")

_repo_root = Path(__file__).resolve().parent.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from scipy.stats import spearmanr  # noqa: E402

from farm.runners.inheritance_ladder import (  # noqa: E402
    BIRTH_RULES,
    COLONY_FILENAME,
    DONOR_ROLES,
    LADDER_WORLDS,
    NEWBORN_STARTS,
    ColonySettings,
    append_record,
    colony_status,
    read_records,
    record_key,
    run_donor_colony,
    run_newborn,
)
from farm.runners.inheritance_ladder_analysis import (  # noqa: E402
    STAGE_1_SEEDS,
    analyze,
    format_report,
    pilot_report,
)
from farm.runners.inheritance_ladder_colonies import score_colony  # noqa: E402
from farm.runners.inheritance_ladder_colonies_analysis import (  # noqa: E402
    analyze_colonies,
    check_trial,
    format_colonies_report,
)
from scripts.analyze_early_life_fitness import _find_db, food_offspring_pairs  # noqa: E402

FOOD_CHECK_THRESHOLD = 0.3


def colony_dir(root: str | Path, world: str, seed: int) -> Path:
    return Path(root) / world / f"seed_{seed}"


def run_colonies(args: argparse.Namespace) -> int:
    unfinished = 0
    for world in args.worlds:
        for seed in args.seeds:
            target = colony_dir(args.output_dir, world, seed)
            if args.dry_run:
                print(f"colony {target}")
                continue
            status = colony_status(target)
            grown = None if status == "missing" else ColonySettings.read(target)
            grown_with = args.births if grown is None else grown.births
            if grown_with != args.births:
                print(f"{target} has --births {grown_with}. Use another --output-dir for this rule.", file=sys.stderr)
                unfinished += 1
                continue
            if grown is not None and (grown.num_steps, grown.max_population) != (args.num_steps, args.max_population):
                print(
                    f"{target} grew for {grown.num_steps} steps with cap {grown.max_population}. "
                    "Use another --output-dir for these settings.",
                    file=sys.stderr,
                )
                unfinished += 1
                continue
            if status in ("ready", "died_out", "control"):
                print(f"done already ({status}): {target}")
                continue
            if status == "unfinished":
                if not args.restart_unfinished:
                    print(f"unfinished: {target} (pass --restart-unfinished to delete and rerun it)", file=sys.stderr)
                    unfinished += 1
                    continue
                shutil.rmtree(target)
            settings = ColonySettings(
                world=world,
                seed=seed,
                num_steps=args.num_steps,
                founders=args.founders,
                max_population=args.max_population,
                newborn_epsilon=args.newborn_epsilon,
                environment=args.environment,
                control_arm=args.control_arm,
                births=args.births,
            )
            result = run_donor_colony(settings, target, keep_checkpoint=args.keep_checkpoint)
            print(f"{target}: {result.final_population} agents after {result.num_steps_completed} steps")
            # A finished world and its agents point at each other, so only a collection frees them.
            gc.collect()
    return 1 if unfinished else 0


def plan_newborns(args: argparse.Namespace) -> list[dict[str, Any]]:
    """List every newborn run: each donor, born at home and in each other world.

    A seed's repeats are finished one at a time, so a stopped run leaves whole ones.
    """
    return [
        {
            "host_world": host_world,
            "host_seed": seed,
            "donor_world": donor_world,
            "donor_seed": seed,
            "donor_role": donor_role,
            "start": start,
            "repeat": repeat,
            "steps": args.long_steps if start in args.long_starts else args.steps,
        }
        for seed in args.seeds
        for repeat in range(args.repeats)
        for donor_world in args.worlds
        for host_world in args.worlds
        for donor_role in args.donors
        for start in args.starts
    ]


def run_newborns(args: argparse.Namespace) -> int:
    plan = plan_newborns(args)
    if args.dry_run:
        for item in plan:
            print(" ".join(f"{name}={value}" for name, value in item.items()))
        print(f"{len(plan)} newborn runs")
        return 0
    skipped: dict[Path, str] = {}
    for item in plan:
        host = colony_dir(args.colonies, item["host_world"], item["host_seed"])
        donor = colony_dir(args.colonies, item["donor_world"], item["donor_seed"])
        unusable = {path: status for path in (host, donor) if (status := colony_status(path)) != "ready"}
        if unusable:
            skipped.update(unusable)
            continue
        epsilon = args.newborn_epsilon
        if epsilon is None:
            epsilon = ColonySettings.read(host).newborn_epsilon
        output = Path(args.output_dir) / f"seed_{item['host_seed']}.jsonl"
        if record_key({**item, "newborn_epsilon": epsilon}) in {record_key(row) for row in read_records(output)}:
            continue
        record = run_newborn(
            host,
            donor,
            item["donor_role"],
            item["start"],
            steps=item["steps"],
            newborn_epsilon=epsilon,
            repeat=item["repeat"],
        )
        append_record(output, record)
        gc.collect()  # Free this run's world before the next one is loaded.
        print(
            f"{output.name}: {item['donor_world']} parent in {item['host_world']}, "
            f"{item['start']}, repeat {item['repeat']}",
            flush=True,
        )
    for path, status in sorted(skipped.items()):
        print(f"skipped every newborn that needs {path}: {status}", file=sys.stderr)
    # A colony that died out is a result. One that is missing or unfinished is not.
    return 0 if set(skipped.values()) <= {"died_out"} else 1


def food_check(args: argparse.Namespace) -> int:
    """Print how well early food ranks newborns by their later offspring."""
    correlations = []
    colonies = Path(args.colonies).glob(f"*/seed_*/{COLONY_FILENAME}")
    for database in sorted({_find_db(path.parent) for path in colonies} - {None}):
        pairs = food_offspring_pairs(database, food_age=args.food_age, offspring_age=args.offspring_age)
        food, offspring = zip(*pairs) if pairs else ((), ())
        # A rank correlation needs both columns to vary.
        varies = len(set(food)) > 1 and len(set(offspring)) > 1
        rho = float(spearmanr(food, offspring).statistic) if varies else math.nan
        if not math.isnan(rho):
            correlations.append(rho)
        print(f"{database.parent}: rank correlation {rho:.2f} over {len(pairs)} newborns")
    if not correlations:
        print("No colony had enough newborns to check.")
        return 1
    mean = sum(correlations) / len(correlations)
    verdict = "passes" if mean >= args.threshold else "fails"
    print(f"Average {mean:.2f} over {len(correlations)} colonies: {verdict} the {args.threshold} bar.")
    return 0 if mean >= args.threshold else 1


def _all_records(newborns: str | Path) -> list[dict[str, Any]]:
    return [row for path in sorted(Path(newborns).glob("seed_*.jsonl")) for row in read_records(path)]


def pilot_check(args: argparse.Namespace) -> int:
    """Print whether a full dose shows enough against none for Stage 1 to be worth running."""
    verdict, report = pilot_report(_all_records(args.newborns), args.newborn_epsilon, args.stage_1_seeds)
    print(report)
    return 0 if verdict == "passes" else 1


def run_analysis(args: argparse.Namespace) -> int:
    """Print the protocol's tests, and save them with every seed's numbers."""
    records = _all_records(args.newborns)
    if not records:
        print(f"No newborn records in {args.newborns}.", file=sys.stderr)
        return 1
    result = analyze(records, args.newborn_epsilon)
    print(format_report(result))
    if args.output:
        _save_json(result, args.output)
    return 0


def _save_json(result: dict[str, Any], path: str | Path) -> None:
    # JSON has no NaN, so a missing number is saved as null.
    clean = json.loads(json.dumps(result), parse_constant=lambda _: None)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(clean, indent=2) + "\n", encoding="utf-8")


def score_colonies(args: argparse.Namespace) -> int:
    """Save one small record for each finished colony under a directory."""
    folders = sorted(path.parent for path in Path(args.colonies).rglob(COLONY_FILENAME))
    if not folders:
        print(f"No colonies in {args.colonies}.", file=sys.stderr)
        return 1
    failed = 0
    for folder in folders:
        try:
            record = score_colony(folder)
        except ValueError as error:
            print(f"not scored: {folder}: {error}", file=sys.stderr)
            failed += 1
            continue
        target = Path(args.output_dir) / f"{record['births']}_{record['world']}_seed_{record['seed']}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        # Written under another name first, so a file with this name is always complete.
        partial = target.with_suffix(".tmp")
        partial.write_text(json.dumps(record), encoding="utf-8")
        partial.replace(target)
        print(f"{target.name}: {len(record['newborns'])} newborns", flush=True)
    return 1 if failed else 0


def _scores(folder: str | Path) -> list[dict[str, Any]]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(Path(folder).glob("*_seed_*.json"))]


def trial_check(args: argparse.Namespace) -> int:
    """Print whether the Stage 2 trial passes the protocol's checks."""
    passed, report = check_trial(_scores(args.scores))
    print(report)
    return 0 if passed else 1


def run_colony_analysis(args: argparse.Namespace) -> int:
    """Print the Stage 2 tests, and save them with every seed's numbers."""
    records = _scores(args.scores)
    trial = _scores(args.trial) if args.trial else None
    if not records or trial == []:
        print(f"No scored colonies in {args.trial if records else args.scores}.", file=sys.stderr)
        return 1
    result = analyze_colonies(records, trial)
    print(format_colonies_report(result))
    if args.output:
        _save_json(result, args.output)
    return 0


def _at_least_one(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _add_matrix_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--worlds", nargs="+", default=list(LADDER_WORLDS), choices=list(LADDER_WORLDS))
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--dry-run", action="store_true", help="List the runs without starting them.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    colonies = commands.add_parser("colonies", help="Grow colonies.")
    _add_matrix_arguments(colonies)
    colonies.add_argument("--output-dir", required=True)
    colonies.add_argument(
        "--births",
        default="cold",
        choices=list(BIRTH_RULES),
        help="What every newborn gets: a new network, a coin flip between that and the parent's network, "
        "the parent's network, or the one its parent was born with. Newborns are only tested in cold colonies.",
    )
    colonies.add_argument("--num-steps", type=int, default=3000)
    colonies.add_argument("--founders", type=int, default=24)
    colonies.add_argument("--max-population", type=int, default=48)
    colonies.add_argument("--newborn-epsilon", type=float, default=0.2)
    colonies.add_argument("--environment", default="development")
    colonies.add_argument(
        "--control-arm",
        choices=["random", "no_learning"],
        help="Replace every agent's policy with a control. Use a separate --output-dir: these take no newborns.",
    )
    colonies.add_argument(
        "--restart-unfinished", action="store_true", help="Delete and rerun colonies stopped before they ended."
    )
    colonies.add_argument(
        "--no-checkpoint",
        dest="keep_checkpoint",
        action="store_false",
        help="Save memory and disk space. The colony can be scored, but takes no newborns.",
    )
    colonies.set_defaults(run=run_colonies)

    newborns = commands.add_parser("newborns", help="Test newborns in finished colonies.")
    _add_matrix_arguments(newborns)
    newborns.add_argument("--colonies", required=True, help="--output-dir of the colonies command.")
    newborns.add_argument("--output-dir", required=True)
    newborns.add_argument("--donors", nargs="+", default=list(DONOR_ROLES), choices=list(DONOR_ROLES))
    newborns.add_argument("--starts", nargs="+", default=list(NEWBORN_STARTS), choices=list(NEWBORN_STARTS))
    newborns.add_argument(
        "--repeats", type=_at_least_one, default=1, help="Times to run each newborn, with different luck each time."
    )
    newborns.add_argument("--steps", type=int, default=100)
    newborns.add_argument("--long-steps", type=int, default=300, help="Steps for the --long-starts.")
    newborns.add_argument("--long-starts", nargs="*", default=["dose_0", "dose_1"], choices=list(NEWBORN_STARTS))
    newborns.add_argument("--newborn-epsilon", type=float, help="Exploration at birth. Default: the colony's.")
    newborns.set_defaults(run=run_newborns)

    check = commands.add_parser("food-check", help="Check that early food predicts offspring.")
    check.add_argument("--colonies", required=True)
    check.add_argument("--food-age", type=int, default=50)
    check.add_argument("--offspring-age", type=int, default=300)
    check.add_argument("--threshold", type=float, default=FOOD_CHECK_THRESHOLD)
    check.set_defaults(run=food_check)

    pilot = commands.add_parser("pilot-check", help="Check that Stage 1 could find an effect that matters.")
    pilot.add_argument("--stage-1-seeds", type=int, default=STAGE_1_SEEDS)
    pilot.set_defaults(run=pilot_check)

    analysis = commands.add_parser("analyze", help="Run the protocol's tests on finished newborns.")
    analysis.add_argument("--output", help="Also save the results as JSON.")
    analysis.set_defaults(run=run_analysis)

    score = commands.add_parser("score", help="Reduce finished colonies to one small record each.")
    score.add_argument("--colonies", required=True, help="Directory that holds finished colonies, at any depth.")
    score.add_argument("--output-dir", required=True)
    score.set_defaults(run=score_colonies)

    trial = commands.add_parser("trial-check", help="Check that the Stage 2 trial allows the main run.")
    trial.set_defaults(run=trial_check)

    colony_analysis = commands.add_parser("analyze-colonies", help="Run the Stage 2 tests on scored colonies.")
    colony_analysis.add_argument("--trial", help="The trial's scores, to tell whether colonies had room to gain.")
    colony_analysis.add_argument("--output", help="Also save the results as JSON.")
    colony_analysis.set_defaults(run=run_colony_analysis)

    for command in (trial, colony_analysis):
        command.add_argument("--scores", required=True, help="--output-dir of the score command.")

    for command in (pilot, analysis):
        command.add_argument("--newborns", required=True, help="--output-dir of the newborns command.")
        command.add_argument("--newborn-epsilon", type=float, help="Use only newborns born with this exploration rate.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.run(args))


if __name__ == "__main__":
    raise SystemExit(main())
