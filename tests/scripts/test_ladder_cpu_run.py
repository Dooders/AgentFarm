"""Rehearse scripts/ladder_cpu_run.sh with stand-ins for Google Cloud and the simulation.

The stand-in for Python records each command. The test then reads those commands with the
real ladder parser, so a changed option or a changed plan fails here and not on a paid machine.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
from itertools import product
from pathlib import Path

import pytest

from farm.runners.inheritance_ladder import BIRTH_RULES, LADDER_WORLDS
from scripts.run_inheritance_ladder import build_parser, plan_newborns

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "ladder_cpu_run.sh"
COMMIT = "0123456789abcdef0123456789abcdef01234567"

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(sys.platform != "linux" or not shutil.which("bash"), reason="the script runs on Linux"),
]

GCLOUD = r"""
echo "$*" >> "$FAKE/gcloud.log"
case "$*" in
  *"project-info describe"*) echo "CPUS_ALL_REGIONS,${QUOTA:-64},0" ;;
  *"instances list"*) echo "${VM_STATE:-}" ;;
  *"storage ls"*"/saved") [ -e "$FAKE/bucket/saved" ] ;;
  *"storage ls"*) exit 1 ;;
  *"storage cat"*"/stage2-trial/trial_check.txt") cat "$FAKE/trial_check.txt" ;;
  *"storage cat"*"/stage2-trial/stage1_match.txt") cat "$FAKE/stage1_match.txt" ;;
  *"storage cp"*"/stage2-trial/scores/"*) [ -e "$FAKE/trial_check.txt" ] && echo '{}' > "${@: -1}/a_trial_score.json" ;;
  *"storage cp"*"/stage1/colonies/"*) cp "$FAKE/stage1_births.jsonl" "${@: -1}" ;;
  *"storage rsync"*)
    if [ -n "${LAST_UPLOAD_FAILS:-}" ] && grep -q DONE "$3/status.txt"; then exit 1; fi
    cp -r "$3"/. "$FAKE/bucket/" ;;
  *"storage cp"*) cp -r "$FAKE/bucket/." "${@: -1}" ;;
  *"instances create"*)
    for arg in "$@"; do case "$arg" in *startup-script=*) cp "${arg#*script=}" "$FAKE/startup.sh" ;; esac; done ;;
esac
"""

# Each newborn command adds one line. CRASH_SEED fails once, or every time with CRASH_ALWAYS.
# CRASH_SCORE does the same for scoring the one colony whose directory it names.
PYTHON = r"""
case "$*" in *run_inheritance_ladder.py*) echo "$*" >> "$FAKE/python.log" ;; *) exit 0 ;; esac
[ -z "$CUDA_VISIBLE_DEVICES" ] || exit 9
seed="$(sed -n 's/.*--seeds \([0-9]*\).*/\1/p' <<<"$*")"
out="$(sed -n 's/.*--output-dir \([^ ]*\).*/\1/p' <<<"$*")"
crash_once() { [ -n "${CRASH_ALWAYS:-}" ] || [ ! -e "$FAKE/crashed" ] && touch "$FAKE/crashed"; }
case "$*" in
  *" colonies "*)
    worlds="$(sed -n 's/.*--worlds \([a-z]*\).*/\1/p' <<<"$*")"
    for world in ${worlds:-patchy spread}; do
      folder="$out/$world/seed_$seed"
      mkdir -p "$folder"
      echo '{}' > "$folder/births.jsonl"
      echo large > "$folder/simulation.db"
      case "$*" in *" --births "*) echo '{}' | tee "$folder/ladder_colony.json" > "$folder/ladder_config.json" ;; esac
    done ;;
  *" score "*)
    folder="$(sed -n 's/.*--colonies \([^ ]*\).*/\1/p' <<<"$*")"
    [ -e "$folder/simulation.db" ] || exit 8
    case "$folder" in *"${CRASH_SCORE:-no crash}") crash_once && exit 137 ;; esac
    mkdir -p "$out" && echo '{}' > "$out/$(tr / _ <<<"${folder#*/work/colonies/}").json" ;;
  *" trial-check "*) echo "**All checks pass.**"; exit 1 ;;
  *" newborns "*)
    if [ "$seed" = "${CRASH_SEED:-}" ] && crash_once; then exit 137; fi
    echo '{}' >> "$out/seed_$seed.jsonl" ;;
esac
"""

VENV = r"""mkdir -p "$3/bin" && cp "$FAKE/bin/true-stub" "$3/bin/pip" && cp "$FAKE/bin/python-stub" "$3/bin/python" """


@pytest.fixture
def cloud(tmp_path):
    """Return a function that runs a script with every outside command replaced."""
    stubs = {
        "gcloud": GCLOUD,
        "git": '[ "$1" != clone ] || mkdir -p "${@: -1}"',
        "python-stub": PYTHON,
        "python312": VENV,
        # The real one also follows OMP_NUM_THREADS, which the machine sets to 1.
        "nproc": '[ "$1" = --all ] && echo 8 || echo 1',
        **dict.fromkeys(("apt-get", "curl", "shutdown", "snap", "true-stub"), "exit 0"),
    }
    (tmp_path / "bin").mkdir()
    (tmp_path / "bucket").mkdir()
    for name, body in stubs.items():
        path = tmp_path / "bin" / name
        path.write_text(f"#!/usr/bin/env bash\n{body}\n", encoding="utf-8")
        path.chmod(0o755)

    def run(*command, answer="", cwd=tmp_path, **extra):
        env = {
            **os.environ,
            "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}",
            "FAKE": str(tmp_path),
            "WORK": str(tmp_path / "work"),
            "PYTHON312": str(tmp_path / "bin" / "python312"),
            "POLL": "0.05",
            "RETRY": "0",
            **extra,
        }
        return subprocess.run(
            ["bash", *map(str, command)],
            input=answer,
            env=env,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )

    return run


def _ladder_commands(tmp_path):
    lines = (tmp_path / "python.log").read_text(encoding="utf-8").splitlines()
    return [build_parser().parse_args(shlex.split(line)[1:]) for line in lines]


@pytest.mark.parametrize(
    ("run", "seeds", "newborns"),
    [("stage1", list(range(11, 41)), 1920 + 10 * 360), ("pilot", list(range(1, 7)), 720)],
)
def test_machine_runs_the_whole_protocol(cloud, tmp_path, run, seeds, newborns):
    started = cloud(SCRIPT, "start", run, answer="yes\n")
    assert started.returncode == 0, started.stderr

    log = cloud(tmp_path / "startup.sh").stdout

    assert "DONE all seeds finished" in log
    assert "up to 7 side by side" in log
    commands = _ladder_commands(tmp_path)
    assert sorted(seed for c in commands if c.command == "colonies" for seed in c.seeds) == seeds
    assert all(c.num_steps == 3000 for c in commands if c.command == "colonies")
    planned = [item for c in commands if c.command == "newborns" for item in plan_newborns(c)]
    assert len(planned) == newborns
    # The progress line counts towards the same total.
    assert re.search(rf" of {newborns}\. ", (tmp_path / "bucket" / "progress.txt").read_text(encoding="utf-8"))
    # Only Stage 1 skips the two pilot checks.
    checks = {c.command for c in commands} & {"food-check", "pilot-check"}
    assert checks == (set() if run == "stage1" else {"food-check", "pilot-check"})
    # Every colony's birth log is saved, and no database is.
    saved = [path.name for path in (tmp_path / "bucket" / "colonies").rglob("*") if path.is_file()]
    assert saved == ["births.jsonl"] * (2 * len(seeds))


def test_crashed_seed_is_retried_before_the_analysis(cloud, tmp_path):
    cloud(SCRIPT, "start", "stage1", answer="yes\n")
    log = cloud(tmp_path / "startup.sh", CRASH_SEED="17").stdout
    assert "RETRY seeds 17" in log
    assert "DONE all seeds finished" in log
    assert _ladder_commands(tmp_path)[-1].command == "analyze"


def test_nothing_is_analyzed_while_a_seed_is_missing(cloud, tmp_path):
    cloud(SCRIPT, "start", "stage1", answer="yes\n")
    log = cloud(tmp_path / "startup.sh", CRASH_SEED="17", CRASH_ALWAYS="1").stdout
    assert "FAILED seeds 17. Not analyzed" in log
    assert "analyze" not in {c.command for c in _ladder_commands(tmp_path)}


@pytest.mark.parametrize(("answer", "quota"), [("no\n", "64"), ("yes\n", "8")])
def test_no_machine_without_a_yes_and_enough_quota(cloud, tmp_path, answer, quota):
    result = cloud(SCRIPT, "start", "stage1", answer=answer, QUOTA=quota)
    assert result.returncode == 1
    assert "instances create" not in (tmp_path / "gcloud.log").read_text(encoding="utf-8")


def test_machine_is_kept_until_everything_is_saved(cloud, tmp_path):
    def deletions():
        return (tmp_path / "gcloud.log").read_text(encoding="utf-8").count("instances delete")

    cloud(SCRIPT, "start", "pilot", answer="yes\n")
    cloud(tmp_path / "startup.sh", LAST_UPLOAD_FAILS="1")
    assert deletions() == 0
    ran = len(_ladder_commands(tmp_path))

    # The disk still holds the rest, so results must not send anyone to delete it.
    refused = cloud(SCRIPT, "results", "pilot", VM_STATE="TERMINATED")
    assert refused.returncode == 1
    assert "instances start ladder-cpu-pilot" in refused.stdout
    assert deletions() == 0

    # Starting the machine again saves the files without running the ladder twice.
    cloud(tmp_path / "startup.sh")
    assert len(_ladder_commands(tmp_path)) == ran
    assert deletions() == 1
    fetched = cloud(SCRIPT, "results", "pilot", VM_STATE="TERMINATED")
    assert fetched.returncode == 0, fetched.stderr
    assert "DONE all seeds finished" in (tmp_path / "ladder_cpu_pilot" / "status.txt").read_text(encoding="utf-8")
    assert deletions() == 2


def test_restart_partway_is_reported_as_a_failure(cloud, tmp_path):
    cloud(SCRIPT, "start", "pilot", answer="yes\n")
    (tmp_path / "work" / "out").mkdir(parents=True)
    (tmp_path / "work" / "started").touch()
    log = cloud(tmp_path / "startup.sh").stdout
    assert "FAILED the machine restarted before the run ended" in log
    assert not (tmp_path / "python.log").exists()


def test_results_wait_for_a_running_machine(cloud, tmp_path):
    result = cloud(SCRIPT, "results", "stage1", VM_STATE="RUNNING")
    assert result.returncode == 1
    assert "still running" in result.stdout
    assert "instances delete" not in (tmp_path / "gcloud.log").read_text(encoding="utf-8")


def _start_stage_2(cloud, tmp_path, run, **extra):
    """Start a Stage 2 run, after a trial that passed if it is the main one."""
    if run == "stage2":
        (tmp_path / "trial_check.txt").write_text("**All checks pass.**\n\n## Births and parents\n", encoding="utf-8")
        (tmp_path / "stage1_match.txt").write_text(
            "patchy seed 11: the same births as in Stage 1\n"
            "spread seed 11: the same births as in Stage 1\n",
            encoding="utf-8",
        )
    return cloud(SCRIPT, "start", run, answer="yes\n", COMMIT=COMMIT, **extra)


def _matching_stage_1(tmp_path):
    (tmp_path / "stage1_births.jsonl").write_text("{}\n", encoding="utf-8")


@pytest.mark.parametrize(("run", "seeds"), [("stage2-trial", range(7, 11)), ("stage2", range(41, 81))])
def test_stage_2_grows_and_scores_every_colony(cloud, tmp_path, run, seeds):
    if run == "stage2-trial":
        _matching_stage_1(tmp_path)
    started = _start_stage_2(cloud, tmp_path, run)
    assert started.returncode == 0, started.stderr
    log = cloud(tmp_path / "startup.sh").stdout

    assert "DONE all colonies finished" in log
    commands = _ladder_commands(tmp_path)
    grown = [c for c in commands if c.command == "colonies" and c.num_steps == 4000]
    planned = list(product(BIRTH_RULES, LADDER_WORLDS, seeds))
    assert sorted((c.births, *c.worlds, *c.seeds) for c in grown) == sorted(planned)
    assert all((c.max_population, c.keep_checkpoint) == (96, False) for c in grown)
    # Each rule has its own directory, or its colonies would be taken for another rule's.
    assert all(Path(c.output_dir).name == c.births for c in grown)

    bucket = tmp_path / "bucket"
    assert len(list((bucket / "scores").glob("*.json"))) == len(planned)
    progress = (bucket / "progress.txt").read_text(encoding="utf-8")
    assert f"colonies finished: {len(planned)} of {len(planned)}. " in progress
    assert sum(path.name == "births.jsonl" for path in (bucket / "colonies").rglob("*")) == len(planned)
    # No database is saved, and none is left to fill the machine's disk.
    assert not [path for folder in (bucket, tmp_path / "work") for path in folder.rglob("*.db")]

    last = commands[-1]
    assert Path(last.scores).name == "scores"
    if run == "stage2":
        assert last.command == "analyze-colonies"
        assert [path.name for path in Path(last.trial).iterdir()] == ["a_trial_score.json"]
    else:
        assert last.command == "trial-check"
        # A failed check is a result, so it is saved like any other.
        assert "All checks pass" in (bucket / "trial_check.txt").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("stage_1", "words", "warned"),
    [("{}\n", "the same births", False), ("{}\n{}\n", "DIFFERENT births", True), (None, "not compared", True)],
)
def test_the_trial_first_grows_a_stage_1_colony_again(cloud, tmp_path, stage_1, words, warned):
    if stage_1 is not None:
        (tmp_path / "stage1_births.jsonl").write_text(stage_1, encoding="utf-8")
    _start_stage_2(cloud, tmp_path, "stage2-trial")
    log = cloud(tmp_path / "startup.sh").stdout

    again = [c for c in _ladder_commands(tmp_path) if c.command == "colonies" and c.num_steps == 3000]
    assert sorted((c.births, *c.worlds, *c.seeds, c.max_population) for c in again) == [
        ("cold", "patchy", 11, 48),
        ("cold", "spread", 11, 48),
    ]
    assert (tmp_path / "bucket" / "stage1_match.txt").read_text(encoding="utf-8").count(words) == 2
    if warned:
        assert "FAILED Stage 1 birth logs did not match" in log
        assert "DONE all colonies finished" not in log
    else:
        assert "DONE all colonies finished" in log


def test_what_the_trial_decides_can_be_changed(cloud, tmp_path):
    started = _start_stage_2(cloud, tmp_path, "stage2", SEEDS="41 42", STEPS="6000", CAP="128", MAX_HOURS="16")
    assert f"16 colonies of 6000 steps, population cap 128, commit {COMMIT}" in started.stdout
    assert "--max-run-duration=16h" in (tmp_path / "gcloud.log").read_text(encoding="utf-8")
    cloud(tmp_path / "startup.sh")

    grown = [c for c in _ladder_commands(tmp_path) if c.command == "colonies"]
    assert len(grown) == 16
    assert {(c.num_steps, c.max_population) for c in grown} == {(6000, 128)}


def test_a_colony_that_could_not_be_scored_is_tried_again(cloud, tmp_path):
    _matching_stage_1(tmp_path)
    _start_stage_2(cloud, tmp_path, "stage2-trial")
    log = cloud(tmp_path / "startup.sh", CRASH_SCORE="full/spread/seed_9").stdout
    assert "RETRY colonies full-spread-9" in log
    assert "DONE all colonies finished" in log


def test_no_trial_result_while_a_colony_is_missing(cloud, tmp_path):
    _matching_stage_1(tmp_path)
    _start_stage_2(cloud, tmp_path, "stage2-trial")
    log = cloud(tmp_path / "startup.sh", CRASH_SCORE="full/spread/seed_9", CRASH_ALWAYS="1").stdout
    assert "FAILED colonies full-spread-9. Not analyzed" in log
    assert "trial-check" not in {c.command for c in _ladder_commands(tmp_path)}


def test_stage_2_needs_a_commit_and_the_main_run_needs_the_trial(cloud, tmp_path):
    for commit in ("", "0123abc"):
        refused = cloud(SCRIPT, "start", "stage2-trial", answer="yes\n", COMMIT=commit)
        assert refused.returncode == 1
        assert "Set COMMIT" in refused.stdout
    refused = cloud(SCRIPT, "start", "stage2", answer="yes\n", COMMIT=COMMIT)
    assert refused.returncode == 1
    assert "Run stage2-trial first" in refused.stdout
    assert "instances create" not in (tmp_path / "gcloud.log").read_text(encoding="utf-8")

    # Before asking, it shows the trial's checks and leaves out the tables below them.
    started = _start_stage_2(cloud, tmp_path, "stage2")
    assert "**All checks pass.**" in started.stdout
    assert "Births and parents" not in started.stdout

    (tmp_path / "trial_check.txt").write_text("**Failed: Cap.**\n\n## Births and parents\n", encoding="utf-8")
    refused = cloud(SCRIPT, "start", "stage2", answer="yes\n", COMMIT=COMMIT)
    assert refused.returncode == 1
    assert "did not pass" in refused.stdout
    assert refused.returncode == 1

    (tmp_path / "trial_check.txt").write_text("**All checks pass.**\n\n## Births and parents\n", encoding="utf-8")
    (tmp_path / "stage1_match.txt").write_text(
        "patchy seed 11: DIFFERENT births from Stage 1\n"
        "spread seed 11: the same births as in Stage 1\n",
        encoding="utf-8",
    )
    refused = cloud(SCRIPT, "start", "stage2", answer="yes\n", COMMIT=COMMIT)
    assert refused.returncode == 1
    assert "Stage 1 birth logs did not match" in refused.stdout
