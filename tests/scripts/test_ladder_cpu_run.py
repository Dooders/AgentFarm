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
from pathlib import Path

import pytest

from scripts.run_inheritance_ladder import build_parser, plan_newborns

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "ladder_cpu_run.sh"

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
  *"storage rsync"*)
    if [ -n "${LAST_UPLOAD_FAILS:-}" ] && grep -q DONE "$3/status.txt"; then exit 1; fi
    cp -r "$3"/. "$FAKE/bucket/" ;;
  *"storage cp"*) cp -r "$FAKE/bucket/." "${@: -1}" ;;
  *"instances create"*)
    for arg in "$@"; do case "$arg" in *startup-script=*) cp "${arg#*script=}" "$FAKE/startup.sh" ;; esac; done ;;
esac
"""

# Each newborn command adds one line. CRASH_SEED fails once, or every time with CRASH_ALWAYS.
PYTHON = r"""
case "$*" in *run_inheritance_ladder.py*) echo "$*" >> "$FAKE/python.log" ;; *) exit 0 ;; esac
[ -z "$CUDA_VISIBLE_DEVICES" ] || exit 9
seed="$(sed -n 's/.*--seeds \([0-9]*\).*/\1/p' <<<"$*")"
out="$(sed -n 's/.*--output-dir \([^ ]*\).*/\1/p' <<<"$*")"
case "$*" in
  *" colonies "*)
    for world in patchy spread; do
      mkdir -p "$out/$world/seed_$seed"
      echo '{}' > "$out/$world/seed_$seed/births.jsonl"
      echo large > "$out/$world/seed_$seed/simulation.db"
    done ;;
  *" newborns "*)
    if [ "$seed" = "${CRASH_SEED:-}" ] && { [ -n "${CRASH_ALWAYS:-}" ] || [ ! -e "$FAKE/crashed" ]; }; then
      touch "$FAKE/crashed"; exit 137
    fi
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
