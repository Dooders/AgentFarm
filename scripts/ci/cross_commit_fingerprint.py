#!/usr/bin/env python3
"""Compare simulation fingerprints between the current checkout and a baseline.

Hashes from ``scripts.fingerprint_simulation`` are machine- and library-specific,
so CI cannot store golden values. This helper runs the fingerprint on the current
tree and on a worktree of ``--base`` in the same interpreter, then fails unless
every scenario hash matches.

The current checkout is the head side, including uncommitted files. The baseline
worktree always receives this checkout's fingerprint script so both sides hash
the same snapshot schema.

Usage:
    PYTHONHASHSEED=0 python -m scripts.ci.cross_commit_fingerprint --base origin/dev
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FINGERPRINT_SCRIPT = Path("scripts") / "fingerprint_simulation.py"
_SCRIPTS_INIT = Path("scripts") / "__init__.py"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--base",
        required=True,
        help="Git ref or SHA to compare against (for example origin/dev or a PR base SHA)",
    )
    parser.add_argument(
        "--allow-mismatch",
        action="store_true",
        help="Print hash differences and exit 0; used when a PR intentionally changes results",
    )
    parser.add_argument(
        "--head-report",
        type=Path,
        help="Write the head fingerprint JSON report to this path",
    )
    parser.add_argument(
        "--base-report",
        type=Path,
        help="Write the baseline fingerprint JSON report to this path",
    )
    parser.add_argument(
        "fingerprint_args",
        nargs=argparse.REMAINDER,
        help="Extra args forwarded to scripts.fingerprint_simulation after --",
    )
    return parser.parse_args(argv)


def _forwarded_fingerprint_args(raw: Sequence[str]) -> List[str]:
    args = list(raw)
    if args[:1] == ["--"]:
        args = args[1:]
    return args


def _run_git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=check,
        capture_output=True,
        text=True,
    )


def resolve_base_sha(repo: Path, base: str) -> str:
    result = _run_git(repo, "rev-parse", "--verify", f"{base}^{{commit}}")
    return result.stdout.strip()


def copy_fingerprint_script(head_root: Path, base_root: Path) -> None:
    """Install this checkout's fingerprint script into the baseline worktree."""
    source = head_root / _FINGERPRINT_SCRIPT
    if not source.is_file():
        raise FileNotFoundError(f"Fingerprint script missing from head checkout: {source}")
    destination_dir = base_root / "scripts"
    destination_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination_dir / "fingerprint_simulation.py")
    init_source = head_root / _SCRIPTS_INIT
    init_destination = destination_dir / "__init__.py"
    if init_source.is_file() and not init_destination.exists():
        shutil.copy2(init_source, init_destination)


def farm_file_is_inside(farm_file: str, root: Path) -> bool:
    try:
        Path(farm_file).resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def _scenario_map(report: Mapping[str, Any]) -> Dict[str, Mapping[str, Any]]:
    scenarios = report.get("scenarios")
    if not isinstance(scenarios, list):
        raise ValueError("fingerprint report is missing a scenarios list")
    mapped: Dict[str, Mapping[str, Any]] = {}
    for scenario in scenarios:
        if not isinstance(scenario, Mapping) or "name" not in scenario:
            raise ValueError("fingerprint report contains a scenario without a name")
        mapped[str(scenario["name"])] = scenario
    return mapped


def first_divergent_step(base_scenario: Mapping[str, Any], head_scenario: Mapping[str, Any]) -> Optional[str]:
    base_hashes = base_scenario.get("snapshot_hashes") or {}
    head_hashes = head_scenario.get("snapshot_hashes") or {}
    steps = sorted({*base_hashes, *head_hashes}, key=lambda step: int(step))
    for step in steps:
        if base_hashes.get(step) != head_hashes.get(step):
            return str(step)
    if base_scenario.get("final_hash") != head_scenario.get("final_hash"):
        return "final"
    return None


def compare_reports(
    base_report: Mapping[str, Any],
    head_report: Mapping[str, Any],
    *,
    base_root: Path,
    head_root: Path,
) -> List[str]:
    """Return human-readable mismatch reasons; an empty list means the reports match."""
    errors: List[str] = []
    base_farm = str(base_report.get("farm_file") or "")
    head_farm = str(head_report.get("farm_file") or "")
    if not farm_file_is_inside(base_farm, base_root):
        errors.append(f"baseline imported farm from {base_farm!r}, expected a path under {base_root}")
    if not farm_file_is_inside(head_farm, head_root):
        errors.append(f"head imported farm from {head_farm!r}, expected a path under {head_root}")

    try:
        base_scenarios = _scenario_map(base_report)
        head_scenarios = _scenario_map(head_report)
    except ValueError as exc:
        errors.append(str(exc))
        return errors

    if set(base_scenarios) != set(head_scenarios):
        missing = sorted(set(base_scenarios) - set(head_scenarios))
        extra = sorted(set(head_scenarios) - set(base_scenarios))
        if missing:
            errors.append(f"head report missing scenarios: {', '.join(missing)}")
        if extra:
            errors.append(f"head report has extra scenarios: {', '.join(extra)}")

    for name in sorted(set(base_scenarios) & set(head_scenarios)):
        divergent = first_divergent_step(base_scenarios[name], head_scenarios[name])
        if divergent is not None:
            errors.append(
                f"{name}: hashes diverged at step {divergent} "
                f"(base final={base_scenarios[name].get('final_hash')}, "
                f"head final={head_scenarios[name].get('final_hash')})"
            )
    return errors


def run_fingerprint(worktree: Path, fingerprint_args: Sequence[str]) -> Dict[str, Any]:
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = "0"
    env.setdefault("CI", "1")
    command = [sys.executable, "-m", "scripts.fingerprint_simulation", "--json", *fingerprint_args]
    completed = subprocess.run(
        command,
        cwd=worktree,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"fingerprint failed in {worktree} with exit {completed.returncode}\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    try:
        report = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"fingerprint in {worktree} did not print JSON\nstdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        ) from exc
    if not isinstance(report, dict):
        raise RuntimeError(f"fingerprint in {worktree} printed a non-object JSON report")
    return report


def _write_report(path: Optional[Path], report: Mapping[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _print_side(label: str, report: Mapping[str, Any]) -> None:
    print(f"{label} farm: {report.get('farm_file')}")
    print(f"{label} commit: {report.get('commit')}")
    for scenario in report.get("scenarios") or []:
        print(f"{label} {scenario.get('name')}: final={scenario.get('final_hash')}")


def compare_checkout_to_base(
    *,
    repo_root: Path,
    base: str,
    fingerprint_args: Sequence[str],
    head_report_path: Optional[Path] = None,
    base_report_path: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[str]]:
    base_sha = resolve_base_sha(repo_root, base)
    work_dir = Path(tempfile.mkdtemp(prefix="fp-base-"))
    base_root = work_dir / "base"
    try:
        _run_git(repo_root, "worktree", "add", "--detach", str(base_root), base_sha)
        copy_fingerprint_script(repo_root, base_root)
        print(f"Comparing HEAD checkout {repo_root} to baseline {base} ({base_sha})")
        head_report = run_fingerprint(repo_root, fingerprint_args)
        base_report = run_fingerprint(base_root, fingerprint_args)
        _write_report(head_report_path, head_report)
        _write_report(base_report_path, base_report)
        errors = compare_reports(base_report, head_report, base_root=base_root, head_root=repo_root)
        return base_report, head_report, errors
    finally:
        _run_git(repo_root, "worktree", "remove", "--force", str(base_root), check=False)
        shutil.rmtree(work_dir, ignore_errors=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    fingerprint_args = _forwarded_fingerprint_args(args.fingerprint_args)
    try:
        base_report, head_report, errors = compare_checkout_to_base(
            repo_root=_REPO_ROOT,
            base=args.base,
            fingerprint_args=fingerprint_args,
            head_report_path=args.head_report,
            base_report_path=args.base_report,
        )
    except (subprocess.CalledProcessError, RuntimeError, FileNotFoundError, ValueError) as exc:
        print(f"cross-commit fingerprint failed: {exc}", file=sys.stderr)
        if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
            print(exc.stderr, file=sys.stderr)
        return 1

    _print_side("base", base_report)
    _print_side("head", head_report)
    if not errors:
        print("OVERALL: MATCH")
        return 0

    print("OVERALL: MISMATCH")
    for error in errors:
        print(f"  {error}")
    if args.allow_mismatch:
        print("Mismatch allowed by --allow-mismatch.")
        return 0
    print(
        "Simulation results changed relative to the baseline. "
        "If that change is intentional, apply the allow-fingerprint-change label and re-run CI."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
