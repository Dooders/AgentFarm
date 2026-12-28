#!/usr/bin/env python3
"""Require an engine-changes log row when a pull request can affect comparability.

Runs on pull requests into ``dev``. A PR labelled ``allow-fingerprint-change``
must add a table row to ``docs/research/engine-changes.md``. A PR that touches
guarded simulation, learning, checkpoint, or config paths must either add that
row or opt out with the ``no-engine-change-note`` label (or the matching HTML
comment in the PR body).

Usage:
    python scripts/ci/check_engine_changes_log.py --base <sha> --label NAME
"""

from __future__ import annotations

import argparse
import fnmatch
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
ENGINE_CHANGES_LOG = "docs/research/engine-changes.md"
FINGERPRINT_LABEL = "allow-fingerprint-change"
OPT_OUT_LABEL = "no-engine-change-note"
OPT_OUT_BODY_MARKER = "<!-- no-engine-change-note -->"

# Production paths whose edits can change run comparability. Tests, docs,
# scripts, charts, and benchmarks stay outside this list.
_GUARDED_PREFIXES = (
    "farm/core/",
    "farm/config/",
)
_GUARDED_GLOBS = ("farm/runners/*checkpoint*",)
_EXCLUDED_PATHS = frozenset(
    {
        "farm/core/analysis.py",
        "farm/core/visualization.py",
    }
)
_EXCLUDED_SUFFIXES = (".md",)

_TABLE_SEPARATOR = re.compile(r"^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$")
_TABLE_HEADER = re.compile(r"^\|\s*Merged\s*\|\s*PR\s*\|", re.IGNORECASE)

TABLE_FORMAT = """\
| Merged | PR | What changed | Results | Experiments affected |
|---|---|---|---|---|
| YYYY-MM-DD | [#NNNN](https://github.com/Dooders/AgentFarm/pull/NNNN) | What changed | How results or comparability change | Which experiments are affected |
"""


@dataclass(frozen=True)
class CheckResult:
    ok: bool
    message: str
    triggered_by_fingerprint_label: bool
    guarded_files: tuple[str, ...]
    added_row: bool
    opted_out: bool


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--base",
        required=True,
        help="Git ref or SHA of the pull request base (for example the PR base SHA)",
    )
    parser.add_argument(
        "--head",
        default="HEAD",
        help="Git ref or SHA of the pull request head (default: HEAD)",
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=_REPO_ROOT,
        help="Repository root (default: the checkout that contains this script)",
    )
    parser.add_argument(
        "--label",
        action="append",
        default=[],
        dest="labels",
        help="Pull request label; repeat for each label",
    )
    parser.add_argument(
        "--labels-file",
        type=Path,
        help="Read pull request labels from this file, one label per line",
    )
    parser.add_argument(
        "--pr-body",
        default="",
        help="Pull request body; used for the no-engine-change-note HTML marker",
    )
    parser.add_argument(
        "--pr-body-file",
        type=Path,
        help="Read the pull request body from this file instead of --pr-body",
    )
    return parser.parse_args(argv)


def normalize_path(path: str) -> str:
    return path.replace("\\", "/").lstrip("./")


def is_guarded_path(path: str) -> bool:
    normalized = normalize_path(path)
    if normalized in _EXCLUDED_PATHS:
        return False
    if normalized.endswith(_EXCLUDED_SUFFIXES):
        return False
    if any(normalized.startswith(prefix) for prefix in _GUARDED_PREFIXES):
        return True
    return any(fnmatch.fnmatch(normalized, pattern) for pattern in _GUARDED_GLOBS)


def guarded_files(changed_files: Iterable[str]) -> tuple[str, ...]:
    matched = sorted({normalize_path(path) for path in changed_files if is_guarded_path(path)})
    return tuple(matched)


def is_table_data_row(line: str) -> bool:
    stripped = line.strip()
    if not stripped.startswith("|") or stripped.count("|") < 3:
        return False
    if _TABLE_SEPARATOR.match(stripped) or _TABLE_HEADER.match(stripped):
        return False
    return True


def count_table_data_rows(text: str) -> int:
    return sum(1 for line in text.splitlines() if is_table_data_row(line))


def added_engine_change_row(base_text: str, head_text: str) -> bool:
    return count_table_data_rows(head_text) > count_table_data_rows(base_text)


def has_opt_out(labels: Iterable[str], pr_body: str) -> bool:
    label_set = {label.strip() for label in labels if label and label.strip()}
    if OPT_OUT_LABEL in label_set:
        return True
    return OPT_OUT_BODY_MARKER in (pr_body or "")


def has_fingerprint_label(labels: Iterable[str]) -> bool:
    return FINGERPRINT_LABEL in {label.strip() for label in labels if label and label.strip()}


def evaluate(
    *,
    changed_files: Sequence[str],
    labels: Sequence[str],
    pr_body: str,
    base_log: str,
    head_log: str,
) -> CheckResult:
    fingerprint = has_fingerprint_label(labels)
    guarded = guarded_files(changed_files)
    added_row = added_engine_change_row(base_log, head_log)
    opted_out = has_opt_out(labels, pr_body)

    if fingerprint and not added_row:
        return CheckResult(
            ok=False,
            message=_failure_message(
                fingerprint=True,
                guarded=guarded,
                opted_out=opted_out,
                added_row=False,
            ),
            triggered_by_fingerprint_label=True,
            guarded_files=guarded,
            added_row=False,
            opted_out=opted_out,
        )

    if guarded and not added_row and not opted_out:
        return CheckResult(
            ok=False,
            message=_failure_message(
                fingerprint=fingerprint,
                guarded=guarded,
                opted_out=False,
                added_row=False,
            ),
            triggered_by_fingerprint_label=fingerprint,
            guarded_files=guarded,
            added_row=False,
            opted_out=False,
        )

    reasons: list[str] = []
    if fingerprint:
        reasons.append(f"label `{FINGERPRINT_LABEL}` is present and a new table row was added")
    if guarded and added_row:
        reasons.append("guarded paths changed and a new table row was added")
    elif guarded and opted_out:
        reasons.append(f"guarded paths changed and `{OPT_OUT_LABEL}` opted out")
    if not reasons:
        reasons.append("no fingerprint label and no guarded production paths changed")
    return CheckResult(
        ok=True,
        message="Engine-changes log check passed: " + "; ".join(reasons) + ".",
        triggered_by_fingerprint_label=fingerprint,
        guarded_files=guarded,
        added_row=added_row,
        opted_out=opted_out,
    )


def _failure_message(
    *,
    fingerprint: bool,
    guarded: Sequence[str],
    opted_out: bool,
    added_row: bool,
) -> str:
    lines = [
        "Engine-changes log check failed.",
        "",
        f"`{ENGINE_CHANGES_LOG}` must gain a new table row when a pull request",
        "changes simulation comparability.",
        "",
        "Triggered by:",
    ]
    if fingerprint:
        lines.append(f"- label `{FINGERPRINT_LABEL}` (required; opt-out is not allowed)")
        if opted_out:
            lines.append(
                f"- `{OPT_OUT_LABEL}` is present, but it cannot waive `{FINGERPRINT_LABEL}`"
            )
    if guarded:
        lines.append("- guarded path(s):")
        lines.extend(f"  - {path}" for path in guarded)
    if not fingerprint and not guarded:
        lines.append("- (no trigger recorded)")
    lines.extend(
        [
            "",
            f"New table row detected: {'yes' if added_row else 'no'}.",
            "Editing existing prose in the log does not count; add a real `| ... |` data row.",
            "",
            "Add a row in this format:",
            "",
            TABLE_FORMAT.rstrip(),
            "",
        ]
    )
    if fingerprint:
        lines.extend(
            [
                f"Because this PR has `{FINGERPRINT_LABEL}`, add the row even if the",
                "change is otherwise documented. There is no opt-out for fingerprint changes.",
            ]
        )
    else:
        lines.extend(
            [
                "If this is a pure refactor or same-results cleanup, opt out with either:",
                f"- the `{OPT_OUT_LABEL}` label, or",
                f"- this marker in the PR body: `{OPT_OUT_BODY_MARKER}`",
            ]
        )
    return "\n".join(lines) + "\n"


def _run_git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=check,
        capture_output=True,
        text=True,
    )


def resolve_merge_base(repo: Path, base: str, head: str) -> str:
    result = _run_git(repo, "merge-base", base, head)
    merge_base = result.stdout.strip()
    if not merge_base:
        raise subprocess.CalledProcessError(1, ["git", "merge-base", base, head], "", "empty merge-base")
    return merge_base


def list_changed_files(repo: Path, base: str, head: str) -> list[str]:
    """Return paths changed between merge-base and head, including rename sources."""
    merge_base = resolve_merge_base(repo, base, head)
    result = _run_git(repo, "diff", "--name-status", "-M", merge_base, head)
    paths: list[str] = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        status = parts[0]
        if status.startswith(("R", "C")) and len(parts) >= 3:
            paths.extend(parts[1:3])
        elif len(parts) >= 2:
            paths.append(parts[1])
    # Preserve order while dropping duplicates from rename pairs that stay guarded.
    seen: set[str] = set()
    unique: list[str] = []
    for path in paths:
        if path not in seen:
            seen.add(path)
            unique.append(path)
    return unique


def read_file_at_ref(repo: Path, ref: str, path: str) -> str:
    result = _run_git(repo, "show", f"{ref}:{path}", check=False)
    if result.returncode != 0:
        return ""
    return result.stdout


def _labels_from_args(args: argparse.Namespace) -> list[str]:
    labels = list(args.labels)
    if args.labels_file is not None:
        labels.extend(
            line.strip()
            for line in args.labels_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    return labels


def _pr_body_from_args(args: argparse.Namespace) -> str:
    if args.pr_body_file is not None:
        return args.pr_body_file.read_text(encoding="utf-8")
    return args.pr_body or ""


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    repo = args.repo.resolve()
    try:
        merge_base = resolve_merge_base(repo, args.base, args.head)
        changed = list_changed_files(repo, args.base, args.head)
        # Compare the log against the merge-base so a later base-branch row
        # cannot satisfy this PR, and a PR that is behind base is not penalized
        # for rows that landed on the base after the branch point.
        base_log = read_file_at_ref(repo, merge_base, ENGINE_CHANGES_LOG)
        head_log = read_file_at_ref(repo, args.head, ENGINE_CHANGES_LOG)
    except subprocess.CalledProcessError as exc:
        sys.stderr.write(exc.stderr or str(exc))
        return 2

    result = evaluate(
        changed_files=changed,
        labels=_labels_from_args(args),
        pr_body=_pr_body_from_args(args),
        base_log=base_log,
        head_log=head_log,
    )
    stream = sys.stdout if result.ok else sys.stderr
    stream.write(result.message)
    if not result.message.endswith("\n"):
        stream.write("\n")
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
