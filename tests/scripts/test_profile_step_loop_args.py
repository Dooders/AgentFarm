"""Tests for unprofiled timing mode on the step-loop profiler."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def test_no_profile_mode_reports_unprofiled_wall_time(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = "0"
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.profile_step_loop",
            "--steps",
            "1",
            "--warmup-steps",
            "0",
            "--agents",
            "3",
            "--width",
            "10",
            "--height",
            "10",
            "--no-profile",
            "--no-train",
            "--out",
            str(tmp_path / "unused.prof"),
        ],
        cwd=repo_root,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert "Wall-clock summary (unprofiled)" in completed.stdout
    assert "profile:  off" in completed.stdout
    assert f"farm_path: {repo_root / 'farm' / '__init__.py'}" in completed.stdout
    assert not (tmp_path / "unused.prof").exists()
