"""Safety checks for scripts/engine_review/bootstrap_github_project.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "engine_review" / "bootstrap_github_project.py"
_spec = importlib.util.spec_from_file_location("bootstrap_github_project", _SCRIPT)
assert _spec is not None and _spec.loader is not None
bootstrap = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = bootstrap
_spec.loader.exec_module(bootstrap)


class _FakeGh:
    def __init__(self, urls: list[str] | None = None, fail_after: int | None = None) -> None:
        self.dry_run = False
        self.repo = "Dooders/AgentFarm"
        self.urls = list(urls or [])
        self.fail_after = fail_after
        self.calls: list[tuple[str, ...]] = []

    def run(self, *args: str, capture: bool = True, allow_fail: bool = False) -> str:
        self.calls.append(args)
        if self.fail_after is not None and len(self.calls) > self.fail_after:
            raise SystemExit("create failed")
        return self.urls.pop(0)


def _spec() -> dict:
    return {
        "issues": [
            {
                "id": "M0",
                "title": "Epic",
                "body": "epic body",
                "milestone": "M0",
                "labels": ["epic"],
            },
            {
                "id": "M0-A",
                "title": "Child",
                "body": "child body",
                "milestone": "M0",
                "labels": ["bug"],
                "epic": "M0",
            },
        ]
    }


def test_create_issues_persists_each_number(tmp_path: Path) -> None:
    state: dict[str, int] = {}
    state_path = tmp_path / "state.json"
    gh = _FakeGh(
        urls=[
            "https://github.com/Dooders/AgentFarm/issues/1",
            "https://github.com/Dooders/AgentFarm/issues/2",
        ],
        fail_after=1,
    )
    try:
        bootstrap.create_issues(gh, _spec(), state, state_path)
    except SystemExit as exc:
        # Expected: fake gh is configured to fail after the first create call.
        assert str(exc) == "create failed"
    assert state == {"M0": 1}
    assert bootstrap.load_state(state_path) == {"M0": 1}


def test_update_bodies_skips_existing_issues() -> None:
    gh = _FakeGh()
    bootstrap.update_bodies(gh, _spec(), {"M0": 1051, "M0-A": 1056}, only_ids=set())
    assert gh.calls == []
