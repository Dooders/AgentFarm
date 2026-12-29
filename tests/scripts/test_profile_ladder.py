"""Time accounting and reports for scripts/profile_ladder.py."""

from __future__ import annotations

import argparse
import ast
import json
import pkgutil
from pathlib import Path

import pytest

from scripts import profile_ladder as script

CORE = "/repo/farm/core/agent/core.py"
LOOP = ["<module> (/repo/scripts/profile_ladder.py:1)", "run_simulation (/repo/farm/core/simulation.py:739)"]
STEP = [*LOOP, f"act ({CORE}:747)", f"step ({CORE}:603)"]


class FakeClock:
    """A clock that moves only when told to."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def spend(self, seconds: float) -> None:
        self.now += seconds


class FakeProbe:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def start(self, window: str) -> None:
        self.calls.append(("start", window))

    def stop(self, window: str) -> None:
        self.calls.append(("stop", window))

    def close(self) -> None:
        self.calls.append(("close", ""))


def test_time_goes_to_the_innermost_part_and_adds_up_to_the_step():
    clock = FakeClock()
    recorder = script.Recorder(clock=clock)
    query = recorder.timed(lambda: clock.spend(2), "spatial")

    def _observe():
        clock.spend(3)
        query()
        clock.spend(1)

    observe = recorder.timed(_observe, "perception")
    clock.spend(10)
    recorder.begin_step(5)
    clock.spend(0.5)
    observe()
    recorder.end_step()
    recorder.close()

    assert recorder.steps == [{"other": 0.5, "perception": 4, "spatial": 2}]
    assert recorder.population == [5]
    assert recorder.outside["other"] == 10


def test_a_part_that_raises_is_still_closed():
    clock = FakeClock()
    recorder = script.Recorder(clock=clock)

    def _fail():
        clock.spend(1)
        raise ValueError

    recorder.begin_step(1)
    with pytest.raises(ValueError):
        recorder.timed(_fail, "births")()
    clock.spend(2)
    recorder.end_step()

    assert recorder.steps == [{"births": 1, "other": 2}]


def test_a_step_that_never_ended_is_dropped():
    recorder = script.Recorder(clock=FakeClock())
    recorder.begin_step(2)
    recorder.end_step()
    recorder.begin_step(0)
    recorder.close()

    assert len(recorder.steps) == len(recorder.population) == 1


def test_the_probe_follows_the_windows():
    probe = FakeProbe()
    recorder = script.Recorder({"early": (1, 2), "late": (2, 3)}, probe, probe_setup=True, clock=FakeClock())
    for _ in range(3):
        recorder.begin_step(1)
        recorder.end_step()

    assert probe.calls == [
        ("start", "setup"),
        ("stop", "setup"),
        ("start", "early"),
        ("stop", "early"),
        ("start", "late"),
        ("stop", "late"),
    ]


@pytest.mark.parametrize(
    ("frames", "part"),
    [
        (LOOP, "other"),
        (STEP, "agent"),
        ([*STEP, f"_create_observation ({CORE}:754)", "zeros (/lib/torch/functional.py:9)"], "perception"),
        # Newer py-spy versions write the class as well.
        ([*STEP, f"AgentCore._create_observation ({CORE}:754)"], "perception"),
        (
            [*STEP, f"_create_observation ({CORE}:754)", "get_nearby (/repo/farm/core/spatial/index.py:946)"],
            "spatial",
        ),
        # Three different classes have an ``update``. The file tells them apart.
        ([*LOOP, "update (/repo/farm/core/environment.py:1144)"], "environment"),
        ([*STEP, "update (/repo/farm/core/agent/behaviors/learning.py:129)"], "training"),
        ([*STEP, "update (/lib/hashlib.py:1)"], "agent"),
        ([*LOOP, "_on_step_end (/repo/farm/runners/intrinsic_evolution_experiment.py:1095)"], "telemetry"),
        # Restoring a colony writes to the database too, but that is not step time.
        (["_execute_in_transaction (/repo/farm/database/database.py:689)"], None),
    ],
)
def test_a_sampled_stack_belongs_to_its_innermost_part(frames, part):
    assert script.part_of_stack(frames) == part


def test_samples_are_added_up_across_files(tmp_path):
    for name, count in (("a", 2), ("b", 3)):
        lines = [f"{';'.join(STEP)} {count}", f"{';'.join(LOOP)} 1", "run (/lib/threading.py:1) 50"]
        (tmp_path / name).write_text("\n".join(lines) + "\n", encoding="utf-8")

    assert script.count_samples([tmp_path / "a", tmp_path / "b"]) == {"agent": 5, "other": 2}


def test_default_windows_leave_out_the_step_that_writes_the_checkpoint():
    assert script.default_windows(3000) == {"early": (100, 300), "late": (2799, 2999)}


@pytest.mark.parametrize("text", ["early", "early=5", "early=9:3", "=1:2"])
def test_a_bad_window_is_refused(text):
    with pytest.raises(argparse.ArgumentTypeError):
        script.parse_window(text)


def _result(mode: str, step_ms: list[float], *, population: int = 4, parts: dict[str, float] | None = None) -> dict:
    """Return a saved result with one two-step run for each entry of ``step_ms``."""
    runs = [
        {
            "wall_seconds": 10.0,
            "setup_seconds": 6.0,
            "after_seconds": 1.0,
            "phases": {"load_checkpoint_payload": 1.0, "restore_environment_from_checkpoint": 4.0},
            "population": [population] * 2,
            "step_seconds": [ms / 1000] * 2,
            "parts": parts and {part: [parts.get(part, 0.0)] * 2 for part in script.PARTS},
            "files": {},
        }
        for ms in step_ms
    ]
    versions = {"git_sha": "abc", "python_version": "3.12", "torch_version": "2", "cpu": "cpu", "cpu_count": 4}
    return {
        "scenario": "newborn",
        "world": "patchy",
        "seed": 1,
        "mode": mode,
        "windows": {"steps": [0, 2]},
        "runs": runs,
        "metadata": versions,
    }


def test_the_report_uses_medians_for_time_and_the_timers_for_shares(tmp_path):
    timed = _result("time", [100, 120, 400])
    split = _result("parts", [126], parts={"training": 0.0945, "perception": 0.0315})
    for result in (timed, split):
        (tmp_path / f"{result['mode']}.json").write_text(json.dumps(result), encoding="utf-8")

    report = script.build_report(tmp_path)

    assert "| Steps (0 to 1) | 4.0 | 120.0 (100.0 to 400.0) | 30.00 |" in report
    assert "| Training, with storing experience | 75.0% | 94.50 |" in report
    assert "| Perception and observations | 25.0% | 31.50 |" in report
    assert "Steps took +5.0% with the timers on" in report
    assert "| Rebuild the world and its agents | 4.00 (4.00 to 4.00) | 40.0% |" in report
    assert "| 2 steps | 3.00 (3.00 to 3.00) | 30.0% |" in report
    assert "The runs differ" not in report


def test_the_report_says_when_runs_do_not_match(tmp_path):
    for result in (_result("time", [100]), _result("parts", [100], population=5, parts={"other": 0.1})):
        (tmp_path / f"{result['mode']}.json").write_text(json.dumps(result), encoding="utf-8")

    assert "The runs differ" in script.build_report(tmp_path)


def _replaced_functions() -> dict[str, object]:
    """Return every engine function the profiler swaps out while it watches."""
    names = [f"{module}:{qualname}" for _part, module, qualname in script.BOUNDARIES]
    names += ["farm.core.environment:Environment.begin_agent_step", f"{script.EXPERIMENT_MODULE}:run_simulation"]
    names += [f"{script.LADDER_MODULE}:{name}" for name in ("run_simulation", *script.PHASES)]
    return {name: pkgutil.resolve_name(name) for name in names}


def test_watching_a_real_colony_changes_nothing(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("tianshou")
    from farm.runners import inheritance_ladder as ladder

    # Well-fed founders breed within a few steps, so a short colony has births.
    monkeypatch.setattr(ladder, "FOUNDER_FOOD", 40)
    before = _replaced_functions()
    out, colony = tmp_path / "out", tmp_path / "colony"
    grow = ["colony", "--world", "patchy", "--seed", "11", "--steps", "48", "--environment", "testing"]
    grow += ["--founders", "6", "--max-population", "10", "--out", str(out)]

    assert script.main([*grow, "--mode", "time", "--keep-colony", str(colony)]) == 0
    assert script.main([*grow, "--mode", "parts"]) == 0
    assert script.main(["newborn", "--colony", str(colony), "--steps", "3", "--mode", "parts", "--out", str(out)]) == 0

    plain, split, newborn = (
        json.loads((out / f"{name}.json").read_text(encoding="utf-8"))["runs"][0]
        for name in ("colony_patchy_time", "colony_patchy_parts", "newborn_patchy_parts")
    )
    assert len(plain["step_seconds"]) == 48
    assert plain["population"] == split["population"]
    # Every engine boundary that a short colony must cross was seen.
    for part in ("perception", "action", "training", "database", "spatial", "births", "environment", "agent"):
        assert sum(split["parts"][part]) > 0, part
    assert sum(map(sum, split["parts"].values())) == pytest.approx(sum(split["step_seconds"]), rel=1e-3)
    assert len(newborn["step_seconds"]) == 3
    assert set(newborn["phases"]) == set(script.PHASES)
    assert _replaced_functions() == before
    assert "### Newborn, patchy, seed 11" in script.build_report(out)


def test_every_timed_method_exists():
    """A renamed method must fail here, not quietly move its time to another part."""
    root = Path(script.__file__).resolve().parents[1]
    for boundary in script.BOUNDARIES:
        class_name, method = boundary.qualname.split(".")
        tree = ast.parse((root / f"{boundary.module.replace('.', '/')}.py").read_text(encoding="utf-8"))
        body = next(node.body for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
        assert method in {node.name for node in body if isinstance(node, ast.FunctionDef)}, boundary.qualname
