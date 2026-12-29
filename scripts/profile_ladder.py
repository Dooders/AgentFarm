#!/usr/bin/env python3
"""Measure where a step's time goes on the dose ladder's own runs.

``scripts/profile_step_loop.py`` times a small 30x30 world. This script times the two
things the ladder spends its hours on, through the ladder's own code:

    python -m scripts.profile_ladder colony --world patchy --seed 1 --mode time --repeats 5 \\
        --out profiles --keep-colony profiles/colony_patchy
    python -m scripts.profile_ladder newborn --colony profiles/colony_patchy --mode time --repeats 5 --out profiles
    python -m scripts.profile_ladder report --results profiles

Each run has one of four modes. Nothing here changes what a run does, only how it is watched:

    time      only a clock at the start and end of each step. Use this for headline times.
    parts     a timer around each part of the step (see PARTS). Use this for shares.
    sample    py-spy looks at the stack 100 times a second. Checks the shares from outside.
    cprofile  every function call. Use this to see inside a part, never for headline times.

``parts`` and ``sample`` split a step by the same rule: time belongs to the innermost part
that is running. A spatial query made while building an observation counts as spatial index.

Runs use the ladder's process settings: one thread, no GPU and ``PYTHONHASHSEED=0``. The
script restarts itself with them if they are not set.
"""

from __future__ import annotations

import argparse
import cProfile
import ctypes
import functools
import gc
import importlib
import json
import os
import pstats
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.profile_step_loop import _collect_runtime_metadata, print_top  # noqa: E402

LADDER_ENV = {
    "PYTHONHASHSEED": "0",
    "CUDA_VISIBLE_DEVICES": "",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}
MODES = ("time", "parts", "sample", "cprofile")
SAMPLE_RATE = 100

OTHER = "other"
TELEMETRY = "telemetry"
GARBAGE = "garbage"
PARTS = {
    "perception": "Perception and observations",
    "action": "Action choice",
    "training": "Training, with storing experience",
    "database": "Database writes",
    "spatial": "Spatial index",
    "births": "Births",
    "deaths": "Deaths",
    "environment": "Environment update",
    "agent": "Rest of the agent step",
    TELEMETRY: "Run telemetry",
    GARBAGE: "Garbage collection",
    OTHER: "Rest of the loop",
}


class Boundary(NamedTuple):
    """A method whose time, less that of any boundary inside it, belongs to ``part``."""

    part: str
    module: str
    qualname: str


BOUNDARIES = (
    Boundary("perception", "farm.core.agent.core", "AgentCore._create_observation"),
    Boundary("action", "farm.core.agent.behaviors.learning", "LearningAgentBehavior.decide_action"),
    Boundary("training", "farm.core.agent.behaviors.learning", "LearningAgentBehavior.update"),
    Boundary("training", "farm.core.agent.core", "AgentCore.train_learning_if_ready"),
    Boundary("training", "farm.core.agent.core", "AgentCore._train_terminal_transition"),
    # Builds the row for every agent and resource, then writes them (#1085).
    Boundary("database", "farm.core.metrics_tracker", "MetricsTracker.update_metrics"),
    Boundary("database", "farm.database.data_logging", "DataLogger.log_agent_action"),
    Boundary("database", "farm.database.data_logging", "DataLogger.log_health_incident"),
    Boundary("database", "farm.database.data_logging", "DataLogger.log_agents_batch"),
    Boundary("database", "farm.database.data_logging", "DataLogger.flush_if_needed"),
    Boundary("database", "farm.database.data_logging", "DataLogger.flush_all_buffers"),
    Boundary("database", "farm.database.database", "SimulationDatabase._execute_in_transaction"),
    Boundary("spatial", "farm.core.spatial.index", "SpatialIndex.get_nearby"),
    Boundary("spatial", "farm.core.spatial.index", "SpatialIndex.get_nearest"),
    Boundary("spatial", "farm.core.spatial.index", "SpatialIndex.update"),
    Boundary("spatial", "farm.core.spatial.index", "SpatialIndex.set_references"),
    Boundary("births", "farm.core.agent.core", "AgentCore.reproduce"),
    Boundary("deaths", "farm.core.agent.core", "AgentCore.terminate"),
    Boundary("environment", "farm.core.environment", "Environment.update"),
    Boundary("agent", "farm.core.agent.core", "AgentCore.step"),
)
STEP_LOOP = ("farm/core/simulation.py", "run_simulation")
# The step hooks are nested functions, so they are timed where run_simulation calls them.
STEP_HOOKS = {
    ("farm/runners/intrinsic_evolution_experiment.py", "_on_step_end"): TELEMETRY,
    ("farm/runners/inheritance_ladder.py", "_on_step_end"): TELEMETRY,
}

EXPERIMENT_MODULE = "farm.runners.intrinsic_evolution_experiment"
LADDER_MODULE = "farm.runners.inheritance_ladder"
# Newborn runs only. Timed whole, whatever part the work inside belongs to.
PHASES = {
    "load_checkpoint_payload": "Read the checkpoint file",
    "restore_environment_from_checkpoint": "Rebuild the world and its agents",
}


class Recorder:
    """Splits a run into steps, and each step into parts.

    Every moment is charged to exactly one part, so a step's parts add up to its length.
    ``probe`` is told when each window of steps opens and closes. With ``probe_setup``
    it also gets a window named ``setup``, which ends at the first step.
    """

    def __init__(
        self,
        windows: dict[str, tuple[int, int]] | None = None,
        probe: Any = None,
        *,
        probe_setup: bool = False,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.steps: list[dict[str, float]] = []
        self.population: list[int] = []
        self.phases: dict[str, float] = {}
        self.outside: dict[str, float] = defaultdict(float)
        self.first_step_at: float | None = None
        self.last_step_at: float | None = None
        self._windows = windows or {}
        self._probe = probe
        self._probe_setup = probe_setup and probe is not None
        if self._probe_setup:
            probe.start("setup")
        self._clock = clock
        self._totals = self.outside
        self._stack = [OTHER]
        self._last = clock()

    def _charge(self) -> float:
        now = self._clock()
        self._totals[self._stack[-1]] += now - self._last
        self._last = now
        return now

    def push(self, part: str) -> None:
        self._charge()
        self._stack.append(part)

    def pop(self) -> None:
        self._charge()
        self._stack.pop()

    def begin_step(self, population: int) -> None:
        index = len(self.steps)
        if index == 0 and self._probe_setup:
            self._probe.stop("setup")
        for name, (start, _stop) in self._windows.items():
            if index == start and self._probe is not None:
                self._probe.start(name)
        now = self._charge()
        if self.first_step_at is None:
            self.first_step_at = now
        self.population.append(population)
        self._totals = defaultdict(float)

    def end_step(self) -> None:
        self.last_step_at = self._charge()
        self.steps.append(dict(self._totals))
        self._totals = self.outside
        for name, (_start, stop) in self._windows.items():
            if len(self.steps) == stop and self._probe is not None:
                self._probe.stop(name)

    def close(self) -> None:
        """Stop any probe that is still running, and drop a step that never ended.

        The loop opens a step before it finds that everyone has died, and then leaves it.
        """
        self._charge()
        del self.population[len(self.steps) :]
        if self._probe is not None:
            self._probe.close()

    def timed(self, function: Callable[..., Any], part: str) -> Callable[..., Any]:
        @functools.wraps(function)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            self.push(part)
            try:
                return function(*args, **kwargs)
            finally:
                self.pop()

        return wrapper

    def phase(self, function: Callable[..., Any], name: str) -> Callable[..., Any]:
        @functools.wraps(function)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            start = self._clock()
            try:
                return function(*args, **kwargs)
            finally:
                self.phases[name] = self.phases.get(name, 0.0) + self._clock() - start

        return wrapper


@contextmanager
def watch(recorder: Recorder, *, parts: bool) -> Iterator[None]:
    """Attach ``recorder`` to the engine for the length of the block, then undo it."""
    replaced: list[tuple[Any, str, Any]] = []

    def replace(owner: Any, name: str, wrap: Callable[[Any], Any]) -> None:
        # vars(), not getattr: a renamed or inherited method must fail here, not be missed.
        original = vars(owner)[name]
        replaced.append((owner, name, original))
        setattr(owner, name, wrap(original))

    def wrap_begin(original: Any) -> Any:
        @functools.wraps(original)
        def begin_agent_step(environment: Any) -> None:
            recorder.begin_step(len(environment.alive_agent_objects))
            original(environment)

        return begin_agent_step

    def wrap_run(original: Any) -> Any:
        @functools.wraps(original)
        def run_simulation(*args: Any, on_step_end: Any = None, **kwargs: Any) -> Any:
            timed_hook = recorder.timed(on_step_end, TELEMETRY) if on_step_end is not None else None

            def step_ended(environment: Any, step: int) -> None:
                if timed_hook is not None:
                    timed_hook(environment, step)
                recorder.end_step()

            return original(*args, on_step_end=step_ended, **kwargs)

        return run_simulation

    main_thread = threading.get_ident()

    def on_garbage(stage: str, _info: dict[str, int]) -> None:
        if threading.get_ident() == main_thread:
            if stage == "start":
                recorder.push(GARBAGE)
            else:
                recorder.pop()

    ladder = importlib.import_module(LADDER_MODULE)
    try:
        replace(importlib.import_module("farm.core.environment").Environment, "begin_agent_step", wrap_begin)
        for module in (importlib.import_module(EXPERIMENT_MODULE), ladder):
            replace(module, "run_simulation", wrap_run)
        for name in PHASES:
            replace(ladder, name, functools.partial(recorder.phase, name=name))
        if parts:
            for part, module_name, qualname in BOUNDARIES:
                class_name, method = qualname.split(".")
                owner = getattr(importlib.import_module(module_name), class_name)
                replace(owner, method, functools.partial(recorder.timed, part=part))
            gc.callbacks.append(on_garbage)
        yield
    finally:
        if on_garbage in gc.callbacks:
            gc.callbacks.remove(on_garbage)
        for owner, name, original in reversed(replaced):
            setattr(owner, name, original)


class CallProfiler:
    """Runs cProfile over each window and saves one ``.prof`` file for it."""

    def __init__(self, prefix: Path) -> None:
        self.files: dict[str, str] = {}
        self._prefix = prefix
        self._active: dict[str, cProfile.Profile] = {}

    def start(self, window: str) -> None:
        self._active[window] = profiler = cProfile.Profile()
        profiler.enable()

    def stop(self, window: str) -> None:
        profiler = self._active.pop(window)
        profiler.disable()
        path = Path(f"{self._prefix}_{window}.prof")
        profiler.dump_stats(path)
        self.files[window] = path.name

    def close(self) -> None:
        for window in list(self._active):
            self.stop(window)


class StackSampler:
    """Points py-spy at this process for the length of each window."""

    def __init__(self, prefix: Path) -> None:
        if shutil.which("py-spy") is None:
            raise SystemExit("--mode sample needs py-spy: pip install py-spy")
        self.files: dict[str, str] = {}
        self._prefix = prefix
        self._active: dict[str, subprocess.Popen[bytes]] = {}
        if sys.platform == "linux":
            # Linux lets a process be watched only by its parent. Allow our own child too.
            pr_set_ptracer, any_process = 0x59616D61, ctypes.c_ulong(-1)
            ctypes.CDLL(None).prctl(pr_set_ptracer, any_process, 0, 0, 0)

    def start(self, window: str) -> None:
        path = Path(f"{self._prefix}_{window}.stacks.txt")
        command = ["py-spy", "record", "--pid", str(os.getpid()), "--rate", str(SAMPLE_RATE)]
        command += ["--full-filenames", "--format", "raw", "--output", str(path)]
        self._active[window] = subprocess.Popen(command)
        self.files[window] = path.name

    def stop(self, window: str) -> None:
        sampler = self._active.pop(window)
        sampler.send_signal(signal.SIGINT)
        sampler.wait(timeout=60)
        if not (self._prefix.parent / self.files[window]).is_file():
            raise RuntimeError(f"py-spy wrote nothing for {window} (exit code {sampler.returncode}).")

    def close(self) -> None:
        for window in list(self._active):
            self.stop(window)


# The part each function opens on a sampled stack, by source file and name.
FUNCTION_PARTS = {
    STEP_LOOP: OTHER,
    **STEP_HOOKS,
    **{(module.replace(".", "/") + ".py", qualname.split(".")[1]): part for part, module, qualname in BOUNDARIES},
}
_FRAME = re.compile(r"^(?P<name>.+) \((?P<file>[^()]*?)(?::\d+)?\)$")


def part_of_stack(frames: Iterable[str]) -> str | None:
    """Return the innermost part on a py-spy stack, or ``None`` outside the step loop.

    ``frames`` runs from the outermost call to the innermost, as py-spy writes it.
    """
    part = None
    for frame in frames:
        match = _FRAME.match(frame)
        if match is None:
            continue
        # Some py-spy versions write Class.method, others only the method.
        name = match["name"].rsplit(".", 1)[-1]
        for (source, function), opened in FUNCTION_PARTS.items():
            if function == name and match["file"].endswith(source) and (part is not None or opened == OTHER):
                part = opened
    return part


def count_samples(paths: Iterable[Path]) -> dict[str, int]:
    """Add up py-spy's samples by part. Samples outside the step loop are left out."""
    counts: dict[str, int] = defaultdict(int)
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            stack, _space, count = line.rpartition(" ")
            part = part_of_stack(stack.split(";"))
            if part is not None:
                counts[part] += int(count)
    return dict(counts)


def _make_probe(mode: str, prefix: Path) -> Any:
    return {"cprofile": CallProfiler, "sample": StackSampler}.get(mode, lambda _prefix: None)(prefix)


def _run_watched(
    run: Callable[[], Any], *, mode: str, windows: dict[str, tuple[int, int]], prefix: Path, probe_setup: bool = False
) -> dict[str, Any]:
    """Call ``run`` once under ``mode`` and return its timings."""
    # Start every repeat with the last one's leftovers already cleared.
    gc.collect()
    probe = _make_probe(mode, prefix)
    with watch(recorder := Recorder(windows, probe, probe_setup=probe_setup), parts=mode == "parts"):
        started = time.perf_counter()
        try:
            run()
        finally:
            ended = time.perf_counter()
            recorder.close()
    if not recorder.steps:
        raise RuntimeError("The run ended before its first step.")
    return {
        "wall_seconds": ended - started,
        "setup_seconds": recorder.first_step_at - started,
        "after_seconds": ended - recorder.last_step_at,
        "phases": recorder.phases,
        "population": recorder.population,
        "step_seconds": [round(sum(step.values()), 7) for step in recorder.steps],
        "parts": (
            {part: [round(step.get(part, 0.0), 7) for step in recorder.steps] for part in PARTS}
            if mode == "parts"
            else None
        ),
        "files": probe.files if probe is not None else {},
    }


def _cpu_name() -> str | None:
    try:
        lines = Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    return next((line.split(":", 1)[1].strip() for line in lines if line.startswith("model name")), None)


def _save(out: Path, name: str, result: dict[str, Any]) -> None:
    result["metadata"] = {**_collect_runtime_metadata(), "cpu": _cpu_name(), "cpu_count": os.cpu_count()}
    path = out / f"{name}.json"
    path.write_text(json.dumps(result), encoding="utf-8")
    print(f"Saved {path}")
    for run in result["runs"]:
        for window, file_name in run["files"].items():
            if file_name.endswith(".prof"):
                stats = pstats.Stats(str(out / file_name))
                total = sum(row[2] for row in stats.stats.values())
                print(f"\n=== {name}, {window} ===")
                print_top(stats, "cumulative", 45, total)
                print_top(stats, "tottime", 30, total)


def parse_window(text: str) -> tuple[str, tuple[int, int]]:
    """Read ``NAME=START:STOP``. Steps count from 0 and STOP is not included."""
    match = re.fullmatch(r"(\w+)=(\d+):(\d+)", text)
    if match is None or int(match[2]) >= int(match[3]):
        raise argparse.ArgumentTypeError(f"expected NAME=START:STOP with START before STOP, got {text!r}")
    return match[1], (int(match[2]), int(match[3]))


def default_windows(steps: int) -> dict[str, tuple[int, int]]:
    """Return an early and a late window for a colony of ``steps`` steps.

    The last step is left out because the colony's checkpoint is written during it.
    """
    length = max(1, min(200, (steps - 1) // 3))
    start = min(100, length)
    return {"early": (start, start + length), "late": (steps - 1 - length, steps - 1)}


def run_colony(args: argparse.Namespace) -> int:
    from farm.runners.inheritance_ladder import ColonySettings, run_donor_colony

    optional = {"founders": args.founders, "max_population": args.max_population, "environment": args.environment}
    settings = ColonySettings(
        world=args.world,
        seed=args.seed,
        num_steps=args.steps,
        **{name: value for name, value in optional.items() if value is not None},
    )
    windows = dict(args.window) if args.window else default_windows(args.steps)
    late = sorted(name for name, (_start, stop) in windows.items() if stop > args.steps)
    if late:
        raise SystemExit(f"These windows end after step {args.steps}: {', '.join(late)}")
    if args.keep_colony is not None and args.keep_colony.exists():
        raise SystemExit(f"{args.keep_colony} already exists. Use a new directory.")
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"colony_{args.world}_{args.mode}"
    runs = []
    for repeat in range(args.repeats):
        with tempfile.TemporaryDirectory(dir=args.out) as scratch:
            keep = args.keep_colony is not None and repeat == args.repeats - 1
            target = args.keep_colony if keep else Path(scratch) / "colony"
            runs.append(
                _run_watched(
                    functools.partial(run_donor_colony, settings, target),
                    mode=args.mode,
                    windows=windows,
                    prefix=args.out / f"{name}_run{repeat + 1}",
                )
            )
        print(f"{name}, run {repeat + 1}: {runs[-1]['wall_seconds']:.1f} s", flush=True)
    result = {"scenario": "colony", "world": args.world, "seed": args.seed, "mode": args.mode}
    _save(args.out, name, {**result, "windows": windows, "runs": runs})
    return 0


def run_newborns(args: argparse.Namespace) -> int:
    from farm.runners.inheritance_ladder import ColonySettings, run_newborn

    colony = ColonySettings.read(args.colony)
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"newborn_{colony.world}_{args.mode}"
    windows = {"steps": (0, args.steps)}
    runs = []
    for repeat in range(args.repeats):
        runs.append(
            _run_watched(
                functools.partial(run_newborn, args.colony, args.colony, args.donor, args.start, steps=args.steps),
                mode=args.mode,
                windows=windows,
                prefix=args.out / f"{name}_run{repeat + 1}",
                # py-spy is only used to check the step's shares.
                probe_setup=args.mode == "cprofile",
            )
        )
        print(f"{name}, run {repeat + 1}: {runs[-1]['wall_seconds']:.1f} s", flush=True)
    result = {"scenario": "newborn", "world": colony.world, "seed": colony.seed, "mode": args.mode}
    _save(args.out, name, {**result, "start": args.start, "windows": windows, "runs": runs})
    return 0


def _median_and_range(values: list[float], digits: int) -> str:
    low, middle, high = (f"{value:.{digits}f}" for value in (min(values), statistics.median(values), max(values)))
    return middle if len(values) == 1 else f"{middle} ({low} to {high})"


def _row(cells: Iterable[str]) -> str:
    return f"| {' | '.join(cells)} |"


def _table(header: list[str], rows: Iterable[list[str]]) -> list[str]:
    return [_row(header), _row(["---", *["---:"] * (len(header) - 1)]), *map(_row, rows)]


def _ms_per_step(run: dict[str, Any], window: list[int]) -> float:
    return 1000 * statistics.fmean(run["step_seconds"][slice(*window)])


def _report_steps(modes: dict[str, dict[str, Any]], results: Path) -> list[str]:
    """Return the headline and share tables for one scenario."""
    windows = next(iter(modes.values()))["windows"]
    lines: list[str] = []
    timed = modes.get("time")
    if timed:
        rows = []
        for name, window in windows.items():
            speeds = [_ms_per_step(run, window) for run in timed["runs"]]
            living = statistics.fmean(timed["runs"][0]["population"][slice(*window)])
            rows.append(
                [
                    f"{name.capitalize()} ({window[0]} to {window[1] - 1})",
                    f"{living:.1f}",
                    _median_and_range(speeds, 1),
                    f"{statistics.median(speeds) / living:.2f}",
                ]
            )
        repeats = len(timed["runs"])
        lines += _table(
            ["Steps", "Living agents", f"ms per step, median of {repeats}", "ms per agent-step"],
            rows,
        )
        lines.append("")
    split, sampled = modes.get("parts"), modes.get("sample")
    if not split:
        return lines
    header, columns = ["Part"], []
    for name, window in windows.items():
        seconds = {part: sum(sum(run["parts"][part][slice(*window)]) for run in split["runs"]) for part in PARTS}
        total = sum(seconds.values())
        steps = sum(len(run["step_seconds"][slice(*window)]) for run in split["runs"])
        header += [f"{name.capitalize()}, share", f"{name.capitalize()}, ms per step"]
        columns.append({part: f"{value / total:.1%}" for part, value in seconds.items()})
        columns.append({part: f"{1000 * value / steps:.2f}" for part, value in seconds.items()})
        if sampled:
            counts = count_samples(results / run["files"][name] for run in sampled["runs"])
            samples = sum(counts.values())
            header.append(f"{name.capitalize()}, sampled")
            share = {part: f"{counts.get(part, 0) / samples:.1%}" if samples else "no samples" for part in PARTS}
            # py-spy sees the code that was interrupted, not the collector.
            columns.append({**share, GARBAGE: "not visible"})
    lines += _table(header, ([label, *(column[part] for column in columns)] for part, label in PARTS.items()))
    lines.append("")
    if timed:
        slower = [
            statistics.fmean(_ms_per_step(run, window) for run in split["runs"])
            / statistics.median(_ms_per_step(run, window) for run in timed["runs"])
            - 1
            for window in windows.values()
        ]
        lines += [f"Steps took {max(slower, key=abs):+.1%} with the timers on, against the headline.", ""]
    return lines


def _report_newborn_run(timed: dict[str, Any]) -> list[str]:
    """Return how one newborn run's time divides between restoring and stepping."""
    runs = timed["runs"]
    stages = {label: [run["phases"].get(name, 0.0) for run in runs] for name, label in PHASES.items()}
    stages["Rest of the setup (parent, newborn, settings)"] = [
        run["setup_seconds"] - sum(run["phases"].values()) for run in runs
    ]
    stages[f"{len(runs[0]['step_seconds'])} steps"] = [
        run["wall_seconds"] - run["setup_seconds"] - run["after_seconds"] for run in runs
    ]
    stages["After the last step"] = [run["after_seconds"] for run in runs]
    whole = [run["wall_seconds"] for run in runs]
    stages["Whole run"] = whole
    rows = [
        [label, _median_and_range(values, 2), f"{statistics.median(values) / statistics.median(whole):.1%}"]
        for label, values in stages.items()
    ]
    return [*_table(["Newborn run", f"Seconds, median of {len(runs)}", "Share"], rows), ""]


def build_report(results: Path) -> str:
    """Return every result in ``results`` as Markdown tables."""
    groups: dict[tuple[str, str, int], dict[str, dict[str, Any]]] = defaultdict(dict)
    for path in sorted(results.glob("*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        groups[result["scenario"], result["world"], result["seed"]][result["mode"]] = result
    if not groups:
        raise SystemExit(f"No results in {results}.")
    lines: list[str] = []
    for (scenario, world, seed), modes in groups.items():
        lines += [f"### {scenario.capitalize()}, {world}, seed {seed}", ""]
        if scenario == "newborn" and "time" in modes:
            lines += _report_newborn_run(modes["time"])
        lines += _report_steps(modes, results)
        if len({tuple(run["population"]) for result in modes.values() for run in result["runs"]}) > 1:
            lines += ["**The runs differ: living agents per step are not the same in all of them.**", ""]
    machines = {
        f"commit {meta['git_sha']}, {meta['cpu']} ({meta['cpu_count']} CPUs), Python {meta['python_version']}, "
        f"torch {meta['torch_version']}"
        for modes in groups.values()
        for meta in (result["metadata"] for result in modes.values())
    }
    return "\n".join([*lines, "Measured on: " + "; ".join(sorted(machines)) + "."]) + "\n"


def run_report(args: argparse.Namespace) -> int:
    print(build_report(args.results), end="")
    return 0


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    colony = commands.add_parser("colony", help="Grow a ladder colony and time its steps.")
    colony.add_argument("--world", required=True, choices=("patchy", "spread"))
    colony.add_argument("--seed", type=int, default=1)
    colony.add_argument("--steps", type=_positive, default=3000)
    colony.add_argument("--founders", type=_positive, help="Default: the ladder's.")
    colony.add_argument("--max-population", type=_positive, help="Default: the ladder's.")
    colony.add_argument("--environment", help="Base simulation config. Default: the ladder's.")
    colony.add_argument(
        "--window",
        type=parse_window,
        action="append",
        metavar="NAME=START:STOP",
        help="Steps to report, counted from 0, STOP not included. Repeat for more. Default: early and late.",
    )
    colony.add_argument("--keep-colony", type=Path, metavar="DIR", help="Keep the last colony here, for newborn runs.")
    colony.set_defaults(run=run_colony)

    newborn = commands.add_parser("newborn", help="Restore a finished colony and time one newborn run.")
    newborn.add_argument("--colony", type=Path, required=True, metavar="DIR")
    newborn.add_argument("--steps", type=_positive, default=50)
    newborn.add_argument("--start", default="dose_1", help="What the newborn inherits.")
    newborn.add_argument("--donor", default="most_trained", help="Which parent it has.")
    newborn.set_defaults(run=run_newborns)

    for command in (colony, newborn):
        command.add_argument("--mode", choices=MODES, default="time")
        command.add_argument("--repeats", type=_positive, default=1)
        command.add_argument("--out", type=Path, default=Path("simulations/profile_ladder"))

    report = commands.add_parser("report", help="Print the tables for a directory of results.")
    report.add_argument("--results", type=Path, required=True)
    report.set_defaults(run=run_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    if any(os.environ.get(name) != value for name, value in LADDER_ENV.items()):
        os.environ.update(LADDER_ENV)
        os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])
    sys.exit(main())
