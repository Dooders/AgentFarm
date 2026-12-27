#!/usr/bin/env python3
"""Cross-commit simulation fingerprint.

Runs ``run_simulation`` and records SHA-256 hashes of an extended state snapshot
at several steps. Compare the printed hashes from two checkouts on the same
machine; do not treat them as golden values across machines or library versions.

The snapshot starts from the fields captured by
``tests.test_deterministic.capture_simulation_state`` and adds learned policy
weights plus ``random``, NumPy, and torch generator state.

Usage:
    PYTHONHASHSEED=0 python -m scripts.fingerprint_simulation
    PYTHONHASHSEED=0 python -m scripts.fingerprint_simulation --json
    PYTHONHASHSEED=0 python -m scripts.ci.cross_commit_fingerprint --base origin/dev
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]


def bind_local_checkout() -> None:
    """Prefer this checkout over an editable install that points at another tree.

    A setuptools editable install registers a MetaPathFinder that otherwise
    always loads the original tree. Call this only from the CLI. Importing the
    module must not rewrite ``sys.path`` or ``sys.meta_path``.
    """
    repo_root = str(_REPO_ROOT)
    if sys.path[:1] != [repo_root]:
        sys.path.insert(0, repo_root)
    sys.meta_path[:] = [
        finder
        for finder in sys.meta_path
        if "editable" not in getattr(type(finder), "__module__", "").lower()
        and "editable" not in type(finder).__name__.lower()
    ]


# Bind before importing farm, and only for ``python -m scripts.fingerprint_simulation``.
if __name__ == "__main__":
    bind_local_checkout()

import numpy as np  # noqa: E402
import torch  # noqa: E402

import farm  # noqa: E402
from farm.config import SimulationConfig  # noqa: E402
from farm.core.simulation import run_simulation  # noqa: E402
from farm.utils.logging.config import configure_logging  # noqa: E402

DEFAULT_SEEDS = (11, 22, 33)
# 40 steps is past the replay-buffer warmup, so training-on and training-off diverge.
DEFAULT_STEPS = 40
DEFAULT_SNAPSHOT_STEPS = (1, 20, 40)
DEFAULT_ENVIRONMENT = "development"
LARGER_POPULATION = 60


def canonicalize(value: Any) -> Any:
    """Convert a snapshot value into a JSON-stable structure for hashing."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return {"__float__": value.hex()}
    if isinstance(value, bytes):
        return {"__bytes__": value.hex()}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return canonicalize(value.item())
    if isinstance(value, np.ndarray):
        contiguous = np.ascontiguousarray(value)
        return {
            "__ndarray__": True,
            "dtype": str(contiguous.dtype),
            "shape": list(contiguous.shape),
            "sha256": hashlib.sha256(contiguous.tobytes()).hexdigest(),
        }
    if torch.is_tensor(value):
        tensor = value.detach().cpu().contiguous()
        return {
            "__tensor__": True,
            "dtype": str(tensor.dtype),
            "shape": list(tensor.shape),
            "sha256": hashlib.sha256(tensor.numpy().tobytes()).hexdigest(),
        }
    if isinstance(value, Mapping):
        return {str(key): canonicalize(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [canonicalize(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [canonicalize(item) for item in sorted(value, key=repr)]
    return {"__repr__": repr(value)}


def hash_snapshot(snapshot: Mapping[str, Any]) -> str:
    """Return the SHA-256 hex digest of a canonicalized snapshot."""
    payload = json.dumps(canonicalize(snapshot), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def capture_rng_state() -> Dict[str, Any]:
    """Capture Python, NumPy, and torch random generator state."""
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "torch_cuda": None,
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _policy_weights(agent: Any) -> Optional[Dict[str, Any]]:
    decision_module = getattr(getattr(agent, "behavior", None), "decision_module", None)
    algorithm = getattr(decision_module, "algorithm", None) if decision_module is not None else None
    getter = getattr(algorithm, "get_model_state", None) if algorithm is not None else None
    if not callable(getter):
        return None
    model_state = getter()
    if not isinstance(model_state, dict):
        return {"model_state": model_state}
    weights = model_state.get("policy_state_dict", model_state)
    return {
        "algorithm_name": model_state.get("algorithm_name"),
        "policy_state_dict": weights,
    }


def capture_fingerprint_state(environment: Any) -> Dict[str, Any]:
    """Capture world state, policy weights, and RNG state for fingerprinting."""
    state: Dict[str, Any] = {
        "time": environment.time,
        "agents": [],
        "resources": [],
        "spatial_index_state": None,
        "rng": capture_rng_state(),
    }

    if hasattr(environment, "spatial_index") and environment.spatial_index:
        try:
            agent_positions = []
            for agent in sorted(environment._agent_objects.values(), key=lambda a: a.agent_id):
                agent_positions.append({"agent_id": agent.agent_id, "position": agent.position})
            state["spatial_index_state"] = agent_positions
        except Exception:
            state["spatial_index_state"] = None

    for agent in sorted(environment._agent_objects.values(), key=lambda a: a.agent_id):
        agent_state: Dict[str, Any] = {
            "id": agent.agent_id,
            "type": agent.agent_type,
            "position": agent.position,
            "resource_level": agent.resource_level,
            "alive": agent.alive,
            "generation": agent.generation,
            "components": {},
            "action_history": [],
            "policy": _policy_weights(agent),
        }

        if hasattr(agent, "_components"):
            for name, component in agent._components.items():
                if name == "combat":
                    agent_state["components"][name] = {
                        "health": component.health,
                        "is_defending": component.is_defending,
                        "defense_timer": component.defense_timer,
                    }
                elif name == "resource":
                    agent_state["components"][name] = {
                        "level": getattr(component, "level", None),
                        "starvation_counter": getattr(component, "starvation_counter", None),
                    }
                elif name == "movement":
                    agent_state["components"][name] = {
                        "target_position": getattr(component, "target_position", None),
                        "last_position": getattr(component, "last_position", None),
                    }
                elif name == "reproduction":
                    agent_state["components"][name] = {
                        "offspring_created": getattr(component, "offspring_created", None),
                        "reproduction_cooldown": getattr(component, "reproduction_cooldown", None),
                    }

        if hasattr(agent, "behavior") and hasattr(agent.behavior, "action_history"):
            agent_state["action_history"] = list(agent.behavior.action_history)[-10:]

        state["agents"].append(agent_state)

    for resource in sorted(environment.resources, key=lambda r: r.resource_id):
        state["resources"].append(
            {
                "id": resource.resource_id,
                "position": resource.position,
                "amount": resource.amount,
            }
        )

    return state


def _git_commit() -> Optional[str]:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=_REPO_ROOT,
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        )
    except Exception:
        return None


def _build_config(
    *,
    environment_name: str,
    agents: Optional[int],
    train: bool,
) -> SimulationConfig:
    config = SimulationConfig.from_centralized_config(environment=environment_name)
    config.database.use_in_memory_db = True
    config.database.persist_db_on_completion = False
    if agents is not None:
        third = max(1, agents // 3)
        config.population.system_agents = third
        config.population.independent_agents = third
        config.population.control_agents = max(0, agents - 2 * third)
        config.population.max_population = max(agents * 2, 60)
    if not train:
        # Gene bounds cap rl_train_freq at 64, so disable updates the same way
        # ``scripts.profile_step_loop --no-train`` does.
        config.learning.training_frequency = 64
    return config


@contextmanager
def _patched_no_training(enabled: bool) -> Iterator[None]:
    if not enabled:
        yield
        return

    from farm.core.decision.algorithms.tianshou import TianshouWrapper

    original_should_train = TianshouWrapper.should_train
    original_training_enabled = getattr(TianshouWrapper, "training_enabled", True)

    def _no_train(self) -> bool:
        return False

    TianshouWrapper.should_train = _no_train
    TianshouWrapper.training_enabled = False
    try:
        yield
    finally:
        TianshouWrapper.should_train = original_should_train
        TianshouWrapper.training_enabled = original_training_enabled


def default_scenarios(seeds: Sequence[int] = DEFAULT_SEEDS) -> List[Dict[str, Any]]:
    """Return the default seed / training / population matrix."""
    if not seeds:
        raise ValueError("at least one seed is required")
    first_seed = int(seeds[0])
    scenarios: List[Dict[str, Any]] = [
        {
            "name": f"seed{int(seed)}-train",
            "seed": int(seed),
            "train": True,
            "agents": None,
        }
        for seed in seeds
    ]
    scenarios.append(
        {
            "name": f"seed{first_seed}-no-train",
            "seed": first_seed,
            "train": False,
            "agents": None,
        }
    )
    scenarios.append(
        {
            "name": f"seed{first_seed}-train-pop{LARGER_POPULATION}",
            "seed": first_seed,
            "train": True,
            "agents": LARGER_POPULATION,
        }
    )
    return scenarios


def run_scenario(
    *,
    scenario: Mapping[str, Any],
    environment_name: str,
    steps: int,
    snapshot_steps: Sequence[int],
) -> Dict[str, Any]:
    """Run one scenario and return hashes at the requested steps."""
    config = _build_config(
        environment_name=environment_name,
        agents=scenario.get("agents"),
        train=bool(scenario["train"]),
    )
    seed = int(scenario["seed"])
    config.seed = seed
    hashes: Dict[str, str] = {}
    wanted = {step for step in snapshot_steps if 1 <= step <= steps}

    def on_step_end(environment: Any, step_index: int) -> None:
        step_number = step_index + 1
        if step_number in wanted:
            hashes[str(step_number)] = hash_snapshot(capture_fingerprint_state(environment))

    with _patched_no_training(enabled=not bool(scenario["train"])):
        env = run_simulation(
            num_steps=steps,
            config=config,
            path=None,
            save_config=False,
            seed=seed,
            disable_console_logging=True,
            on_step_end=on_step_end,
        )
    try:
        final_hash = hash_snapshot(capture_fingerprint_state(env))
    finally:
        env.cleanup()

    missing = sorted(wanted - {int(step) for step in hashes})
    if missing:
        raise RuntimeError(f"Scenario {scenario['name']} missed snapshot steps: {missing}")

    return {
        "name": scenario["name"],
        "seed": seed,
        "train": bool(scenario["train"]),
        "agents": scenario.get("agents"),
        "environment": environment_name,
        "steps": steps,
        "snapshot_hashes": hashes,
        "final_hash": final_hash,
    }


def build_report(
    *,
    environment_name: str,
    steps: int,
    snapshot_steps: Sequence[int],
    scenarios: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Run every scenario and assemble the fingerprint report."""
    results = [
        run_scenario(
            scenario=scenario,
            environment_name=environment_name,
            steps=steps,
            snapshot_steps=snapshot_steps,
        )
        for scenario in scenarios
    ]
    return {
        "farm_file": str(Path(farm.__file__).resolve()),
        "commit": _git_commit(),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "repo_root": str(_REPO_ROOT),
        "scenarios": results,
    }


def _parse_int_list(raw: str) -> Tuple[int, ...]:
    values = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    if not values:
        raise argparse.ArgumentTypeError("expected a comma-separated list of integers")
    return values


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--environment", default=DEFAULT_ENVIRONMENT)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument(
        "--snapshot-steps",
        type=_parse_int_list,
        default=DEFAULT_SNAPSHOT_STEPS,
        help="Comma-separated 1-based steps to hash (default: 1,20,40)",
    )
    parser.add_argument(
        "--seeds",
        type=_parse_int_list,
        default=DEFAULT_SEEDS,
        help="Comma-separated seeds for the training-on scenarios (default: 11,22,33)",
    )
    parser.add_argument(
        "--scenario",
        action="append",
        dest="scenario_names",
        help="Run only the named default scenario; repeatable",
    )
    parser.add_argument("--json", action="store_true", help="Print the report as JSON")
    return parser.parse_args(argv)


def _select_scenarios(args: argparse.Namespace) -> List[Dict[str, Any]]:
    scenarios = default_scenarios(args.seeds)
    if args.scenario_names:
        wanted = set(args.scenario_names)
        selected = [scenario for scenario in scenarios if scenario["name"] in wanted]
        missing = sorted(wanted - {scenario["name"] for scenario in selected})
        if missing:
            known = ", ".join(scenario["name"] for scenario in scenarios)
            raise SystemExit(f"Unknown scenario(s): {', '.join(missing)}. Known: {known}")
        return selected
    return scenarios


def _print_human(report: Mapping[str, Any]) -> None:
    print(f"farm.__file__: {report['farm_file']}")
    print(f"commit: {report['commit']}")
    print(f"PYTHONHASHSEED: {report['pythonhashseed']}")
    print(f"repo_root: {report['repo_root']}")
    for scenario in report["scenarios"]:
        print()
        print(
            f"scenario {scenario['name']}: seed={scenario['seed']} "
            f"train={scenario['train']} agents={scenario['agents']} steps={scenario['steps']}"
        )
        for step, digest in scenario["snapshot_hashes"].items():
            print(f"  step {step}: {digest}")
        print(f"  final: {scenario['final_hash']}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable, "-m", "scripts.fingerprint_simulation", *(argv or sys.argv[1:])])

    configure_logging(disable_console=True)
    # run_simulation only hides tqdm when CI is set; fingerprint hashes do not
    # depend on that flag.
    os.environ.setdefault("CI", "1")

    args = parse_args(argv)
    if args.steps <= 0:
        raise SystemExit("--steps must be a positive integer")
    snapshot_steps = tuple(step for step in args.snapshot_steps if 1 <= step <= args.steps)
    if not snapshot_steps:
        snapshot_steps = (args.steps,)

    report = build_report(
        environment_name=args.environment,
        steps=args.steps,
        snapshot_steps=snapshot_steps,
        scenarios=_select_scenarios(args),
    )
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        _print_human(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
