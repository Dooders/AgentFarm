"""M5-F learning evaluation harness: four arms, probe metrics, JSON + table.

Arms: learning, weights_only (chromosome prior, Q ignored), no_learning
(zero gradient steps), random (uniform over the valid mask). Patches apply
only during a harness run. Probes are frozen early observations scored at
early/late checkpoints. #1239 seeds: 42, 7, 13, 21, 99. Primary endpoint:
mean step reward; secondary: alive count.

    PYTHONHASHSEED=0 python -m scripts.evaluate_dqn_learning --seeds 42,7 --steps 40
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from farm.config import SimulationConfig
from farm.core.action import registry_action_names
from farm.core.decision.algorithms.tianshou import TianshouWrapper
from farm.core.decision.decision import DecisionModule
from farm.core.simulation import run_simulation
from farm.stats import bootstrap_ci

ARMS: tuple[str, ...] = ("learning", "weights_only", "no_learning", "random")
PREREGISTERED_SEEDS: tuple[int, ...] = (42, 7, 13, 21, 99)
SCHEMA_VERSION = 1
SUMMARY_KEYS = (
    "greedy_agreement",
    "softmax_entropy",
    "probe_greedy_defend_share_early",
    "probe_greedy_defend_share_late",
    "replay_stores",
    "learn_steps",
    "trained_agent_fraction",
    "alive_count",
    "mean_step_reward",
)


def shannon_entropy(probs: np.ndarray) -> float:
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    p = p[p > 0]
    if p.size == 0:
        return 0.0
    p = p / p.sum()
    return float(-(p * np.log(p)).sum())


def masked_argmax(values: np.ndarray, mask: np.ndarray | None = None) -> int:
    scores = np.asarray(values, dtype=np.float64).reshape(-1).copy()
    if mask is not None:
        scores[~np.asarray(mask, dtype=bool)] = -np.inf
    if not np.isfinite(scores).any():
        valid = np.flatnonzero(mask) if mask is not None else np.arange(scores.size)
        return int(valid[0]) if valid.size else 0
    return int(np.argmax(scores))


def normalize_masked(weights: np.ndarray, mask: np.ndarray) -> np.ndarray:
    dist = np.asarray(weights, dtype=np.float64).reshape(-1) * mask.astype(np.float64)
    total = float(dist.sum())
    if total > 0.0 and np.isfinite(total):
        return dist / total
    out = np.zeros_like(dist)
    valid = int(mask.sum())
    out[mask] = (1.0 / valid) if valid else 0.0
    if valid == 0:
        out[:] = 1.0 / max(1, dist.size)
    return out


def action_share(indices: Sequence[int], n_actions: int, names: Sequence[str]) -> dict[str, float]:
    counts = np.bincount(np.asarray(list(indices), dtype=np.int64), minlength=n_actions)
    total = float(counts.sum())
    if total <= 0:
        return {name: 0.0 for name in names[:n_actions]}
    return {names[i]: float(counts[i] / total) for i in range(min(n_actions, len(names)))}


def _q_values(module: DecisionModule, state: Any) -> np.ndarray:
    state_np = module._normalize_state_for_algorithm(state)
    getter = getattr(module.algorithm, "_policy_q_values", None)
    if callable(getter):
        return np.asarray(getter(state_np), dtype=np.float64).reshape(-1)
    return np.log(np.clip(module._policy_probs(state_np), 1e-12, 1.0))


def _full_action_index(returned: int, enabled_actions: list[int] | None) -> int:
    return int(enabled_actions[int(returned)]) if enabled_actions else int(returned)


@dataclass
class ArmRecorder:
    arm: str
    max_probes: int = 32
    agreements: list[int] = field(default_factory=list)
    entropies: list[float] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    probes: list[np.ndarray] = field(default_factory=list)
    stores: int = 0
    learn_steps: int = 0
    trained_agents: set = field(default_factory=set)
    seen_agents: set = field(default_factory=set)
    n_actions: int = 8
    current_step: int = 0
    capture_until: int = 0
    probe_early: dict[str, Any] = field(default_factory=dict)
    probe_late: dict[str, Any] = field(default_factory=dict)

    def record_decision(
        self, module: DecisionModule, state: Any, enabled: list[int] | None, executed_full: int
    ) -> None:
        self.n_actions = int(module.num_actions)
        self.seen_agents.add(str(module.agent_id))
        q_values = _q_values(module, state)
        greedy = masked_argmax(q_values, module._create_action_mask(enabled))
        self.agreements.append(int(greedy == int(executed_full)))
        state_np = module._normalize_state_for_algorithm(state)
        self.entropies.append(shannon_entropy(module._policy_probs(state_np)))
        if self.current_step <= self.capture_until and len(self.probes) < self.max_probes:
            self.probes.append(np.asarray(state_np, dtype=np.float32).copy())

    def score_probes(self, env: Any) -> dict[str, Any]:
        names = registry_action_names()
        chosen: list[int] = []
        if self.probes:
            for agent in list(getattr(env, "alive_agent_objects", []) or []):
                module = getattr(getattr(agent, "behavior", None), "decision_module", None)
                if module is None:
                    continue
                chosen.extend(masked_argmax(_q_values(module, probe)) for probe in self.probes)
        if not chosen:
            return {"n_evals": 0, "defend_share": None, "action_distribution": {}}
        dist = action_share(chosen, self.n_actions, names)
        return {"n_evals": len(chosen), "defend_share": float(dist.get("defend", 0.0)), "action_distribution": dist}


_ORIG_DECIDE = DecisionModule.decide_action
_ORIG_TRAIN = DecisionModule.train_if_ready
_ORIG_INIT = DecisionModule.__init__
_ORIG_STORE = TianshouWrapper.store_experience
_ORIG_TRAIN_BATCH = TianshouWrapper.train_on_batch
_RECORDER: ArmRecorder | None = None


def sample_control_action(
    module: DecisionModule,
    enabled_actions: list[int] | None,
    action_weights: np.ndarray | None,
    arm: str,
) -> int:
    mask = module._create_action_mask(enabled_actions)
    if arm == "random":
        dist = normalize_masked(np.ones(module.num_actions, dtype=np.float64), mask)
    else:
        weights = (
            np.asarray(action_weights, dtype=np.float64)
            if action_weights is not None and len(action_weights) == module.num_actions
            else np.ones(module.num_actions, dtype=np.float64)
        )
        dist = normalize_masked(weights, mask)
    module._advance_epsilon_if_available()
    chosen = int(np.random.choice(module.num_actions, p=dist))
    return module._map_to_enabled_index(chosen, enabled_actions)


def _patched_decide(self, state, enabled_actions=None, action_weights=None) -> int:
    recorder = _RECORDER
    arm = recorder.arm if recorder is not None else "learning"
    if arm in ("weights_only", "random"):
        returned = sample_control_action(self, enabled_actions, action_weights, arm)
    else:
        returned = _ORIG_DECIDE(self, state, enabled_actions, action_weights)
    if recorder is not None:
        recorder.record_decision(self, state, enabled_actions, _full_action_index(returned, enabled_actions))
    return returned


def _patched_train_if_ready(self) -> bool:
    if _RECORDER is not None and _RECORDER.arm == "no_learning":
        return False
    return _ORIG_TRAIN(self)


def _patched_store(self, state, action, reward, next_state, done, **kwargs):
    if _RECORDER is not None:
        _RECORDER.stores += 1
        try:
            _RECORDER.rewards.append(float(reward))
        except (TypeError, ValueError):
            _RECORDER.rewards.append(0.0)
    return _ORIG_STORE(self, state, action, reward, next_state, done, **kwargs)


def _patched_train_on_batch(self, batch, **kwargs):
    if _RECORDER is not None and _RECORDER.arm == "no_learning":
        return {"loss": 0.0}
    result = _ORIG_TRAIN_BATCH(self, batch, **kwargs)
    # Successful updates attach replay diagnostics; no-ops/failures return {"loss": 0.0}.
    if _RECORDER is not None and isinstance(result, dict) and "replay_beta" in result:
        _RECORDER.learn_steps += 1
        agent_id = getattr(self, "_eval_agent_id", None)
        if agent_id:
            _RECORDER.trained_agents.add(str(agent_id))
    return result


def _patched_dm_init(self, agent, action_space, observation_space, *args, **kwargs):
    _ORIG_INIT(self, agent, action_space, observation_space, *args, **kwargs)
    if self.algorithm is not None:
        self.algorithm._eval_agent_id = self.agent_id  # type: ignore[attr-defined]


@contextmanager
def installed_arm(arm: str, recorder: ArmRecorder) -> Iterator[ArmRecorder]:
    global _RECORDER
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
    previous = _RECORDER
    # Put back what was installed on entry, not the module's ``_ORIG_*`` names:
    # tests replace those, and the replacement would stay on the class for good.
    replaced = [
        (owner, name, getattr(owner, name))
        for owner, name in (
            (DecisionModule, "decide_action"),
            (DecisionModule, "train_if_ready"),
            (DecisionModule, "__init__"),
            (TianshouWrapper, "store_experience"),
            (TianshouWrapper, "train_on_batch"),
        )
    ]
    _RECORDER = recorder
    DecisionModule.decide_action = _patched_decide  # type: ignore[assignment]
    DecisionModule.train_if_ready = _patched_train_if_ready  # type: ignore[assignment]
    DecisionModule.__init__ = _patched_dm_init  # type: ignore[assignment]
    TianshouWrapper.store_experience = _patched_store  # type: ignore[assignment]
    TianshouWrapper.train_on_batch = _patched_train_on_batch  # type: ignore[assignment]
    try:
        yield recorder
    finally:
        for owner, name, original in replaced:
            setattr(owner, name, original)
        _RECORDER = previous


def _mean(values: Sequence[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def collect_run_metrics(env: Any, recorder: ArmRecorder, steps: int) -> dict[str, Any]:
    agents = list(getattr(env, "agent_objects", []) or [])
    alive = list(getattr(env, "alive_agent_objects", []) or [])
    seen = recorder.seen_agents or {str(getattr(a, "agent_id", "")) for a in agents}
    late = recorder.probe_late or recorder.score_probes(env)
    early = recorder.probe_early
    n_actions = recorder.n_actions
    return {
        "greedy_agreement": _mean(recorder.agreements),
        "softmax_entropy": _mean(recorder.entropies),
        "uniform_entropy": float(math.log(n_actions)) if n_actions > 0 else 0.0,
        "n_actions": n_actions,
        "n_decisions": len(recorder.agreements),
        "probe_n": len(recorder.probes),
        "probe_n_evals_early": int(early.get("n_evals", 0)) if early else 0,
        "probe_n_evals_late": int(late.get("n_evals", 0)),
        "probe_greedy_defend_share_early": None if not early else early.get("defend_share"),
        "probe_greedy_defend_share_late": late.get("defend_share"),
        "probe_greedy_action_distribution_early": early.get("action_distribution", {}) if early else {},
        "probe_greedy_action_distribution_late": late.get("action_distribution", {}),
        "replay_stores": int(recorder.stores),
        "learn_steps": int(recorder.learn_steps),
        "trained_agent_fraction": float(len(recorder.trained_agents) / len(seen)) if seen else 0.0,
        "alive_count": len(alive),
        "agent_count": len(agents),
        "mean_step_reward": _mean(recorder.rewards),
        "mean_agent_total_reward": _mean([float(getattr(a, "total_reward", 0.0) or 0.0) for a in agents]),
        "steps": int(steps),
    }


def run_arm(arm: str, seed: int, steps: int, environment: str, output_dir: str, max_probes: int = 32) -> dict[str, Any]:
    recorder = ArmRecorder(arm=arm, max_probes=max_probes)
    late_step = max(0, steps - 1)
    early_step = min(19, max(0, late_step // 2 if steps < 40 else 19))
    recorder.capture_until = early_step

    def on_step_end(env: Any, step: int) -> None:
        if step == early_step:
            recorder.probe_early = recorder.score_probes(env)
        if step == late_step:
            recorder.probe_late = recorder.score_probes(env)
        recorder.current_step = int(step) + 1

    with installed_arm(arm, recorder):
        env = run_simulation(
            num_steps=steps,
            config=SimulationConfig.from_centralized_config(environment=environment),
            path=output_dir,
            save_config=False,
            seed=seed,
            disable_console_logging=True,
            on_step_end=on_step_end,
        )
    metrics = collect_run_metrics(env, recorder, steps)
    env.cleanup()
    return {"seed": int(seed), "arm": arm, "metrics": metrics}


def _summarize_metric(values: Sequence[float | None]) -> dict[str, float]:
    arr = [float(v) for v in values if v is not None]
    if not arr:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0}
    ci = bootstrap_ci(arr, rng=0, n_bootstrap=500)
    return {"mean": float(ci.point_estimate), "ci_low": float(ci.ci_low), "ci_high": float(ci.ci_high), "n": int(ci.n)}


def aggregate_runs(runs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for arm in ARMS:
        rows = [run["metrics"] for run in runs if run["arm"] == arm]
        if not rows:
            continue
        summary[arm] = {key: _summarize_metric([row[key] for row in rows]) for key in SUMMARY_KEYS}
        summary[arm]["uniform_entropy"] = float(rows[0]["uniform_entropy"])
    return summary


def build_report(runs: Sequence[dict[str, Any]], *, seeds: Sequence[int], steps: int, environment: str, arms: Sequence[str]) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "task": environment,
        "environment": environment,
        "seeds": [int(s) for s in seeds],
        "steps": int(steps),
        "arms": list(arms),
        "preregistered": {
            "issue": 1239,
            "primary_endpoint": "mean_step_reward",
            "secondary_endpoint": "alive_count",
            "seeds": list(PREREGISTERED_SEEDS),
            "probe_set": "frozen early live observations, scored at early and late checkpoints",
            "weights_only": "sample chromosome/Chromosome-B prior; Q ignored at action time",
        },
        "runs": list(runs),
        "summary": aggregate_runs(runs),
    }


def format_summary_table(report: dict[str, Any]) -> str:
    header = (
        f"{'arm':<14} {'agree':>7} {'entropy':>8} {'H_unif':>7} {'def_e':>6} {'def_l':>6} "
        f"{'stores':>7} {'learn':>6} {'trained':>8} {'alive':>6} {'reward':>8}"
    )
    lines = [
        "DQN learning evaluation harness",
        f"task={report['environment']} steps={report['steps']} seeds={report['seeds']}",
        header,
        "-" * len(header),
    ]
    for arm in report.get("arms") or ARMS:
        row = (report.get("summary") or {}).get(arm)
        if not row:
            continue
        lines.append(
            f"{arm:<14} {row['greedy_agreement']['mean']:7.3f} {row['softmax_entropy']['mean']:8.3f} "
            f"{row['uniform_entropy']:7.3f} {row['probe_greedy_defend_share_early']['mean']:6.3f} "
            f"{row['probe_greedy_defend_share_late']['mean']:6.3f} {row['replay_stores']['mean']:7.1f} "
            f"{row['learn_steps']['mean']:6.1f} {row['trained_agent_fraction']['mean']:8.3f} "
            f"{row['alive_count']['mean']:6.1f} {row['mean_step_reward']['mean']:8.4f}"
        )
    return "\n".join(lines)


def parse_seeds(raw: str) -> list[int]:
    seeds = [int(part.strip()) for part in raw.split(",") if part.strip()]
    if not seeds:
        raise ValueError("at least one seed is required")
    return seeds


def parse_arms(raw: str) -> list[str]:
    arms = [part.strip() for part in raw.split(",") if part.strip()]
    unknown = [arm for arm in arms if arm not in ARMS]
    if unknown:
        raise ValueError(f"unknown arms: {unknown}")
    return arms or list(ARMS)


def run_harness(
    *,
    seeds: Sequence[int],
    steps: int,
    environment: str = "development",
    arms: Sequence[str] = ARMS,
    max_probes: int = 32,
) -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="learning-eval-") as tmp:
        for seed in seeds:
            for arm in arms:
                run_dir = str(Path(tmp) / f"{arm}-{seed}")
                Path(run_dir).mkdir(parents=True, exist_ok=True)
                runs.append(run_arm(arm, int(seed), int(steps), environment, run_dir, max_probes=max_probes))
    return build_report(runs, seeds=seeds, steps=steps, environment=environment, arms=arms)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default=",".join(str(s) for s in PREREGISTERED_SEEDS))
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--environment", default="development")
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--max-probes", type=int, default=32)
    parser.add_argument("--output", default="simulations/learning_eval.json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_harness(
        seeds=parse_seeds(args.seeds),
        steps=int(args.steps),
        environment=args.environment,
        arms=parse_arms(args.arms),
        max_probes=int(args.max_probes),
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(format_summary_table(report))
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable, "-m", "scripts.evaluate_dqn_learning", *sys.argv[1:]])
    raise SystemExit(main())
