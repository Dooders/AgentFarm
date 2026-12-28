#!/usr/bin/env python3
"""Measure early-life offspring fitness in a Baldwinian-vs-Lamarckian A/B sweep.

The 05-21 inheritance A/B showed that Lamarckian policy warm-start fires for
~85% of reproduction events yet whole-population summaries (population,
speciation) do not move robustly. This script tests the natural follow-up: if
the mechanism does anything, it should show up *most strongly right after
birth*, before ecology washes it out.

For each paired (profile, seed) run across both arms it reads the per-agent
SQLite database, identifies offspring (born after the warmup window), and
scores their first ``N`` steps of life. It then computes paired deltas
(Lamarckian - Baldwinian) per profile and applies the same robustness gate used
elsewhere in the project: 95% CI excludes zero AND within-profile sign
agreement >= 75%.

Cohort note
-----------
Per-offspring "warm-start applied vs skipped" is not recoverable from the
stored artifacts (only aggregate counts live in
``intrinsic_evolution_metadata.json``), so the comparison is at the *arm* level:
Lamarckian offspring (~85% warm-started) vs Baldwinian offspring (cold start by
design). The per-run warm-start rate is reported alongside for context.

Reward signals (two distinct channels)
--------------------------------------
This script touches two unrelated reward columns; do not conflate them.

- ``agent_states.total_reward`` is the **cumulative training reward at that step**
  (sum of the scalars passed to ``behavior.update``, computed by
  ``AgentCore._calculate_reward``). It is reported here as
  ``rl_reward_at_age`` and as the reward-vs-age curve.
- ``agent_actions.reward`` is the **per-step training reward** for the executed
  action. It only feeds ``decision_success_rate``
  (the fraction of early actions that returned a positive value), which is a
  coarse "how often did an action avoid a negative outcome" readout.

Both depend on each agent's reward genes, which mutate. Two arms can differ in
reward because their genes drifted apart, with no difference in behavior.

Food and offspring
------------------
``food_by_age`` and ``offspring_by_age`` do not depend on genes. They count every
newborn that could have reached age N: one that died early keeps the food and the
offspring it had. Food comes from the ``amount_gathered`` logged with each gather
action, so it is reported as missing for databases without action details.

Cohort caveat
-------------
The RL-reward readouts (``rl_reward_at_age``, ``resource_at_age``,
``parent_reward_gap``) are necessarily conditioned on offspring that *survived*
to age N. ``decision_success_rate`` instead spans every offspring that took an
action in the first N steps, including those that died before N. These cohorts
differ (sizes are reported as ``n_reached`` and ``n_acted``), so the reward and
action-fraction deltas should not be read as two measurements of the same
population.

Lineage
-------
``agents.genome_id`` encodes 0, 1, or 2 parents plus an optional counter
(``"::n"``, ``"<parent>:n"``, or ``"<parent1>:<parent2>:n"``). This script uses
parent-anchored reward gaps only when exactly one parent is encoded; founder and
two-parent offspring are excluded from that metric.

Usage
-----
Single treatment (legacy)::

    python scripts/analyze_early_life_fitness.py \\
        --ab-dir experiments/inheritance_ab \\
        --baseline-arm baldwinian \\
        --treatment-arm lamarckian

Multi-arm ladder (#904) — each treatment paired against baseline::

    python scripts/analyze_early_life_fitness.py \\
        --ab-dir experiments/inheritance_ab_learning_positive \\
        --baseline-arm baldwinian \\
        --treatment-arms lamarckian p2 p3 p4
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_repo_root = Path(__file__).resolve().parent.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

from scripts.analyze_stable_profile_seed_sweep import (  # noqa: E402
    PROFILE_ORDER,
    SIGN_AGREEMENT_THRESHOLD,
    _mean,
    _sign_agreement,
    _t_ci,
    _variance,
)
from farm.database.data_types import GenomeId  # noqa: E402

# Ages (in steps lived) at which offspring are scored.
DEFAULT_AGES: Tuple[int, ...] = (10, 25, 50)

# Metrics whose paired delta we report and gate. Each maps to a human label and
# the direction in which "Lamarckian helps" points (+1 means higher is better).
METRIC_LABELS: Dict[str, str] = {
    "survival_rate": "survival to age N",
    "rl_reward_at_age": "net RL reward at age N (resource+health+survival delta)",
    "decision_success_rate": "positive-reward action fraction (first N steps)",
    "resource_at_age": "resource level at age N",
    "food_by_age": "food gathered by age N (all newborns)",
    "offspring_by_age": "offspring by age N (all newborns)",
    "parent_reward_gap": "|offspring - parent| RL-reward gap (lower = closer)",
}


# ── SQLite extraction ──────────────────────────────────────────────────────────

def _find_db(run_dir: Path) -> Optional[Path]:
    candidates = sorted(run_dir.glob("simulation_sim_*.db"))
    if not candidates:
        candidates = sorted(run_dir.glob("*.db"))
    if len(candidates) > 1:
        print(
            f"  WARNING: {run_dir} has {len(candidates)} candidate DBs; "
            f"using {candidates[0].name}",
            file=sys.stderr,
        )
    return candidates[0] if candidates else None


DEFAULT_WARMUP = 200


def _read_warmup(run_dir: Path) -> int:
    meta_path = run_dir / "intrinsic_evolution_metadata.json"
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            meta = {}
        for key in ("initial_conditions", "resolved_initial_conditions"):
            block = meta.get(key)
            if isinstance(block, dict) and block.get("warmup_steps") is not None:
                return int(block["warmup_steps"])
    print(
        f"  WARNING: {run_dir} missing warmup_steps metadata; "
        f"falling back to {DEFAULT_WARMUP}",
        file=sys.stderr,
    )
    return DEFAULT_WARMUP


def _read_warmstart_rate(run_dir: Path) -> Optional[float]:
    meta_path = run_dir / "intrinsic_evolution_metadata.json"
    if not meta_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    pim = meta.get("policy_inheritance_metrics")
    if not isinstance(pim, dict):
        return None
    applied = pim.get("warmstart_applied")
    skipped = pim.get("warmstart_skipped")
    if applied is None or skipped is None:
        return None
    total = float(applied) + float(skipped)
    return float(applied) / total if total > 0 else float("nan")


def _read_newborn_greedy_share(run_dir: Path) -> Dict[int, float]:
    """Read the greedy share of offspring decisions by steps since birth.

    Returns ``{horizon: share}``. It is empty for runs recorded before the
    counters existed and omits horizons with no offspring decisions.
    """
    meta_path = run_dir / "intrinsic_evolution_metadata.json"
    if not meta_path.exists():
        return {}
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    metrics = meta.get("policy_inheritance_metrics") if isinstance(meta, dict) else None
    shares = metrics.get("newborn_greedy_share") if isinstance(metrics, dict) else None
    if not isinstance(shares, dict):
        return {}
    return {int(horizon): float(share) for horizon, share in shares.items() if share is not None}


def _greedy_share_by_profile(
    runs_by_profile: Dict[str, Dict[int, Dict[str, Any]]],
) -> Dict[str, Dict[int, float]]:
    """Average each profile's per-run greedy shares, weighting runs equally."""
    summary: Dict[str, Dict[int, float]] = {}
    for profile, runs in runs_by_profile.items():
        by_horizon: Dict[int, List[float]] = defaultdict(list)
        for run in runs.values():
            for horizon, share in run.get("newborn_greedy_share", {}).items():
                by_horizon[horizon].append(share)
        if by_horizon:
            summary[profile] = {h: _mean(v) for h, v in sorted(by_horizon.items())}
    return summary


def _greedy_share_lines(
    greedy_share_by_arm: Optional[Dict[str, Dict[str, Dict[int, float]]]],
    profiles: Sequence[str],
    arms: Sequence[str],
) -> List[str]:
    """Render the greedy-share table, or nothing when no run recorded it."""
    by_arm = greedy_share_by_arm or {}
    horizons = sorted({h for arm in by_arm.values() for shares in arm.values() for h in shares})
    if not horizons:
        return []
    lines = [
        "## Newborn decisions made by the network",
        "",
        "| Profile | Arm | " + " | ".join(f"First {h} steps" for h in horizons) + " |",
        "| --- | --- | " + " | ".join(["---"] * len(horizons)) + " |",
    ]
    for profile in profiles:
        for arm in arms:
            shares = by_arm.get(arm, {}).get(profile, {})
            lines.append(f"| {profile} | {arm} | " + " | ".join(_fmt(shares.get(h), 3) for h in horizons) + " |")
    return lines + [
        "",
        (
            "_Share of offspring decisions chosen by the Q-network; the rest were random "
            "exploration. Inherited weights only affect the network's share. If arms differ "
            "here, part of any fitness gap can come from exploration. Counts every birth, "
            "including those during warmup._"
        ),
        "",
    ]


def _read_ecology_context(run_dir: Path) -> Dict[str, Any]:
    """Read ecology density context from run metadata.

    Returns a dict with keys:
    - ``final_population``: population alive at the end of the run.
    - ``configured_max_population``: max_population cap set in the run config.
    - ``saturation_ratio``: final_population / configured_max_population
      (1.0 = fully saturated; close to initial_population/max_population = sparse).

    Returns an empty dict when metadata is absent or malformed.
    """
    meta_path = run_dir / "intrinsic_evolution_metadata.json"
    if not meta_path.exists():
        return {}
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(meta, dict):
        return {}
    context: Dict[str, Any] = {}
    final_pop = meta.get("final_population")
    if final_pop is not None:
        try:
            context["final_population"] = int(final_pop)
        except (TypeError, ValueError):
            # Metadata can be malformed across runs; ignore this field and
            # leave final_population unset so downstream logic can proceed.
            pass
    # max_population lives in resolved_initial_conditions (set by the runner).
    resolved = meta.get("resolved_initial_conditions")
    if not isinstance(resolved, dict):
        resolved = {}
    max_pop = resolved.get("max_population")
    if max_pop is None:
        # Fallback: check the policy block.
        policy = meta.get("policy")
        if not isinstance(policy, dict):
            policy = {}
        max_pop = policy.get("max_population")
    if max_pop is not None:
        try:
            context["configured_max_population"] = int(max_pop)
        except (TypeError, ValueError):
            # Best-effort metadata parsing: ignore malformed max_population.
            pass
    if "final_population" in context and "configured_max_population" in context:
        cap = context["configured_max_population"]
        context["saturation_ratio"] = context["final_population"] / cap if cap > 0 else float("nan")
    return context


def _parent_of(genome_id: Optional[str]) -> Optional[str]:
    """Return parent id only for single-parent genome IDs.

    Genome IDs can encode zero, one, or two parents. Parent-anchored reward
    gap is only well-defined for single-parent lineage, so founders and
    two-parent offspring resolve to ``None``.
    """
    if not genome_id:
        return None
    try:
        parsed = GenomeId.from_string(genome_id)
    except Exception:
        return None
    if len(parsed.parent_ids) != 1:
        return None
    return parsed.parent_ids[0]


def _read_gathered_food(cur: sqlite3.Cursor) -> Optional[Dict[str, List[Tuple[int, float]]]]:
    """Return each agent's ``(step, amount)`` gathers, or ``None`` if not logged."""
    columns = {row[1] for row in cur.execute("PRAGMA table_info(agent_actions)")}
    if not {"action_type", "details"} <= columns:
        return None
    gathered: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
    for agent_id, step, details in cur.execute(
        "SELECT agent_id, step_number, details FROM agent_actions "
        "WHERE action_type = 'gather' AND details IS NOT NULL"
    ):
        amount = json.loads(details).get("amount_gathered")
        if amount:
            gathered[agent_id].append((int(step), float(amount)))
    return gathered


def _food_by_age(gathers: Sequence[Tuple[int, float]], birth: int, age: int) -> float:
    """Sum the food gathered in the first ``age`` steps of life.

    An agent born during step ``birth`` first acts in the next one.
    """
    return sum(amount for step, amount in gathers if birth < step <= birth + age)


def _offspring_by_age(child_births: Sequence[int], birth: int, age: int) -> float:
    """Count the children born in the first ``age`` steps of life."""
    return float(sum(1 for step in child_births if birth < step <= birth + age))


def food_offspring_pairs(
    db_path: Path, *, warmup: int = 0, food_age: int = 50, offspring_age: int = 300
) -> List[Tuple[float, float]]:
    """Pair each newborn's early food with its later number of offspring.

    Includes every offspring born after ``warmup`` and early enough to reach both
    ages before the run ended, whether or not it lived that long.
    """
    con = sqlite3.connect(str(db_path))
    try:
        cur = con.cursor()
        last_step = cur.execute("SELECT MAX(step_number) FROM agent_states").fetchone()[0]
        gathered = _read_gathered_food(cur)
        agents = cur.execute("SELECT agent_id, birth_time, genome_id FROM agents").fetchall()
    finally:
        con.close()
    if last_step is None or gathered is None:
        return []
    child_births: Dict[str, List[int]] = defaultdict(list)
    for _, birth, genome_id in agents:
        parent_id = _parent_of(genome_id)
        if parent_id is not None:
            child_births[parent_id].append(int(birth))
    return [
        (
            _food_by_age(gathered.get(agent_id, ()), int(birth), food_age),
            _offspring_by_age(child_births.get(agent_id, ()), int(birth), offspring_age),
        )
        for agent_id, birth, _ in agents
        if int(birth) > warmup and int(birth) + max(food_age, offspring_age) <= int(last_step)
    ]


def _extract_run_early_life(
    db_path: Path, warmup: int, ages: Sequence[int]
) -> Optional[Dict[str, Any]]:
    """Compute per-run early-life offspring fitness from one simulation DB."""
    con = sqlite3.connect(str(db_path))
    try:
        cur = con.cursor()
        last_step = cur.execute("SELECT MAX(step_number) FROM agent_states").fetchone()[0]
        if last_step is None:
            return None
        last_step = int(last_step)

        # Agents: id -> (birth, death, parent_id).
        agents: Dict[str, Tuple[int, Optional[int], Optional[str]]] = {}
        for agent_id, birth, death, genome_id in cur.execute(
            "SELECT agent_id, birth_time, death_time, genome_id FROM agents"
        ):
            agents[agent_id] = (
                int(birth),
                int(death) if death is not None else None,
                _parent_of(genome_id),
            )

        offspring = {
            aid: info for aid, info in agents.items() if info[0] > warmup
        }
        if not offspring:
            return None

        # Per-agent (cumulative RL reward, resource level) by absolute step:
        # needed for age-N snapshots (offspring) and parent-window reward lookups.
        states: Dict[str, Dict[int, Tuple[float, float]]] = defaultdict(dict)
        for agent_id, step, total_reward, resource_level in cur.execute(
            "SELECT agent_id, step_number, total_reward, resource_level "
            "FROM agent_states"
        ):
            states[agent_id][int(step)] = (
                float(total_reward),
                float(resource_level),
            )

        # Per-agent actions (step, reward) for decision-success over first N.
        actions: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
        for agent_id, step, reward in cur.execute(
            "SELECT agent_id, step_number, reward FROM agent_actions"
        ):
            if reward is not None:
                actions[agent_id].append((int(step), float(reward)))

        gathered = _read_gathered_food(cur)
    finally:
        con.close()

    child_births: Dict[str, List[int]] = defaultdict(list)
    for birth, _death, parent_id in agents.values():
        if parent_id is not None:
            child_births[parent_id].append(birth)

    per_age: Dict[int, Dict[str, float]] = {}
    reward_by_age: Dict[int, List[float]] = defaultdict(list)

    for age in ages:
        survived: List[float] = []
        reward_vals: List[float] = []
        resource_vals: List[float] = []
        success_vals: List[float] = []
        parent_gap_vals: List[float] = []
        food_vals: List[float] = []
        offspring_vals: List[float] = []

        for aid, (birth, death, parent_id) in offspring.items():
            # Right-censoring: only count offspring that *could* reach age N
            # before the simulation ended.
            if birth + age > last_step:
                continue
            lifespan = (death if death is not None else last_step) - birth
            reached = lifespan >= age
            survived.append(1.0 if reached else 0.0)
            offspring_vals.append(_offspring_by_age(child_births.get(aid, ()), birth, age))
            if gathered is not None:
                food_vals.append(_food_by_age(gathered.get(aid, ()), birth, age))

            agent_states = states.get(aid, {})
            snap = agent_states.get(birth + age)
            if reached and snap is not None:
                reward_vals.append(snap[0])
                resource_vals.append(snap[1])

                # Parent-anchored gap: RL reward the parent earned over the same
                # absolute window [birth, birth+age].
                if parent_id is not None:
                    p_states = states.get(parent_id, {})
                    p_start = p_states.get(birth)
                    p_end = p_states.get(birth + age)
                    if p_start is not None and p_end is not None:
                        parent_window = p_end[0] - p_start[0]
                        parent_gap_vals.append(abs(snap[0] - parent_window))

            # Positive-reward action fraction over all actions taken within the
            # first N *steps* of life (agents take multiple actions per step).
            acts = [r for (s, r) in actions.get(aid, []) if birth <= s < birth + age]
            if acts:
                success_vals.append(sum(1.0 for r in acts if r > 0) / len(acts))

        per_age[age] = {
            "n_uncensored": float(len(survived)),
            "n_reached": float(len(reward_vals)),
            # Cohort note: rl_reward_at_age / resource_at_age / parent_reward_gap
            # are conditioned on *surviving* to age N (n_reached), whereas
            # decision_success_rate is over every offspring that took an action
            # in the first N steps (n_acted), which includes early deaths. The
            # two cohorts differ, so don't read the reward and action-fraction
            # deltas as if measured on the same population.
            "n_acted": float(len(success_vals)),
            "survival_rate": _mean(survived),
            "rl_reward_at_age": _mean(reward_vals),
            "resource_at_age": _mean(resource_vals),
            "decision_success_rate": _mean(success_vals),
            "parent_reward_gap": _mean(parent_gap_vals),
            "food_by_age": _mean(food_vals),
            "offspring_by_age": _mean(offspring_vals),
        }

    # RL-reward-vs-age and survival-vs-age curves (pooled offspring) for the
    # decay and survival figures.
    max_age = max(ages)
    survival_reached: Dict[int, int] = defaultdict(int)
    survival_eligible: Dict[int, int] = defaultdict(int)
    for aid, (birth, death, _parent) in offspring.items():
        agent_states = states.get(aid, {})
        lifespan = (death if death is not None else last_step) - birth
        for a in range(1, max_age + 1):
            if birth + a > last_step:
                break
            survival_eligible[a] += 1
            if lifespan >= a:
                survival_reached[a] += 1
            snap = agent_states.get(birth + a)
            if snap is not None:
                reward_by_age[a].append(snap[0])

    rl_reward_curve = {
        a: _mean(vals) for a, vals in sorted(reward_by_age.items()) if vals
    }
    survival_curve = {
        a: survival_reached[a] / survival_eligible[a]
        for a in sorted(survival_eligible)
        if survival_eligible[a] > 0
    }

    return {
        "n_offspring": len(offspring),
        "last_step": last_step,
        "per_age": per_age,
        "rl_reward_curve": rl_reward_curve,
        "survival_curve": survival_curve,
    }


# ── Discovery ───────────────────────────────────────────────────────────────────

def _discover_arm_runs(
    arm_dir: Path, profiles: Sequence[str]
) -> Dict[str, List[Tuple[int, Path]]]:
    """Discover ``stable_{profile}/seed_{seed}`` run dirs under one arm."""
    found: Dict[str, List[Tuple[int, Path]]] = defaultdict(list)
    for profile in profiles:
        profile_dir = arm_dir / f"stable_{profile}"
        if not profile_dir.is_dir():
            continue
        for seed_dir in sorted(profile_dir.iterdir()):
            if not seed_dir.is_dir() or not seed_dir.name.startswith("seed_"):
                continue
            try:
                seed = int(seed_dir.name.split("_", 1)[1])
            except ValueError:
                continue
            found[profile].append((seed, seed_dir))
        found[profile].sort(key=lambda t: t[0])
    return dict(found)


# ── Paired deltas ────────────────────────────────────────────────────────────────

def _summarize_ecology(eco_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-run ecology context dicts into a profile-level summary.

    Parameters
    ----------
    eco_list:
        List of per-run ecology dicts, each with optional keys
        ``final_population``, ``configured_max_population``, and
        ``saturation_ratio`` (as returned by :func:`_read_ecology_context`).

    Keys in the summary:
    - ``n_runs``: number of runs with ecology data.
    - ``mean_final_population``: mean final population across runs.
    - ``mean_saturation_ratio``: mean final_pop / max_pop (1.0 = saturated).
    - ``configured_max_population``: configured cap (all runs should agree;
      the first available value is used).

    Returns an empty dict when ``eco_list`` is empty.
    """
    if not eco_list:
        return {}
    final_pops = [e["final_population"] for e in eco_list if "final_population" in e]
    sat_ratios = [
        e["saturation_ratio"]
        for e in eco_list
        if "saturation_ratio" in e and math.isfinite(e["saturation_ratio"])
    ]
    max_pop = next(
        (e["configured_max_population"] for e in eco_list
         if "configured_max_population" in e),
        None,
    )
    return {
        "n_runs": len(eco_list),
        "mean_final_population": _mean(final_pops) if final_pops else float("nan"),
        "mean_saturation_ratio": _mean(sat_ratios) if sat_ratios else float("nan"),
        "configured_max_population": max_pop,
    }


def _verdict(deltas: Sequence[float]) -> Dict[str, Any]:
    """Robustness verdict for a list of paired deltas (one per seed)."""
    vals = [d for d in deltas if not math.isnan(d)]
    if len(vals) < 2:
        return {
            "n": len(vals),
            "mean_delta": _mean(vals) if vals else float("nan"),
            "ci95": [float("nan"), float("nan")],
            "sign_agreement": float("nan"),
            "ci_excludes_zero": False,
            "robust": False,
        }
    lo, hi = _t_ci(vals)
    sign_agreement = _sign_agreement(vals)
    ci_excludes_zero = (lo > 0 and hi > 0) or (lo < 0 and hi < 0)
    return {
        "n": len(vals),
        "mean_delta": _mean(vals),
        "variance": _variance(vals),
        "ci95": [lo, hi],
        "sign_agreement": sign_agreement,
        "ci_excludes_zero": ci_excludes_zero,
        "robust": ci_excludes_zero and sign_agreement >= SIGN_AGREEMENT_THRESHOLD,
    }


def _pair_profile(
    baseline: Dict[int, Dict[str, Any]],
    treatment: Dict[int, Dict[str, Any]],
    ages: Sequence[int],
) -> Dict[str, Any]:
    """Compute paired (treatment - baseline) deltas for one profile."""
    seeds = sorted(set(baseline) & set(treatment))
    out: Dict[str, Any] = {"seeds": seeds, "n_seeds": len(seeds), "ages": {}}

    for age in ages:
        metric_deltas: Dict[str, List[float]] = {m: [] for m in METRIC_LABELS}
        per_seed: Dict[int, Dict[str, float]] = {}
        for seed in seeds:
            b = baseline[seed]["per_age"].get(age, {})
            t = treatment[seed]["per_age"].get(age, {})
            seed_row: Dict[str, float] = {}
            for metric in METRIC_LABELS:
                bv = b.get(metric, float("nan"))
                tv = t.get(metric, float("nan"))
                delta = (
                    float(tv) - float(bv)
                    if not (math.isnan(bv) or math.isnan(tv))
                    else float("nan")
                )
                metric_deltas[metric].append(delta)
                seed_row[metric] = delta
            per_seed[seed] = seed_row

        out["ages"][age] = {
            "per_seed_delta": per_seed,
            "verdicts": {m: _verdict(metric_deltas[m]) for m in METRIC_LABELS},
            "baseline_means": {
                m: _mean([baseline[s]["per_age"].get(age, {}).get(m, float("nan"))
                          for s in seeds])
                for m in METRIC_LABELS
            },
            "treatment_means": {
                m: _mean([treatment[s]["per_age"].get(age, {}).get(m, float("nan"))
                          for s in seeds])
                for m in METRIC_LABELS
            },
        }
    return out


# ── Markdown ─────────────────────────────────────────────────────────────────────

def _fmt(v: Any, decimals: int = 3) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        if math.isnan(v):
            return "n/a"
        return f"{v:.{decimals}f}"
    if isinstance(v, (list, tuple)):
        return f"[{_fmt(v[0], decimals)}, {_fmt(v[1], decimals)}]"
    return str(v)


def _build_markdown(
    paired: Dict[str, Dict[str, Any]],
    warmstart_rates: Dict[str, float],
    ages: Sequence[int],
    baseline_arm: str,
    treatment_arm: str,
    *,
    ecology_by_arm: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None,
    greedy_share_by_arm: Optional[Dict[str, Dict[str, Dict[int, float]]]] = None,
) -> str:
    profiles = [p for p in PROFILE_ORDER if p in paired]
    lines: List[str] = [
        f"# Early-life offspring fitness: {treatment_arm} vs {baseline_arm}",
        "",
        "Paired deltas are computed per (profile, seed) as "
        f"`{treatment_arm} - {baseline_arm}` and gated with the project rule: "
        "95% CI excludes zero AND within-profile sign agreement >= 0.75.",
        "",
    ]

    if ecology_by_arm:
        lines += ["## Ecology context", ""]
        lines += [
            "| Profile | Arm | Mean final pop | Max pop cap | Saturation ratio |",
            "| --- | --- | --- | --- | --- |",
        ]
        for profile in profiles:
            for arm in (baseline_arm, treatment_arm):
                eco = ecology_by_arm.get(arm, {}).get(profile, {})
                lines.append(
                    f"| {profile} | {arm} "
                    f"| {_fmt(eco.get('mean_final_population'), 1)} "
                    f"| {eco.get('configured_max_population', 'n/a')} "
                    f"| {_fmt(eco.get('mean_saturation_ratio'), 2)} |"
                )
        lines += [
            "",
            (
                "_Saturation ratio = final population / max_population cap. "
                + "1.0 = fully saturated (crowded ecology); "
                + "values near initial_population/max_population indicate a sparse ecology "
                + "closer to the gate regime (fixed-8, no-repro)._"
            ),
            "",
        ]

    if warmstart_rates:
        lines += ["## Warm-start coverage (treatment arm)", ""]
        lines += ["| Profile | Mean warm-start rate |", "| --- | --- |"]
        for profile in profiles:
            lines.append(
                f"| {profile} | {_fmt(warmstart_rates.get(profile, float('nan')), 3)} |"
            )
        lines.append("")

    lines += _greedy_share_lines(greedy_share_by_arm, profiles, (baseline_arm, treatment_arm))

    for age in ages:
        lines += [f"## First {age} steps of life", ""]
        lines += [
            "| Profile | Metric | "
            f"{baseline_arm} mean | {treatment_arm} mean | Mean Δ | 95% CI | "
            "Sign agr. | Verdict |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for profile in profiles:
            age_block = paired[profile]["ages"].get(age, {})
            verdicts = age_block.get("verdicts", {})
            bmeans = age_block.get("baseline_means", {})
            tmeans = age_block.get("treatment_means", {})
            for metric, label in METRIC_LABELS.items():
                v = verdicts.get(metric, {})
                verdict = "robust" if v.get("robust") else "no robust effect"
                lines.append(
                    f"| {profile} | {label} "
                    f"| {_fmt(bmeans.get(metric), 3)} "
                    f"| {_fmt(tmeans.get(metric), 3)} "
                    f"| {_fmt(v.get('mean_delta'), 3)} "
                    f"| {_fmt(v.get('ci95'), 3)} "
                    f"| {_fmt(v.get('sign_agreement'), 2)} "
                    f"| {verdict} |"
                )
        lines.append("")

    # Headline: any robust effects?
    robust_hits: List[str] = []
    for profile in profiles:
        for age in ages:
            verdicts = paired[profile]["ages"].get(age, {}).get("verdicts", {})
            for metric, v in verdicts.items():
                if v.get("robust"):
                    robust_hits.append(
                        f"{profile} / {METRIC_LABELS[metric]} / N={age} "
                        f"(Δ {_fmt(v.get('mean_delta'), 3)})"
                    )
    lines += ["## Headline", ""]
    if robust_hits:
        lines.append("Robust effects (CI excludes zero, sign agreement >= 0.75):")
        lines += [f"- {hit}" for hit in robust_hits]
    else:
        lines.append(
            "**No robust early-life effect** in any profile, metric, or horizon. "
            "Even at the mechanism-proximal level, Lamarckian warm-start does not "
            "clear the gate."
        )
    lines.append("")
    return "\n".join(lines)


# Primary #904 gate metric: net RL reward at fixed offspring ages.
PRIMARY_GATE_METRIC = "rl_reward_at_age"


def _collect_robust_hits(
    paired_by_arm: Dict[str, Dict[str, Dict[str, Any]]],
    ages: Sequence[int],
    *,
    metric: str = PRIMARY_GATE_METRIC,
) -> List[str]:
    hits: List[str] = []
    for arm, paired in paired_by_arm.items():
        profiles = [p for p in PROFILE_ORDER if p in paired]
        for profile in profiles:
            for age in ages:
                verdicts = paired[profile]["ages"].get(age, {}).get("verdicts", {})
                v = verdicts.get(metric, {})
                if v.get("robust"):
                    hits.append(
                        f"{arm} / {profile} / N={age} "
                        f"(Δ {_fmt(v.get('mean_delta'), 3)})"
                    )
    return hits


def _build_multi_arm_markdown(
    paired_by_arm: Dict[str, Dict[str, Dict[str, Any]]],
    warmstart_by_arm: Dict[str, Dict[str, float]],
    ages: Sequence[int],
    baseline_arm: str,
    treatment_arms: Sequence[str],
    *,
    ecology_by_arm: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None,
    greedy_share_by_arm: Optional[Dict[str, Dict[str, Dict[int, float]]]] = None,
) -> str:
    lines: List[str] = [
        f"# Early-life offspring fitness: ladder vs {baseline_arm} (#904)",
        "",
        "Each treatment arm is paired against the baseline per (profile, seed). Primary gate metric: **net RL reward at age N**. Robustness rule: 95% CI excludes zero AND within-profile sign agreement >= 0.75.",
        "",
    ]

    all_arms = [baseline_arm] + list(treatment_arms)
    if ecology_by_arm:
        profiles_eco = [
            p for p in PROFILE_ORDER
            if any(p in ecology_by_arm.get(a, {}) for a in all_arms)
        ]
        if profiles_eco:
            lines += ["## Ecology context", ""]
            lines += [
                "| Profile | Arm | Mean final pop | Max pop cap | Saturation ratio |",
                "| --- | --- | --- | --- | --- |",
            ]
            for profile in profiles_eco:
                for arm in all_arms:
                    eco = ecology_by_arm.get(arm, {}).get(profile, {})
                    lines.append(
                        f"| {profile} | {arm} "
                        f"| {_fmt(eco.get('mean_final_population'), 1)} "
                        f"| {eco.get('configured_max_population', 'n/a')} "
                        f"| {_fmt(eco.get('mean_saturation_ratio'), 2)} |"
                    )
            lines += [
                "",
                (
                    "_Saturation ratio = final population / max_population cap. "
                    "1.0 = fully saturated; values near initial/max indicate a sparse "
                    "ecology closer to the gate regime (fixed-8, no-repro)._"
                ),
                "",
            ]

    if warmstart_by_arm:
        profiles = [
            p
            for p in PROFILE_ORDER
            if any(p in paired_by_arm.get(a, {}) for a in treatment_arms)
        ]
        if profiles:
            lines += ["## Warm-start rates", ""]
            lines += [
                "| Profile | " + " | ".join(treatment_arms) + " |",
                "| --- | " + " | ".join(["---"] * len(treatment_arms)) + " |",
            ]
            for profile in profiles:
                cells = [
                    _fmt(warmstart_by_arm.get(arm, {}).get(profile, float("nan")), 3)
                    for arm in treatment_arms
                ]
                lines.append(f"| {profile} | " + " | ".join(cells) + " |")
        lines.append("")

    profiles_greedy = [p for p in PROFILE_ORDER if any(p in paired for paired in paired_by_arm.values())]
    lines += _greedy_share_lines(greedy_share_by_arm, profiles_greedy, all_arms)

    for age in ages:
        lines += [f"## Net RL reward at age {age} (primary gate)", ""]
        lines += [
            "| Profile | Arm | Baseline mean | Treatment mean | Mean Δ | 95% CI | Sign agr. | Verdict |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for arm in treatment_arms:
            paired = paired_by_arm.get(arm, {})
            for profile in [p for p in PROFILE_ORDER if p in paired]:
                age_block = paired[profile]["ages"].get(age, {})
                v = age_block.get("verdicts", {}).get(PRIMARY_GATE_METRIC, {})
                verdict = "robust" if v.get("robust") else "no robust effect"
                lines.append(
                    f"| {profile} | {arm} "
                    f"| {_fmt(age_block.get('baseline_means', {}).get(PRIMARY_GATE_METRIC), 3)} "
                    f"| {_fmt(age_block.get('treatment_means', {}).get(PRIMARY_GATE_METRIC), 3)} "
                    f"| {_fmt(v.get('mean_delta'), 3)} "
                    f"| {_fmt(v.get('ci95'), 3)} "
                    f"| {_fmt(v.get('sign_agreement'), 2)} "
                    f"| {verdict} |"
                )
        lines.append("")

    lines += ["## Headline", ""]
    robust_hits = _collect_robust_hits(paired_by_arm, ages)
    if robust_hits:
        lines.append("Robust early-life RL-reward gains vs baseline:")
        lines += [f"- {hit}" for hit in robust_hits]
    else:
        lines.append(
            "**No robust early-life RL-reward gain** for any treatment arm vs "
            f"{baseline_arm}. Richer payloads do not clear the #904 gate on this metric."
        )
    lines.append("")
    return "\n".join(lines)


def _load_arm(
    arm_dir: Path,
    label: str,
    profiles: Sequence[str],
    ages: Sequence[int],
) -> Tuple[Dict[str, Dict[int, Dict[str, Any]]], Dict[str, List[float]], Dict[str, List[Dict[str, Any]]]]:
    """Load per-run early-life data for one arm.

    Returns
    -------
    per_profile : mapping profile -> seed -> run data dict
    warmstart   : mapping profile -> list of per-run warm-start rates
    ecology     : mapping profile -> list of per-run ecology context dicts
                  (keys: ``final_population``, ``configured_max_population``,
                  ``saturation_ratio``).
    """
    runs = _discover_arm_runs(arm_dir, profiles)
    per_profile: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    warmstart: Dict[str, List[float]] = defaultdict(list)
    ecology: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for profile, seed_dirs in runs.items():
        for seed, run_dir in seed_dirs:
            db = _find_db(run_dir)
            if db is None:
                print(f"  [{label}] {run_dir}: no .db, skipping", file=sys.stderr)
                continue
            warmup = _read_warmup(run_dir)
            data = _extract_run_early_life(db, warmup, ages)
            if data is None:
                print(f"  [{label}] {run_dir}: no offspring, skipping", file=sys.stderr)
                continue
            data["newborn_greedy_share"] = _read_newborn_greedy_share(run_dir)
            per_profile[profile][seed] = data
            rate = _read_warmstart_rate(run_dir)
            if rate is not None and not math.isnan(rate):
                warmstart[profile].append(rate)
            eco = _read_ecology_context(run_dir)
            if eco:
                ecology[profile].append(eco)
            print(
                f"  [{label}] {profile} seed={seed}: "
                f"{data['n_offspring']} offspring, warmup={warmup}"
                + (
                    f", final_pop={eco.get('final_population', '?')}"
                    f"/{eco.get('configured_max_population', '?')}"
                    if eco
                    else ""
                )
            )
    return dict(per_profile), dict(warmstart), dict(ecology)


def _resolve_treatment_arms(args: argparse.Namespace) -> List[str]:
    if getattr(args, "treatment_arms", None):
        return list(args.treatment_arms)
    return [args.treatment_arm]


def _run_single_pair_analysis(
    ab_dir: Path,
    baseline_arm: str,
    treatment_arm: str,
    profiles: Sequence[str],
    ages: Sequence[int],
    output_dir: Path,
) -> int:
    baseline_dir = ab_dir / baseline_arm
    treatment_dir = ab_dir / treatment_arm
    if not baseline_dir.is_dir() or not treatment_dir.is_dir():
        print(f"Expected arm dirs {baseline_dir} and {treatment_dir}", file=sys.stderr)
        return 1

    print(f"Loading baseline arm ({baseline_arm})...")
    baseline, _, baseline_ecology = _load_arm(baseline_dir, baseline_arm, profiles, ages)
    print(f"Loading treatment arm ({treatment_arm})...")
    treatment, warmstart_raw, treatment_ecology = _load_arm(
        treatment_dir, treatment_arm, profiles, ages
    )

    warmstart_rates = {p: _mean(v) for p, v in warmstart_raw.items() if v}

    paired: Dict[str, Dict[str, Any]] = {}
    for profile in profiles:
        b = baseline.get(profile, {})
        t = treatment.get(profile, {})
        if not b or not t:
            continue
        paired[profile] = _pair_profile(b, t, ages)

    if not paired:
        print("No paired profiles found; nothing to compare.", file=sys.stderr)
        return 1

    ecology_by_arm = {
        baseline_arm: {
            p: _summarize_ecology(baseline_ecology.get(p, []))
            for p in paired
        },
        treatment_arm: {
            p: _summarize_ecology(treatment_ecology.get(p, []))
            for p in paired
        },
    }
    greedy_share_by_arm = {
        baseline_arm: _greedy_share_by_profile(baseline),
        treatment_arm: _greedy_share_by_profile(treatment),
    }
    summary = {
        "baseline_arm": baseline_arm,
        "treatment_arm": treatment_arm,
        "ages": list(ages),
        "profiles_analyzed": [p for p in PROFILE_ORDER if p in paired],
        "warmstart_rates": warmstart_rates,
        "newborn_greedy_share_by_arm": greedy_share_by_arm,
        "ecology_by_arm": ecology_by_arm,
        "paired": paired,
        "rl_reward_curves": {
            "baseline": {
                p: {s: baseline[p][s]["rl_reward_curve"] for s in baseline.get(p, {})}
                for p in paired
            },
            "treatment": {
                p: {s: treatment[p][s]["rl_reward_curve"] for s in treatment.get(p, {})}
                for p in paired
            },
        },
        "survival_curves": {
            "baseline": {
                p: {s: baseline[p][s]["survival_curve"] for s in baseline.get(p, {})}
                for p in paired
            },
            "treatment": {
                p: {s: treatment[p][s]["survival_curve"] for s in treatment.get(p, {})}
                for p in paired
            },
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "early_life_summary.json"
    summary_path.write_text(
        json.dumps(_json_safe(summary), indent=2, allow_nan=False, default=str),
        encoding="utf-8",
    )
    md_path = output_dir / "early_life_summary.md"
    md_path.write_text(
        _build_markdown(paired, warmstart_rates, ages, baseline_arm, treatment_arm,
                        ecology_by_arm=ecology_by_arm, greedy_share_by_arm=greedy_share_by_arm),
        encoding="utf-8",
    )
    print(f"\nDone. Outputs in: {output_dir}")
    print(f"  summary JSON : {summary_path}")
    print(f"  summary MD   : {md_path}")
    return 0


def _run_multi_arm_analysis(
    ab_dir: Path,
    baseline_arm: str,
    treatment_arms: Sequence[str],
    profiles: Sequence[str],
    ages: Sequence[int],
    output_dir: Path,
) -> int:
    baseline_dir = ab_dir / baseline_arm
    if not baseline_dir.is_dir():
        print(f"Expected baseline dir {baseline_dir}", file=sys.stderr)
        return 1
    for arm in treatment_arms:
        if not (ab_dir / arm).is_dir():
            print(f"Expected treatment dir {ab_dir / arm}", file=sys.stderr)
            return 1

    print(f"Loading baseline arm ({baseline_arm})...")
    baseline, _, baseline_ecology = _load_arm(baseline_dir, baseline_arm, profiles, ages)

    paired_by_arm: Dict[str, Dict[str, Dict[str, Any]]] = {}
    warmstart_by_arm: Dict[str, Dict[str, float]] = {}
    ecology_by_arm: Dict[str, Dict[str, Dict[str, Any]]] = {
        baseline_arm: {
            p: _summarize_ecology(baseline_ecology.get(p, []))
            for p in baseline
        }
    }
    greedy_share_by_arm = {baseline_arm: _greedy_share_by_profile(baseline)}
    profiles_analyzed: List[str] = []

    for arm in treatment_arms:
        print(f"Loading treatment arm ({arm})...")
        treatment, warmstart_raw, treatment_ecology = _load_arm(
            ab_dir / arm, arm, profiles, ages
        )
        warmstart_by_arm[arm] = {p: _mean(v) for p, v in warmstart_raw.items() if v}
        greedy_share_by_arm[arm] = _greedy_share_by_profile(treatment)
        ecology_by_arm[arm] = {
            p: _summarize_ecology(treatment_ecology.get(p, []))
            for p in treatment
        }
        paired: Dict[str, Dict[str, Any]] = {}
        for profile in profiles:
            b = baseline.get(profile, {})
            t = treatment.get(profile, {})
            if not b or not t:
                continue
            paired[profile] = _pair_profile(b, t, ages)
        if paired:
            paired_by_arm[arm] = paired
            for profile in paired:
                if profile not in profiles_analyzed:
                    profiles_analyzed.append(profile)

    if not paired_by_arm:
        print("No paired profiles found across treatment arms.", file=sys.stderr)
        return 1

    summary = {
        "baseline_arm": baseline_arm,
        "treatment_arms": list(treatment_arms),
        "ages": list(ages),
        "profiles_analyzed": [p for p in PROFILE_ORDER if p in profiles_analyzed],
        "warmstart_by_arm": warmstart_by_arm,
        "newborn_greedy_share_by_arm": greedy_share_by_arm,
        "ecology_by_arm": ecology_by_arm,
        "paired_by_arm": paired_by_arm,
        "robust_hits": _collect_robust_hits(paired_by_arm, ages),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "early_life_ladder_summary.json"
    summary_path.write_text(
        json.dumps(_json_safe(summary), indent=2, allow_nan=False, default=str),
        encoding="utf-8",
    )
    md_path = output_dir / "early_life_ladder_summary.md"
    md_path.write_text(
        _build_multi_arm_markdown(
            paired_by_arm, warmstart_by_arm, ages, baseline_arm, treatment_arms,
            ecology_by_arm=ecology_by_arm,
            greedy_share_by_arm=greedy_share_by_arm,
        ),
        encoding="utf-8",
    )
    print(f"\nDone. Outputs in: {output_dir}")
    print(f"  ladder JSON : {summary_path}")
    print(f"  ladder MD   : {md_path}")
    return 0

def _json_safe(obj: Any) -> Any:
    """Recursively replace non-finite floats with ``None`` for portable JSON.

    ``json.dumps`` emits bare ``NaN``/``Infinity`` tokens by default, which are
    invalid in strict JSON (and break JS / non-Python consumers). Mapping them
    to ``null`` keeps the file parseable everywhere.
    """
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


# ── Driver ─────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Measure early-life offspring fitness across A/B inheritance arms.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--ab-dir",
        type=str,
        required=True,
        help="Root dir containing arm sub-directories.",
    )
    parser.add_argument("--baseline-arm", type=str, default="baldwinian")
    parser.add_argument(
        "--treatment-arm",
        type=str,
        default="lamarckian",
        help="Single treatment arm (legacy two-arm mode).",
    )
    parser.add_argument(
        "--treatment-arms",
        nargs="+",
        default=None,
        metavar="ARM",
        help=(
            "Multiple treatment arms, each paired against baseline (#904 ladder). "
            "When set, overrides --treatment-arm."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Defaults to <ab-dir>/early_life.",
    )
    parser.add_argument(
        "--profiles",
        nargs="+",
        default=list(PROFILE_ORDER),
        choices=list(PROFILE_ORDER),
        metavar="PROFILE",
    )
    parser.add_argument("--ages", nargs="+", type=int, default=list(DEFAULT_AGES))
    args = parser.parse_args()

    ab_dir = Path(args.ab_dir)
    output_dir = Path(args.output_dir) if args.output_dir else ab_dir / "early_life"
    ages = sorted(set(int(a) for a in args.ages))
    treatment_arms = _resolve_treatment_arms(args)

    if len(treatment_arms) == 1:
        return _run_single_pair_analysis(
            ab_dir,
            args.baseline_arm,
            treatment_arms[0],
            args.profiles,
            ages,
            output_dir,
        )
    return _run_multi_arm_analysis(
        ab_dir,
        args.baseline_arm,
        treatment_arms,
        args.profiles,
        ages,
        output_dir,
    )


if __name__ == "__main__":
    raise SystemExit(main())
