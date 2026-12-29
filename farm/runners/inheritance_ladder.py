"""Inheritance ladder: does a newborn do better by starting from what its parent learned?

The ladder has one dial. Every agent keeps the network it was born with, and a
child starts from its parent's birth network plus a *dose* of what the parent has
learned since (:func:`farm.core.policy_inheritance.apply_dosed_policy_warmstart`).

It is tested in two steps:

1. :func:`run_donor_colony` grows a colony in which every birth starts cold, and
   keeps a checkpoint of the last step.
2. :func:`run_newborn` restores that checkpoint, adds one newborn with a chosen
   start, and follows it. Doing this with every start gives matched runs: the
   same newborn, in the same moment, that differs only in what it inherited.
   Each matched set can be repeated with different luck, to average it out.

The parent can come from another colony, which tests learning in a world it does
not fit.

Stage 2 asks about whole colonies instead. :func:`run_donor_colony` also grows
colonies under the other :data:`BIRTH_RULES`, and
:mod:`farm.runners.inheritance_ladder_colonies` scores them.

Protocol: ``docs/research/experiments/intrinsic_evolution/inheritance_dose_ladder.md``.
"""

from __future__ import annotations

import copy
import json
import os
import random
import tempfile
import zlib
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from farm.config import SimulationConfig
from farm.core.agent.config.component_configs import AgentComponentConfig
from farm.core.agent.factory import AgentFactory
from farm.core.initial_diversity import _apply_chromosome_to_agent
from farm.core.policy_inheritance import training_updates
from farm.core.simulation import create_services_from_environment, run_simulation
from farm.runners.intrinsic_evolution_checkpoint import (
    build_agent_from_record,
    load_checkpoint_payload,
    restore_environment_from_checkpoint,
)
from farm.runners.intrinsic_evolution_experiment import (
    InitialConditionsConfig,
    IntrinsicEvolutionExperiment,
    IntrinsicEvolutionExperimentConfig,
    IntrinsicEvolutionPolicy,
    IntrinsicEvolutionResult,
)

# Two worlds that grow the same food per step (nodes x rate x amount = 4.8, enough
# for about 32 agents at the default metabolism) but put it in different places.
# In "patchy" food is rarely in reach, so finding it means moving. In "spread" it
# is nearly always in reach, but thin.
LADDER_WORLDS: dict[str, dict[str, float]] = {
    "patchy": {"initial_resources": 8, "resource_regen_rate": 0.20, "resource_regen_amount": 3},
    "spread": {"initial_resources": 48, "resource_regen_rate": 0.10, "resource_regen_amount": 1},
}
FOUNDER_FOOD = 10

COLONY_FILENAME = "ladder_colony.json"
CONFIG_FILENAME = "ladder_config.json"
METADATA_FILENAME = "intrinsic_evolution_metadata.json"
DEFAULT_AGES: tuple[int, ...] = (10, 25, 50, 100, 300)

MOST_TRAINED = "most_trained"
LEAST_TRAINED = "least_trained"
DONOR_ROLES: tuple[str, ...] = (MOST_TRAINED, LEAST_TRAINED)

# What the newborns of a colony get, as settings for the ordinary reproduction code.
BIRTH_RULES: dict[str, dict[str, Any]] = {
    # A new random network. The only rule whose colonies can take tested newborns.
    "cold": {"inheritance_mode": "baldwinian"},
    # A coin flip for each birth: cold, or everything the parent has learned.
    "mixed": {"inheritance_mode": "dose", "warmstart_dose": 1.0, "cold_birth_share": 0.5},
    # Everything the parent has learned.
    "full": {"inheritance_mode": "dose", "warmstart_dose": 1.0},
    # The network the parent was born with, and nothing it learned.
    "copied": {"inheritance_mode": "dose", "warmstart_dose": 0.0},
}


@dataclass(frozen=True)
class ColonySettings:
    """How to grow one colony.

    The full simulation config this resolves to is saved beside it, so a restored
    colony keeps the settings it grew with even if the defaults change later.
    """

    world: str
    seed: int
    num_steps: int = 3000
    founders: int = 24
    max_population: int = 48
    newborn_epsilon: float = 0.2
    environment: str = "development"
    control_arm: str | None = None
    births: str = "cold"

    def __post_init__(self) -> None:
        if self.world not in LADDER_WORLDS:
            raise ValueError(f"world must be one of {sorted(LADDER_WORLDS)}; got {self.world!r}.")
        if self.births not in BIRTH_RULES:
            raise ValueError(f"births must be one of {list(BIRTH_RULES)}; got {self.births!r}.")
        if self.founders < 1 or self.max_population < self.founders:
            raise ValueError("founders must be at least 1 and no more than max_population.")

    @classmethod
    def read(cls, colony_dir: str | Path) -> ColonySettings:
        return cls(**json.loads((Path(colony_dir) / COLONY_FILENAME).read_text(encoding="utf-8")))

    def write(self, colony_dir: str | Path) -> None:
        (Path(colony_dir) / COLONY_FILENAME).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    def build_config(self) -> SimulationConfig:
        """Return the simulation config for this colony's world."""
        config = SimulationConfig.from_centralized_config(environment=self.environment)
        config.seed = self.seed
        population = config.population
        for agent_type in ("system_agents", "control_agents", "order_agents", "chaos_agents"):
            setattr(population, agent_type, 0)
        population.independent_agents = self.founders
        population.max_population = self.max_population
        for name, value in LADDER_WORLDS[self.world].items():
            setattr(config.resources, name, value)
        config.agent_behavior.initial_resource_level = FOUNDER_FOOD
        config.database.use_in_memory_db = False
        config.database.persist_db_on_completion = True
        return config

    def build_policy(self) -> IntrinsicEvolutionPolicy:
        """Return the colony's policy: its birth rule, fixed genes, birth networks kept."""
        return IntrinsicEvolutionPolicy(
            mutation_rate=0.0,
            mutation_scale=0.0,
            selection_pressure="none",
            newborn_epsilon=self.newborn_epsilon,
            track_birth_policy=True,
            log_births=True,
            seed=self.seed,
            **BIRTH_RULES[self.births],
        )


@dataclass(frozen=True)
class NewbornStart:
    """What a newborn inherits, as settings for the ordinary reproduction code."""

    mode: str
    dose: float | None = None
    scramble: bool = False

    def apply_to(self, policy: IntrinsicEvolutionPolicy) -> IntrinsicEvolutionPolicy:
        return replace(
            policy,
            inheritance_mode=self.mode,
            warmstart_dose=1.0 if self.dose is None else self.dose,
            warmstart_scramble=self.scramble,
        )


NEWBORN_STARTS: dict[str, NewbornStart] = {
    "cold": NewbornStart("baldwinian"),
    "dose_0": NewbornStart("dose", 0.0),
    "dose_0.25": NewbornStart("dose", 0.25),
    "dose_0.5": NewbornStart("dose", 0.5),
    "dose_0.75": NewbornStart("dose", 0.75),
    "dose_1": NewbornStart("dose", 1.0),
    # Full dose, plus the optimizer state and a slice of past experience.
    "dose_1_memories": NewbornStart("p3", 1.0),
    # Control: a change as large as the parent's that carries nothing it learned.
    "scrambled": NewbornStart("dose", 1.0, scramble=True),
}


def write_colony_config(config: SimulationConfig, colony_dir: str | Path) -> None:
    """Save every simulation setting a colony grows with."""
    (Path(colony_dir) / CONFIG_FILENAME).write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")


def read_colony_config(colony_dir: str | Path) -> SimulationConfig:
    """Return the simulation config a colony grew with, not today's defaults."""
    path = Path(colony_dir) / CONFIG_FILENAME
    if not path.is_file():
        raise ValueError(f"{colony_dir} has no {CONFIG_FILENAME}, so its settings are unknown. Grow it again.")
    return SimulationConfig.from_dict(json.loads(path.read_text(encoding="utf-8")))


def _check_same_settings(host_dir: str | Path, donor_dir: str | Path) -> None:
    """Raise if two colonies differ in anything but their world and seed."""
    # Exploration at birth and colony length are run settings, so the simulation
    # config does not hold them. Both shape what a parent has learned.
    host_values, donor_values = (
        {**read_colony_config(folder).to_dict(), **asdict(ColonySettings.read(folder))}
        for folder in (host_dir, donor_dir)
    )
    expected = {"world", "seed", *(f"resources.{name}" for world in LADDER_WORLDS.values() for name in world)}
    differing = sorted(
        name
        for name in host_values.keys() | donor_values.keys()
        if name not in expected and host_values.get(name) != donor_values.get(name)
    )
    if differing:
        raise ValueError(f"The two colonies grew with different settings: {', '.join(differing)}.")


def run_donor_colony(
    settings: ColonySettings, output_dir: str | Path, *, keep_checkpoint: bool = True
) -> IntrinsicEvolutionResult:
    """Grow one colony under its birth rule, and keep its last checkpoint.

    The checkpoint holds every living agent's networks and replay. Without it a colony
    can still be scored, but no newborn can be tested in it.

    A colony is run in one go. Resuming from a mid-run checkpoint would drop the
    action log that food and offspring counts are read from.
    """
    output_dir = Path(output_dir)
    if (output_dir / COLONY_FILENAME).exists():
        raise FileExistsError(f"{output_dir} already holds a colony. Use a new directory.")
    output_dir.mkdir(parents=True, exist_ok=True)
    config = settings.build_config()
    write_colony_config(config, output_dir)
    settings.write(output_dir)
    return IntrinsicEvolutionExperiment(
        config,
        IntrinsicEvolutionExperimentConfig(
            num_steps=settings.num_steps,
            snapshot_interval=settings.num_steps,
            # A checkpoint due after the last step is never written.
            checkpoint_interval=None if keep_checkpoint else settings.num_steps + 1,
            install_default_initial_diversity=False,
            # The world is already in the config, so no preset may overwrite it.
            initial_conditions=InitialConditionsConfig(profile="legacy"),
            policy=settings.build_policy(),
            output_dir=str(output_dir),
            seed=settings.seed,
            keep_checkpoint=keep_checkpoint,
            control_arm=settings.control_arm,
        ),
    ).run(primary_endpoint="food gathered by age 50")


def donor_training_updates(record: dict[str, Any]) -> int:
    """Return how many updates a checkpointed agent's network had received."""
    return int((record.get("model_state") or {}).get("target_update_iter") or 0)


def select_donors(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Pick the most and the least trained living parents from a checkpoint.

    Ties go to the lower agent ID, so the choice does not depend on list order.
    """
    candidates = [agent for agent in payload.get("agents") or [] if agent.get("birth_policy_state")]
    if len(candidates) < 2:
        raise ValueError(f"Need at least 2 living agents with a saved birth network; found {len(candidates)}.")
    ranked = sorted(candidates, key=lambda agent: (-donor_training_updates(agent), agent["agent_id"]))
    fewest = donor_training_updates(ranked[-1])
    least = min(
        (agent for agent in ranked[1:] if donor_training_updates(agent) == fewest),
        key=lambda agent: agent["agent_id"],
    )
    return {MOST_TRAINED: ranked[0], LEAST_TRAINED: least}


def colony_status(colony_dir: str | Path) -> str:
    """Return ``"missing"``, ``"unfinished"``, ``"control"``, ``"died_out"`` or ``"ready"``.

    A run writes its metadata only when it ends by itself. One that was stopped
    can leave a checkpoint from partway through, so a checkpoint alone does not
    mean the colony is finished. ``"control"`` is a finished colony grown with a
    control arm. Its checkpoint does not hold the control, so its agents would act
    and learn normally once restored, and newborns cannot be tested there.
    ``"died_out"`` means it ended with fewer than the two agents that donor
    selection needs.
    """
    colony_dir = Path(colony_dir)
    if not (colony_dir / COLONY_FILENAME).is_file():
        return "missing"
    if not (colony_dir / METADATA_FILENAME).is_file():
        return "unfinished"
    if ColonySettings.read(colony_dir).control_arm is not None:
        return "control"
    metadata = json.loads((colony_dir / METADATA_FILENAME).read_text(encoding="utf-8"))
    return "ready" if metadata["final_population"] >= 2 else "died_out"


def _load_colony(colony_dir: str | Path) -> tuple[ColonySettings, dict[str, Any]]:
    status = colony_status(colony_dir)
    payload = load_checkpoint_payload(str(colony_dir)) if status == "ready" else None
    if payload is None:
        raise ValueError(f"No finished colony to restore in {colony_dir} (status: {status}).")
    return ColonySettings.read(colony_dir), payload


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _snapshot(newborn: Any) -> dict[str, Any]:
    """Return the newborn's totals so far. A dead newborn keeps what it had."""
    return {
        "food_gathered": float(newborn.food_gathered),
        # The reward it trains on. Genes are fixed here, so every newborn is scored alike.
        "reward": float(newborn.total_reward),
        "alive": bool(newborn.alive),
        "offspring": int(newborn.get_component("reproduction").offspring_created),
        "training_updates": training_updates(newborn),
    }


def run_newborn(
    host_dir: str | Path,
    donor_dir: str | Path,
    donor_role: str,
    start_name: str,
    *,
    steps: int = 100,
    ages: Sequence[int] = DEFAULT_AGES,
    newborn_epsilon: float | None = None,
    repeat: int = 0,
) -> dict[str, Any]:
    """Add one newborn to a restored colony and follow it for ``steps`` steps.

    Args:
        host_dir: Colony the newborn is born into.
        donor_dir: Colony its parent comes from. The same directory as
            ``host_dir`` means it is born at home, beside its parent. Otherwise it
            is placed beside a randomly chosen agent, the same one for every start.
        donor_role: ``"most_trained"`` or ``"least_trained"``.
        start_name: A key of :data:`NEWBORN_STARTS`.
        steps: How long to follow the newborn.
        ages: Ages to report. Those beyond ``steps`` are left out.
        newborn_epsilon: Exploration rate at birth. Defaults to the host colony's.
        repeat: Which repeat this is. Each has its own luck from birth on: every
            random draw, where food regrows, the random network under ``cold`` and,
            away from home, which agent the newborn is placed beside.

    Returns:
        One flat record with the newborn's totals at each age under ``by_age``.

    Runs that share every argument except ``start_name`` begin from the same world,
    the same newborn and the same random state. Everyone else born during the run
    starts cold.
    """
    if donor_role not in DONOR_ROLES:
        raise ValueError(f"donor_role must be one of {list(DONOR_ROLES)}; got {donor_role!r}.")
    if start_name not in NEWBORN_STARTS:
        raise ValueError(f"start_name must be one of {list(NEWBORN_STARTS)}; got {start_name!r}.")
    if steps < 1:
        raise ValueError("steps must be at least 1.")
    if repeat < 0:
        raise ValueError("repeat must be 0 or more.")

    host, payload = _load_colony(host_dir)
    at_home = Path(host_dir).resolve() == Path(donor_dir).resolve()
    donor_colony, donor_payload = (host, payload) if at_home else _load_colony(donor_dir)
    if host.births != "cold" or donor_colony.births != "cold":
        raise ValueError("Newborns are only tested in colonies where every other birth starts cold.")
    config = read_colony_config(host_dir)
    if not at_home:
        _check_same_settings(host_dir, donor_dir)
    donor_record = select_donors(donor_payload)[donor_role]
    del donor_payload

    # Names the matched set, so everything derived from it is shared by all starts.
    set_key = f"{host.world}:{host.seed}:{donor_colony.world}:{donor_colony.seed}:{donor_role}:{repeat}"
    set_seed = zlib.crc32(set_key.encode("utf-8"))
    life_seed = zlib.crc32(f"{set_key}:life".encode())

    colony_policy = host.build_policy()
    if newborn_epsilon is not None:
        colony_policy = replace(colony_policy, newborn_epsilon=newborn_epsilon)
    policy_rng = random.Random(host.seed)
    first_step = int(payload["logical_step"])

    # The restored environment opens a throwaway database file while it is built.
    with tempfile.TemporaryDirectory() as scratch:
        environment = restore_environment_from_checkpoint(
            payload, config=config, path=scratch, policy=colony_policy, policy_rng=policy_rng
        )

        if at_home:
            neighbor_id = donor_record["agent_id"]
        else:
            neighbor_id = random.Random(set_seed).choice(sorted(a.agent_id for a in environment.alive_agent_objects))
        neighbor = next(a for a in environment.alive_agent_objects if a.agent_id == neighbor_id)

        # Building networks draws random numbers. Seed them by set so that every
        # start gets the same cold network underneath.
        _seed_everything(set_seed)
        factory = AgentFactory(create_services_from_environment(environment))
        agent_config = AgentComponentConfig.from_simulation_config(config)
        donor = build_agent_from_record(
            donor_record, factory=factory, agent_config=agent_config, environment=environment
        )
        newborn = factory.create_learning_agent(
            agent_id=environment.get_next_agent_id(),
            position=neighbor.position,
            initial_resources=agent_config.reproduction.offspring_initial_resources,
            config=copy.deepcopy(agent_config),
            environment=environment,
            agent_type=donor.agent_type,
        )
        _apply_chromosome_to_agent(newborn, donor.hyperparameter_chromosome)
        newborn.generation = donor.generation + 1
        if at_home:
            newborn.state._state = newborn.state._state.model_copy(update={"parent_ids": [donor.agent_id]})

        # Same code path as a real birth, under this start's settings.
        start = NEWBORN_STARTS[start_name]
        environment.intrinsic_evolution_policy = start.apply_to(colony_policy)
        outcome = donor._apply_policy_inheritance_if_enabled(newborn)
        environment.intrinsic_evolution_policy = colony_policy
        if outcome != ("cold" if start.mode == "baldwinian" else "applied"):
            raise RuntimeError(f"Newborn start {start_name!r} was not applied: {outcome}.")
        epsilon = float(newborn.behavior.decision_module.algorithm.epsilon)

        environment.add_agent(newborn)
        del payload

        # Everything from the first step on is this repeat's own luck. Food regrows
        # from its own seed, not from the shared random state, so set that too.
        _seed_everything(life_seed)
        policy_rng.seed(life_seed)
        environment.resource_manager.seed_value = life_seed

        reported_ages = [age for age in sorted(set(ages)) if 0 < age <= steps]
        by_age: dict[int, dict[str, Any]] = {}

        def _on_step_end(_environment: Any, step: int) -> None:
            age = step + 1 - first_step
            if age in reported_ages:
                by_age[age] = _snapshot(newborn)

        run_simulation(
            num_steps=first_step + steps,
            config=config,
            environment=environment,
            start_step=first_step,
            on_step_end=_on_step_end,
        )
        # The loop stops early if everyone dies, the newborn included.
        for age in reported_ages:
            by_age.setdefault(age, _snapshot(newborn))

    return {
        "host_world": host.world,
        "host_seed": host.seed,
        "donor_world": donor_colony.world,
        "donor_seed": donor_colony.seed,
        "donor_role": donor_role,
        "donor_id": donor_record["agent_id"],
        "donor_training_updates": donor_training_updates(donor_record),
        "at_home": at_home,
        "start": start_name,
        "repeat": repeat,
        "dose": start.dose,
        "newborn_id": newborn.agent_id,
        "newborn_epsilon": epsilon,
        "born_beside": neighbor_id,
        "born_at_step": first_step,
        "steps": steps,
        "by_age": {str(age): by_age[age] for age in reported_ages},
    }


def append_record(path: str | Path, record: dict[str, Any]) -> None:
    """Append one newborn's record to a JSON-lines file."""
    path = Path(path)
    os.makedirs(path.parent, exist_ok=True)
    # An interrupted run can leave its last line cut short. Start a new one, or
    # this record would be joined to it and lost as well.
    existing = path.read_bytes() if path.is_file() else b""
    cut_short = bool(existing) and not existing.endswith(b"\n")
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(("\n" if cut_short else "") + json.dumps(record) + "\n")


def record_key(record: dict[str, Any]) -> tuple[Any, ...]:
    """Return what identifies one planned newborn run."""
    return tuple(
        record[name]
        for name in (
            "host_world",
            "host_seed",
            "donor_world",
            "donor_seed",
            "donor_role",
            "start",
            "repeat",
            "steps",
            "newborn_epsilon",
        )
    )


def read_records(path: str | Path) -> list[dict[str, Any]]:
    """Read newborn records, skipping a line cut short by an interrupted run."""
    if not Path(path).is_file():
        return []
    records = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records
