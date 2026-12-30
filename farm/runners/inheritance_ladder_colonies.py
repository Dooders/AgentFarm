"""Score whole colonies grown under different birth rules (Stage 2 of the dose ladder).

:func:`score_colony` reads a finished colony's birth log and database and returns one
small record: a row for every newborn, and the population and food at every step. The
tests in :mod:`farm.runners.inheritance_ladder_colonies_analysis` need nothing else, so
the database can be deleted once the record is saved.

Protocol: ``docs/research/experiments/intrinsic_evolution/inheritance_dose_ladder.md``.
"""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from collections.abc import Sequence
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from typing import Any

from farm.runners.inheritance_ladder import DEFAULT_AGES, ColonySettings, colony_status
from farm.runners.intrinsic_evolution_experiment import BIRTH_LOG_FILENAME

# What a newborn that inherited is called, by the dose it got.
_START_BY_DOSE = {0.0: "copied", 1.0: "full"}


def _read_births(colony_dir: Path) -> list[dict[str, Any]]:
    lines = (colony_dir / BIRTH_LOG_FILENAME).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _start(birth: dict[str, Any]) -> str:
    """Name what a newborn got: ``"cold"``, ``"full"`` or ``"copied"``."""
    if birth["outcome"] == "cold":
        return "cold"
    if birth["outcome"] != "applied" or birth["dose"] not in _START_BY_DOSE:
        # It was meant to inherit and did not, so its colony did not follow its birth rule.
        raise ValueError(f"{birth['child_id']} did not get its start: {birth['outcome']}, dose {birth['dose']}.")
    return _START_BY_DOSE[birth["dose"]]


def _read_steps(con: sqlite3.Connection, num_steps: int) -> tuple[list[int], list[float | None]]:
    """Return the living agents and the food left in the world after each step.

    A colony that dies out stops being simulated. It counts as zero agents from then on,
    and what food would be left is unknown.
    """
    rows = {
        int(step): (int(agents), float(food))
        for step, agents, food in con.execute("SELECT step_number, total_agents, total_resources FROM simulation_steps")
        # The run writes one more row after its last step.
        if step < num_steps
    }
    last = max(rows, default=-1)
    if len(rows) != last + 1 or (last < num_steps - 1 and rows.get(last, (1, 0.0))[0] > 0):
        raise ValueError(f"The database holds {len(rows)} of {num_steps} steps, and the colony had not died out.")
    after_the_end = num_steps - len(rows)
    population = [rows[step][0] for step in range(len(rows))] + [0] * after_the_end
    food_left = [round(rows[step][1], 4) for step in range(len(rows))] + [None] * after_the_end
    return population, food_left


def _reached_cap(con: sqlite3.Connection, population: Sequence[int], max_population: int) -> bool:
    """Return whether the colony ever hit the cap, including within a step.

    End-of-step snapshots can fall back below the cap after a death. A refused
    reproduce action still records the population that blocked the birth.
    """
    if max(population, default=0) >= max_population:
        return True
    for (details,) in con.execute(
        "SELECT details FROM agent_actions WHERE action_type = 'reproduce' AND details IS NOT NULL"
    ):
        parsed = json.loads(details) or {}
        current = parsed.get("current_population")
        cap = parsed.get("max_population")
        if current is not None and cap is not None and int(current) >= int(cap) >= max_population:
            return True
    return False


def _read_gathers(con: sqlite3.Connection) -> dict[str, list[tuple[int, float]]]:
    """Return what each agent gathered, as ``(step, amount)`` pairs."""
    gathers: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for agent_id, step, details in con.execute(
        "SELECT agent_id, step_number, details FROM agent_actions WHERE action_type = 'gather' AND details IS NOT NULL"
    ):
        amount = (json.loads(details) or {}).get("amount_gathered")
        if amount:
            gathers[agent_id].append((int(step), float(amount)))
    return gathers


def _by_age(events: Sequence[tuple[int, float]], birth: int, last_step: int) -> dict[str, float | None]:
    """Add up a newborn's events by each age. ``None`` if the run ended before that age.

    A newborn first acts in the step after its birth. One that dies keeps its totals.
    """
    return {
        str(age): round(sum(value for step, value in events if birth < step <= birth + age), 4)
        if birth + age <= last_step
        else None
        for age in DEFAULT_AGES
    }


def score_colony(colony_dir: str | Path) -> dict[str, Any]:
    """Return one finished colony's settings, newborns, population and food.

    Every newborn has one row, in the order they were born:

    - ``start``: ``"cold"``, ``"full"`` or ``"copied"``.
    - ``food`` and ``offspring``: totals by each age in ``DEFAULT_AGES``, or ``None``
      where the planned run was too short to reach it.
    - ``inherited_in_a_row``: how many births in a row inherited, up to and including
      this one. ``parent_inherited_in_a_row`` is the same count for its parent.
    - ``parent_training_updates``: how much its parent had trained by then.

    ``population``, ``food_left`` and ``food_gathered`` have one entry per step.
    ``reached_cap`` is true if the population ever hit the cap, including a birth
    that was refused after the cap was reached and before a later death.

    Raises ``ValueError`` if the colony is not finished, if its database is missing steps,
    or if a newborn did not get the start its birth rule gave it.
    """
    colony_dir = Path(colony_dir)
    status = colony_status(colony_dir)
    if status not in ("ready", "died_out"):
        raise ValueError(f"No finished colony to score in {colony_dir} (status: {status}).")
    settings = ColonySettings.read(colony_dir)
    databases = sorted(colony_dir.glob("*.db"))
    if len(databases) != 1:
        raise ValueError(f"Expected one database in {colony_dir}; found {len(databases)}.")

    with closing(sqlite3.connect(str(databases[0]))) as con:
        population, food_left = _read_steps(con, settings.num_steps)
        gathers = _read_gathers(con)
        deaths = dict(con.execute("SELECT agent_id, death_time FROM agents"))
        reached_cap = _reached_cap(con, population, settings.max_population)

    births = _read_births(colony_dir)
    unknown = [birth["child_id"] for birth in births if birth["child_id"] not in deaths]
    if unknown:
        raise ValueError(f"{len(unknown)} newborns in the birth log are not in the database, such as {unknown[0]}.")

    children: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for birth in births:
        children[birth["parent_id"]].append((birth["step"], 1))

    last_step = settings.num_steps - 1
    in_a_row: dict[str, int] = {}  # Founders are not in it: they inherited nothing.
    newborns = []
    for birth in births:
        child, parent, step, start = birth["child_id"], birth["parent_id"], birth["step"], _start(birth)
        in_a_row[child] = 0 if start == "cold" else in_a_row.get(parent, 0) + 1
        newborns.append(
            {
                "id": child,
                "parent_id": parent,
                "step": step,
                "death_step": deaths[child],
                "start": start,
                "inherited_in_a_row": in_a_row[child],
                "parent_inherited_in_a_row": in_a_row.get(parent, 0),
                "parent_age": birth["parent_age"],
                "parent_training_updates": birth["parent_training_updates"],
                "food": _by_age(gathers.get(child, ()), step, last_step),
                "offspring": _by_age(children.get(child, ()), step, last_step),
            }
        )

    food_gathered = [0.0] * settings.num_steps
    for events in gathers.values():
        for step, amount in events:
            if step <= last_step:
                food_gathered[step] += amount
    return {
        **asdict(settings),
        "population": population,
        "food_left": food_left,
        "food_gathered": [round(amount, 4) for amount in food_gathered],
        "reached_cap": reached_cap,
        "newborns": newborns,
    }
