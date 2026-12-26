#!/usr/bin/env python3
"""Build the recorded-run data shown on the "How it works" map.

Reads the sample simulation that ships with the docs and writes one compact
JSON file: a frame every few steps for as long as one founding agent lives.

Usage: python scripts/build_how_it_works_data.py
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / "docs" / "sample" / "simulation.db"
OUTPUT = REPO / "docs" / "assets" / "data" / "how-it-works-run.json"

# The founder that the map follows. It has four children and starves at step 425.
FOLLOWED_AGENT = "agent_71009500b1"
STRIDE = 5


def build(connection: sqlite3.Connection, agent_id: str = FOLLOWED_AGENT, stride: int = STRIDE) -> dict:
    """Return the patch positions and one frame per sampled step.

    Frame keys are short to keep the download small: ``t`` step, ``h`` the
    followed agent (x, y, food carried), ``k`` its living children, ``o`` every
    other agent, ``r`` food left in each patch, ``n`` agents alive. ``k`` and
    ``o`` are flat x, y lists.
    """
    death = connection.execute("SELECT death_time FROM agents WHERE agent_id = ?", (agent_id,)).fetchone()[0]
    children = {
        row[0]
        for row in connection.execute(
            "SELECT offspring_id FROM reproduction_events WHERE parent_id = ? AND offspring_id IS NOT NULL",
            (agent_id,),
        )
    }
    patches = connection.execute(
        "SELECT position_x, position_y FROM resource_states WHERE step_number = 0 ORDER BY resource_id"
    ).fetchall()

    frames = []
    for step in sorted({*range(0, death, stride), death - 1}):
        followed, kids, others = [], [], []
        agents = connection.execute(
            "SELECT agent_id, position_x, position_y, resource_level FROM agent_states "
            "WHERE step_number = ? ORDER BY rowid",
            (step,),
        ).fetchall()
        for other_id, x, y, food in agents:
            if other_id == agent_id:
                followed = [round(x, 1), round(y, 1), round(food, 1)]
            elif other_id in children:
                kids += [round(x, 1), round(y, 1)]
            else:
                others += [round(x), round(y)]
        food_left = connection.execute(
            "SELECT amount FROM resource_states WHERE step_number = ? ORDER BY resource_id", (step,)
        ).fetchall()
        frames.append(
            {
                "t": step,
                "h": followed,
                "k": kids,
                "o": others,
                "r": [round(amount) for (amount,) in food_left],
                "n": len(agents),
            }
        )
    return {"patches": [[round(x, 1), round(y, 1)] for x, y in patches], "frames": frames}


def main() -> int:
    # immutable: read the committed file without leaving -shm and -wal files beside it.
    connection = sqlite3.connect(f"file:{SOURCE}?immutable=1", uri=True)
    try:
        data = build(connection)
    finally:
        connection.close()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Wrote {len(data['frames'])} frames to {OUTPUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
