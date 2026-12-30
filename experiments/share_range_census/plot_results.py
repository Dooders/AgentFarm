#!/usr/bin/env python3
"""Plot individual-seed late census and paired differences."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"


def main() -> None:
    primary = json.loads((RESULTS / "results.json").read_text(encoding="utf-8"))
    seeds = primary["seeds"]
    local = primary["local_census"]
    wide = primary["wide_census"]
    FIGURES.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(seeds, wide, "o-", label="wide (share_range 30)")
    ax.plot(seeds, local, "s-", label="local (share_range 6)")
    ax.set_xlabel("Seed")
    ax.set_ylabel("Living census at step 400")
    ax.set_title("Late census by seed")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "census_by_seed.png", dpi=140)
    plt.close(fig)

    deltas = [a - b for a, b in zip(local, wide)]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.bar([str(s) for s in seeds], deltas)
    ax.tick_params(axis="x", labelrotation=90)
    ax.set_xlabel("Seed")
    ax.set_ylabel("Local minus wide census")
    ax.set_title("Paired difference by seed")
    fig.tight_layout()
    fig.savefig(FIGURES / "paired_diff_by_seed.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
