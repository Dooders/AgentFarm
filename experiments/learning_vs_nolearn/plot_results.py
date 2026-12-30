#!/usr/bin/env python3
"""Plot individual seed census values from the frozen primary result."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
PRIMARY = json.loads((ROOT / "results" / "results.json").read_text(encoding="utf-8"))["primary"]
FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def main() -> None:
    seeds = list(range(1001, 1001 + len(PRIMARY["seed_learning"])))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(seeds, PRIMARY["seed_learning"], "o-", label="learning")
    ax.plot(seeds, PRIMARY["seed_no_learning"], "s-", label="no_learning")
    ax.set_xlabel("Seed")
    ax.set_ylabel("Living census at step 400")
    ax.set_title("Late census by seed")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "census_by_seed.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axhline(3, color="gray", linestyle="--", linewidth=0.8, label="smallest effect that matters")
    ax.plot(seeds, PRIMARY["seed_diff"], "o-")
    ax.set_xlabel("Seed")
    ax.set_ylabel("Learning minus no_learning")
    ax.set_title("Paired census difference by seed")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "paired_diff_by_seed.png", dpi=140)
    plt.close(fig)
    print(FIG / "census_by_seed.png")
    print(FIG / "paired_diff_by_seed.png")


if __name__ == "__main__":
    main()
