#!/usr/bin/env python3
"""Plot individual-seed late assortment and paired differences."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIG = RESULTS / "figures"


def main() -> None:
    records = json.loads((RESULTS / "main_records.json").read_text(encoding="utf-8"))
    seeds = [int(s) for s in json.loads((ROOT / "main_seeds.json").read_text(encoding="utf-8"))]
    by_key = {(r["arm"], int(r["seed"])): r for r in records}
    slow = [float(by_key[("slow", s)]["assortment_late"]) for s in seeds]
    fast = [float(by_key[("fast", s)]["assortment_late"]) for s in seeds]
    diffs = [s - f for s, f in zip(slow, fast, strict=True)]
    FIG.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(seeds, fast, "o-", label="fast (max_movement 8)")
    ax.plot(seeds, slow, "s-", label="slow (max_movement 2)")
    ax.set_xlabel("Seed")
    ax.set_ylabel("Late founding-lineage excess assortment")
    ax.set_title("Late assortment by seed")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "assortment_by_seed.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axhline(0.0, color="black", linewidth=1)
    ax.axhline(0.05, color="gray", linestyle="--", linewidth=1, label="smallest effect 0.05")
    ax.axhline(-0.05, color="gray", linestyle="--", linewidth=1)
    ax.plot(seeds, diffs, "o-")
    ax.set_xlabel("Seed")
    ax.set_ylabel("Slow minus fast")
    ax.set_title("Paired assortment difference by seed")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "paired_diff_by_seed.png", dpi=140)
    plt.close(fig)
    print(f"wrote figures under {FIG}")


if __name__ == "__main__":
    main()
