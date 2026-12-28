# Inheritance dose ladder

When does a newborn do better by starting from what its parent learned?

This protocol replaces the five-arm re-run in
[Baldwinian vs Lamarckian A/B](inheritance_mode_ab.md). It is a design with working
code. No runs have been made yet.

Issues: [#1330](https://github.com/Dooders/AgentFarm/issues/1330) (the dose),
[#1271](https://github.com/Dooders/AgentFarm/issues/1271) (the re-run it replaces)

## Why the July ladder is not repeated

- **The engine was broken.** Agents could not move and saw almost no food. See
  [Engine changes](../../engine-changes.md).
- **The arms were not in order of size.** `p4` was written up as the richest payload.
  `apply_p4_policy_warmstart` passes on weights only, averaged 50/50 with an unrelated
  random network, so it carried the least. "More payload, more harm" does not follow
  from the July numbers.
- **The score now depends on genes.** Since
  [#1197](https://github.com/Dooders/AgentFarm/pull/1197), `total_reward` uses each
  agent's own reward genes, which mutate. Arms can differ in reward without differing in
  behavior.

## The dose

Every agent keeps a copy of the network it was born with. The difference from its
current network is what it has learned, and a child gets a share of it:

`child = parent at birth + dose × (parent now − parent at birth)`

| Start | What the newborn gets | What it tests |
| --- | --- | --- |
| `cold` | A new random network | Baseline (`baldwinian`) |
| `dose_0` | The network its parent was born with | Whether copying does anything by itself |
| `dose_0.25`, `dose_0.5`, `dose_0.75` | Part of the parent's learning | Whether some is better than all |
| `dose_1` | The parent's current network | The same as `lamarckian` |
| `dose_1_memories` | Dose 1, the optimizer state and 64 past experiences | The same as `p3` |
| `scrambled` | A change as large as the parent's, shuffled within each weight tensor | Whether any harm is only disruption |

The first donors all start from random networks, so `cold` and `dose_0` should match in
Stage 1. A gap means a bug.

In code this is `inheritance_mode="dose"` with `warmstart_dose` and
`warmstart_scramble` on `IntrinsicEvolutionPolicy`. It is off by default.

## Two worlds

Both grow 4.8 food per step, enough for about 32 agents at 0.15 food per agent per step.

| World | Food nodes | Regrowth chance | Amount | Average nodes in reach |
| --- | ---: | ---: | ---: | ---: |
| `patchy` | 8 | 0.20 | 3 | 0.4 |
| `spread` | 48 | 0.10 | 1 | 2.2 |

The three July profiles grew enough for 90 to 115 agents under a cap of 32, so foraging
skill hardly mattered. These values are a starting point, and the pilot may change them.

## Held fixed

- 24 independent founders with 10 food each, and a population cap of 48.
- Every gene at its default, with no mutation. `selection_pressure="none"`.
- Newborn exploration at 0.2 for every start.
- Control colonies (`--control-arm random`) seed each agent's action RNG from
  the run seed and `agent_id`, so founders and newborns keep independent
  streams. Checkpoints save that RNG state, so a resumed random-arm colony
  matches an uninterrupted run.

## Stages

1. **Pilot.** Six seeds that are not used again. It checks that:
   - learning colonies gather more food than `random` and `no_learning` ones
     (`--control-arm`),
   - both worlds keep a colony alive,
   - newborns do worse with a parent from the other world,
   - food by age 50 ranks newborns by offspring at age 300, with an average rank
     correlation of at least 0.3 (`food-check`).
2. **Stage 1, matched newborns.** 24 seeds. Restore one moment once per start and follow
   the same newborn. Parents are the most and the least trained agents alive. Each is
   tested at home and in the other world: 1,536 runs of 100 steps, with `dose_0` and
   `dose_1` run on to 300.
3. **Stage 2, living colonies.** Each birth draws its start at random. Needs code that
   does not exist yet.
4. **Stage 3, evolved dose.** The dose becomes a gene. Needs code that does not exist
   yet.

## Measures

**Primary:** food gathered in the first 50 steps of life, counting every newborn. One
that dies keeps the total it had.

**Primary tests:** paired t-tests on seed averages, for parents with the most training,
with Holm correction across the two.

1. At home, `dose_1` gathers more than `dose_0`.
2. That advantage is smaller in the other world.

**Smallest effect that matters:** 10% of what a cold newborn gathers by age 50. "No
effect" is claimed only when the whole 95% interval is inside ±10%.

**Secondary:** offspring by age 300, food from age 51 to 300, survival, training updates.

## Run

```bash
ROOT=experiments/inheritance_dose_ladder

PYTHONHASHSEED=0 python scripts/run_inheritance_ladder.py colonies \
  --output-dir $ROOT/colonies --seeds 1 2 3

python scripts/run_inheritance_ladder.py food-check --colonies $ROOT/colonies

PYTHONHASHSEED=0 python scripts/run_inheritance_ladder.py newborns \
  --colonies $ROOT/colonies --output-dir $ROOT/newborns --seeds 1 2 3
```

Add `--dry-run` to list the runs first. `newborns` skips runs it has already recorded, and
seeds can run side by side.

Each colony directory holds:

- its checkpoint, which has every living agent's networks, birth network and replay, so
  allow for a large file,
- `births.jsonl`, one row per birth with the parent's age and training updates,
- the simulation database.

Each line in `newborns/seed_N.jsonl` is one newborn, with its food, survival, offspring
and training updates at ages 10, 25, 50, 100 and 300.

## Limits

- Moving picks a random direction, so agents can learn when to move but not where. There
  may be little skill to pass on. The pilot is there to find out.
- Stage 1 adds one child to a settled colony. It does not show what happens when every
  child inherits.
- Runs in a matched set share their random state at birth and drift apart once the
  newborns act differently.
