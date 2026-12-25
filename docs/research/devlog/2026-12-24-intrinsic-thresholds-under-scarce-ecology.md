---
layout: page
title: "Scarce ecology crosses a persistence floor"
plain_version: 2026-12-24-intrinsic-thresholds-under-scarce-ecology.plain.md
---

Wildlife ecology treats a threshold as a small change in a driver that
produces a large, often irreversible change in persistence. This experiment
asks whether an intrinsically evolving AgentFarm population shows that
pattern when habitat productivity, fragmentation, founding size, or
community mix is moved along a ladder.

**Short answer:** yes for persistence, under a scarce default ecology.
Populations peak near step 50 and fall hard between steps 60 and 120.
At step 400, regeneration 0.16 persists in every seed and regeneration
0.08 persists in none. Founding size 3 stays near 3. A community with no
Control agents persists in 2 of 5 seeds. Fragmentation crosses only after
the driver also removes usable food nodes. Restoring productivity or that
habitat loss does not bring the census back. Mean evolved `learning_rate`
does not track the productivity ladder, and rolling variance peaks during
the crash.

Design notes:
[intrinsic thresholds](../experiments/intrinsic_thresholds/intrinsic_thresholds.md).

## The world

Each cell is one intrinsic-evolution run. Agents carry a
`HyperparameterChromosome`, offspring inherit and mutate it, and survival
in a shared resource world is the only selection. The development
environment starts 30 agents on a 50×50 map.

The default world is intentionally scarce: 3 starting resources per agent,
8 resource nodes, regeneration amount 1, and a habitat regeneration rate
of 0.16 for every family except productivity. Persistence means a final
census of at least 5. Below 5 living agents, reproduction is blocked.

| Driver | What moves |
| --- | --- |
| `ecological_productivity` | Resource regeneration rate |
| `habitat_fragmentation` | Usable node count, then patch layout |
| `population_mvp` | Founding census |
| `community_mix` | Control-agent fraction, total founders held at 18 |

A threshold is reported when persistence falls by at least 0.2 between
adjacent stress-ordered levels, or when it first drops below 0.5.

## What ran

The longer matrix uses 400 steps and seeds 42, 7, 19, 3, and 11.
Productivity, founding population, and community mix come from a 140-cell
run. The productivity ladder in that run is 0, 0.04, 0.08, 0.10, 0.12,
0.14, and 0.16. Fragmentation was remeasured in 40 cells after the driver
began removing usable nodes. The earlier fragmentation treatment only
relocated the original eight nodes.

```bash
python scripts/run_intrinsic_threshold_experiment.py \
  --environment development --num-steps 400 \
  --seeds 42 7 19 3 11 \
  --productivity-levels 0,0.04,0.08,0.10,0.12,0.14,0.16 \
  --output-dir experiments/intrinsic_thresholds_dynamics

python scripts/analyze_intrinsic_thresholds.py \
  --sweep-dir experiments/intrinsic_thresholds_dynamics
```

Five seeds are enough to see a crossing. They are not enough to pin a
precise critical value.

## The shared time course

![Mean population through time for the 140-cell matrix. The fragmentation panel is the relocate-only treatment.](figures/threshold_trajectories.png)

Most families peak near step 50. At regeneration 0.16 the mean census is
33.2 at step 50, 13.4 at step 100, 8.4 at step 200, and 7.8 at step 399.
A 200-step, two-seed matrix stopped while several of those curves were
still falling. The 400-step horizon is what makes the later floor visible.

The same shape appears in community mix and in the relocate-only
fragmentation panel: an early rise, a steep drop, then a low plateau.
Founding size 3 is the exception. Its mean census is already 3.0 at step
50 and 2.8 at step 399.

## Productivity is a ladder, and 0.16 is the only full pass

![Persistence versus driver in the 140-cell matrix.](figures/threshold_persistence.png)

| Regeneration | Persistence | Mean final census | Extinction |
| ---: | ---: | ---: | ---: |
| 0.00 | 0/5 | 0.0 | 5/5 |
| 0.04 | 0/5 | 0.6 | 3/5 |
| 0.08 | 0/5 | 2.4 | 0/5 |
| 0.10 | 1/5 | 3.2 | 0/5 |
| 0.12 | 2/5 | 6.0 | 0/5 |
| 0.14 | 3/5 | 7.0 | 0/5 |
| 0.16 | 5/5 | 7.6 | 0/5 |

The detector flags 0.14, where persistence falls from 1.0 to 0.6. The
ladder itself is gradual: each step from 0.08 to 0.16 adds surviving
seeds. Regeneration 0.08 still leaves a mean of 2.4 agents, and none of
those runs reach the floor of 5. Regeneration 0.0 goes extinct in every
seed.

At regeneration 0.08 the mean census is 32.8 at step 50, close to the
healthy peak, then 9.0 at step 100 and 2.4 at step 399. The early boom
does not predict the later floor.

Mean `learning_rate` among survivors is 0.100 at 0.08, 0.105 at 0.10,
0.090 at 0.12, 0.130 at 0.14, and 0.100 at 0.16. The gene mean does not
follow the persistence ladder.

## Founding size 3 cannot replace itself

| Founders | Persistence | Mean final census |
| ---: | ---: | ---: |
| 3 | 0/5 | 2.8 |
| 6 | 4/5 | 6.2 |
| 12 | 5/5 | 7.4 |
| 18 | 4/5 | 7.2 |
| 30 | 5/5 | 7.6 |

Founding size 3 stays near 3 for the whole run. The Allee gate blocks
reproduction below a census of 5, so that founding group cannot grow back
to the floor. Founding size 6 grows to a mean of 20.8 at step 100, then
settles to 6.4 at step 399. Four seeds finish at or above 5; one ends at
1. Larger founders also converge toward a census of about 7 to 8.

The detector flags founding size 3, where persistence falls from 0.8 to
0.0. Founding size 18 persists in 4 of 5 seeds, so the ladder is not
strictly monotone above the floor.

## Community mix fails when Control agents are absent

| Control fraction | Persistence | Mean final census | Type diversity |
| ---: | ---: | ---: | ---: |
| 0.00 | 2/5 | 7.0 | 0.31 |
| 0.25 | 5/5 | 8.8 | 0.64 |
| 0.50 | 5/5 | 7.8 | 0.75 |
| 0.75 | 4/5 | 7.6 | 0.53 |
| 1.00 | 5/5 | 9.2 | 0.00 |

The detector flags a Control fraction of 0, where persistence falls from
1.0 at 0.5 to 0.4. A Control-only community persists in every seed, with
type diversity 0. The weak mix is the System/Independent founding
community. A Control fraction of 0.75 persists in 4 of 5 seeds.

## Moving the food nodes was not enough

In the 140-cell matrix, fragmentation only relocated the eight resource
nodes into tighter patches. Persistence stayed at 5/5 at every level, and
the mean final census stayed between 7.6 and 10.0. The isolation index
fell from 0.54 at fragmentation 0 to 0.36 at fragmentation 1. Agents with
a movement range of 8 on a 50×50 map could still reach the food.

The remeasure keeps the patch layout and also removes usable nodes.
Fragmentation 0 keeps all 8 nodes. Fragmentation 1 keeps 2.

![Mean population through time after fragmentation also removes usable nodes.](figures/threshold_fragmentation_trajectories.png)

![Persistence versus fragmentation after habitat loss.](figures/threshold_fragmentation_persistence.png)

| Fragmentation | Nodes left | Persistence | Mean final census |
| ---: | ---: | ---: | ---: |
| 0.00 | 8 | 5/5 | 7.6 |
| 0.25 | 6 | 2/5 | 5.0 |
| 0.50 | 5 | 0/5 | 3.0 |
| 0.75 | 4 | 0/5 | 2.8 |
| 1.00 | 2 | 0/5 | 0.6 |

The detector flags 0.25, where persistence falls from 1.0 to 0.4.
Fragmentation 1.0 goes extinct in 2 of 5 seeds. Higher loss also pulls
the crash earlier: at fragmentation 1.0 the mean census is already about
9 by step 50, while the intact habitat is still near 33.

The isolation index on the remaining nodes stays between 0.37 and 0.54.
The persistence drop tracks how many nodes remain.

## Restore does not recover the census

![Productivity hysteresis in the 140-cell matrix. The fragmentation panel is the relocate-only treatment.](figures/threshold_hysteresis.png)

Productivity hysteresis uses a healthy regeneration of 0.16 and a
degraded regeneration of 0.0. The healthy arm ends at a mean census of
7.6. The degraded arm ends at 0.0. The restore arm ends at 0.2, and every
seed finishes at 0 or 1. Recovery fraction is 0.03.

![Fragmentation hysteresis after habitat loss.](figures/threshold_fragmentation_hysteresis.png)

Fragmentation hysteresis uses healthy 0 and degraded 1. After the
remeasure, the healthy arm ends at 7.6, the degraded arm at 0.6, and the
restore arm at 1.8. The restore arm falls during the degraded third and
stays near 2 after the nodes return. Recovery fraction is 0.17.

The relocate-only fragmentation restore did recover, ending at a mean of
8.6 against a healthy mean of 7.6. That earlier result belongs to the
treatment that never crossed.

## Variance rises with the crash

![Rolling population variance and lag-1 autocorrelation for the productivity sweep.](figures/threshold_early_warning.png)

On the productivity sweep, rolling variance stays low through the early
peak and spikes around steps 60 to 110, while the census is already
falling. Lag-1 autocorrelation is noisy across the same window. These
series mark the crash. They do not give a clear lead before it.

## Limits

- The collapse flag marks a final census below half the founding census.
  A healthy run that starts at 30 and settles near 8 is marked collapsed
  even when it stays above the persistence floor. Read the threshold from
  persistence.
- Development runs cap population, which can hide a high-productivity
  boom.
- Fragmentation here combines habitat loss with patch layout. It does not
  add movement barriers.
- Intrinsic evolution mixes genotype with location and timing. Compare
  seeds, not one lineage.
- The 140-cell fragmentation panels in the combined figures are the
  relocate-only treatment.

## Related docs

- [Intrinsic thresholds design](../experiments/intrinsic_thresholds/intrinsic_thresholds.md)
- [Intrinsic evolution](../experiments/intrinsic_evolution/intrinsic_evolution.md)
