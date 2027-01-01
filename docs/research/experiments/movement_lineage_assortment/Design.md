# Movement step and founding-lineage assortment: frozen design

**Status:** Frozen before the main runs.
**Engine commit:** `b176317fbd56b9804e07056bc9dce2181bd576fe`
**Runner:** `farm.experiments.movement_lineage_assortment`

## Question

In the AgentFarm development ecology, does cutting `max_movement` from 8 to 2 raise founding-lineage spatial assortment of living agents over steps 300 to 399?

## Primary hypothesis

Cutting `max_movement` from 8 to 2 raises founding-lineage spatial assortment. Offspring are born on the parent. A shorter random step should keep descendants nearer their natal place, so nearest neighbours are more often lineage-mates.

## What would prove it wrong

The 95% interval for slow-minus-fast assortment lies entirely below 0, or the whole interval lies closer to zero than 0.05.

## Arms

| Arm | `agent_behavior.max_movement` | Everything else |
|---|---|---|
| `fast` | 8 | development defaults |
| `slow` | 2 | development defaults |

The same seeds run in both arms. Learning stays on. This is not a learning claim.

## Controls

A `no_learning` arm is not required, because the cause is movement step, not training. A random-action arm is not required.

## Manipulation check

The test did not happen unless all of the following hold on the main runs:

1. Every `fast` run's saved config has `agent_behavior.max_movement` 8, and every `slow` run has 2.
2. Every run has at least one successful move.
3. The median logged distance of successful moves equals the arm's `max_movement`.
4. Every run has a defined late assortment, using all 100 window steps.

## Primary measure

Founding-lineage excess assortment, mean over steps 300 to 399.

At one step, take living agents. For each agent, find the min(4, N−1) nearest other living agents, breaking distance ties by `agent_id`. Compute the fraction of those neighbours that share the focal agent's founding lineage. Subtract the chance fraction `(n_L − 1) / (N − 1)`. Average over living agents. A founding lineage is the generation-0 ancestor recovered by walking `genome_id`.

If a step has fewer than 3 living agents, skip it. If any window step is skipped, the run fails the manipulation check. Extinct populations therefore cannot enter the primary contrast as zeros. The seed is the unit of evidence.

## Analysis

Paired t-test of `slow` minus `fast` late assortment, using `farm.stats.paired_ttest`. Report the mean difference, the 95% interval, and Cohen's `dz`. One primary comparison, so no Holm correction.

## Exclusion

Drop a run only if it crashes twice. Do not drop a run because of its assortment. If missing runs cluster in one arm, report that.

## Smallest effect that matters

0.05 excess assortment.

## Verdict table

The first matching row is the verdict. The contrast is slow minus fast.

| Primary result | Verdict |
|---|---|
| The manipulation check fails | No verdict: the test did not happen |
| The whole interval lies closer to zero than 0.05 | No effect that matters |
| The interval excludes zero in the predicted direction (lower end above 0) | Supported |
| The interval excludes zero in the other direction (upper end below 0) | Contradicted |
| Anything else | Unclear |

## Sample size

Pilot seeds 9201–9205, never reused. The pilot paired standard deviation was 0.0505. The normal-approximation sample for 80% power to detect 0.05 is 9, rounded up to the floor of 20. Main seeds are 3001–3020.

The pilot is not evidence.

## Secondary measures

1. The same assortment measure over steps 50 to 99.
2. Window-mean living census over steps 300 to 399.
3. Fraction of successful shares in steps 300 to 399 whose target shares the donor's founding lineage.

These cannot support the primary conclusion.

## Rival checks

1. Starvation breakup: compare deaths in steps 300 to 399.
2. Census confounding: compare window-mean census, and residualize assortment on census as a secondary check.
3. Manipulation failure: the manipulation check above.

## Attack on the plan

1. Birth on the parent already clumps lineages, so both arms may show positive assortment and the contrast may be small. The smallest effect is 0.05, and a null is informative.
2. A step of 2 still mixes a 50×50 map over 300 steps. If mixing is already complete in both arms, the study should return no effect that matters.
3. Slow agents may starve on depleted patches and break clumps. Deaths and census are rival checks, not a change to the primary measure.
4. Nearest-neighbour assortment depends on census. Census is a secondary measure and a rival check.
5. Learning stays on, so later policy differences are part of the treatment. The arms share seeds and differ only in `max_movement` at the start.

## Limits accepted in advance

The measure is spatial assortment, not cooperation and not group agency. Movement is a random cardinal step; agents do not choose a destination. The development map is 50×50 with a population cap of 50. Results stay inside this simulated world.
