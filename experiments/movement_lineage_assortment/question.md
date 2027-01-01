# Question

## Question

In the AgentFarm development ecology, does cutting `max_movement` from 8 to 2 raise founding-lineage spatial assortment of living agents over steps 300 to 399?

## Definitions

- **Founding lineage:** the generation-0 ancestor of an agent, recovered from `genome_id`. Founders have ids of the form `::N`. A child of agent `P` has an id of the form `P:k`. The founding lineage of an agent is the founder reached by walking those parent ids.
- **Spatial assortment:** at one step, the mean over living agents of the fraction of the min(4, N−1) nearest other living agents that share the focal agent's founding lineage, minus the mean chance fraction `(n_L − 1) / (N − 1)` for that agent's lineage size `n_L` and census `N`. The run-level measure is the mean of that excess over steps 300 to 399. If a step has fewer than 3 living agents, that step is skipped. If every step in the window is skipped, the run's assortment is recorded as missing.
- **Learning:** unchanged. Both arms keep default DQN training. This is not a learning claim.
- **Group:** not claimed. Assortment is a spatial statistic, not evidence that a lineage acts as a unit.

## Primary hypothesis

Cutting `max_movement` from 8 to 2 raises founding-lineage spatial assortment. The proposed mechanism is that offspring start on the parent, and a shorter random step keeps descendants nearer their natal place for longer, so nearest neighbours are more often lineage-mates.

## What would prove it wrong

The 95% interval for slow-minus-fast assortment lies entirely below 0, or the whole interval lies closer to zero than the smallest effect that matters.

## Rival explanations

1. **Starvation breakup.** Slow agents stay on depleted patches and die, removing the clumps local birth created. Prediction: the slow arm has more deaths in steps 300–399, and its assortment is not higher.
2. **Census confounding.** Assortment changes only because one arm has a different living census, which changes neighbour composition. Prediction: the assortment gap vanishes or shrinks below the smallest effect after residualizing on window-mean census, or the arms' window-mean censuses differ by more than 3 agents while assortment does not.
3. **Manipulation failure.** The engine ignores `max_movement`. Prediction: logged successful-move distances do not match the arm. This is also the manipulation check.

## Smallest effect that matters

**0.05** excess assortment. That is five extra same-lineage neighbours per 100 nearest-neighbour slots, after subtracting chance. It is large enough to change who a local interaction would typically meet, and small enough that a shorter step which only slightly delays mixing would miss it. It is set without looking at study results.

## Secondary questions

1. Does the slow arm also raise the same assortment measure over steps 50 to 99, when births have begun and deaths are still rare?
2. Does the slow arm change window-mean living census over steps 300 to 399?
3. Does the slow arm change the fraction of successful shares whose target is in the donor's founding lineage, over steps 300 to 399?

Secondary results cannot support the primary conclusion.
