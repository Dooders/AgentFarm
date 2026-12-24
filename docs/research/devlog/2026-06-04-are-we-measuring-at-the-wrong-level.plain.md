The previous inheritance comparison found that copying a parent's skill usually worked, but whole-population numbers did not move in a reliable way. Maybe those numbers were too coarse. A copied skill should matter most right after birth, before the world washes it out.

This post re-scored the same 36 runs at the newborn level. The answer is a clean no: warm-start does change early behavior a little, and it does not make newborns better off.

## Two different scores

The simulation logs two reward-like numbers that should not be mixed:

- One tracks whether the agent gained resources, health, and stayed alive. That is the fitness-relevant score.
- The other is a per-action value that is almost always the same small positive number. It can only support a coarse "did this action avoid a penalty?" count.

## What changed for newborns

Warm-started offspring earned slightly *less* of the fitness-relevant score in their first 10, 25, and 50 steps. That dip showed up in every food world and time window, and it was reliable in the middling and comfortable worlds.

They also took slightly fewer penalty actions — about one extra percentage point of non-penalty actions. That is a small behavior nudge, not a bigger payoff, because most successful actions return the same value.

Survival, resource level, and similarity to the parent did not move.

## How to read this

Copying a parent's skill is not invisible. Newborns act a bit differently. It is also not a head start. The score that tracks getting richer and staying healthy moves the wrong way, and survival does not improve.

So the earlier "keep the fresh-start default" advice still holds, and for a better reason: the effect is not hiding under population noise. At the newborn level it is small and not helpful.

A few cautions: some scores only include offspring that lived to that age; the two headline measures are not computed on exactly the same children; and many comparisons were run at once, so the trustworthy part is the consistent direction, not any single cell.

Switch to **Technical** for the measurement definitions, caveats, and reproduction commands.

## Related docs

- [Baldwinian vs Lamarckian comparison]({{ '/research/devlog/2026-05-21-baldwinian-vs-lamarckian-ab-harness/' | relative_url }})
- [Is the DQN actually learning?]({{ '/research/devlog/2026-05-16-is-the-dqn-actually-learning/' | relative_url }})
