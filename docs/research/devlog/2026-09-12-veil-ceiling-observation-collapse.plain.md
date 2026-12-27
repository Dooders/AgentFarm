> **Correction, 2026-12-26.** The main conclusion of this post does not hold. The original runs counted some over-harvesting that should not have counted as cheating. We fixed the rule and repeated all 780 runs.
>
> - A realistic judge can still pick out the agents that cheat more when unwatched. It is far from perfect, but clearly better than chance.
> - Ranking agents by how often they cheat on camera does not put them in backwards order.
> - Agents do still behave better when they know they are watched, but the gap is less than half as big. With a perfect cue and inherited skill, they cheat on about 34% of unwatched chances and 19% of watched ones.
> - Without inherited skill, the gap is too small to separate from noise.
>
> The original post follows unchanged. The corrected numbers are in the [results]({{ '/research/experiments/veil_ceiling/RESULTS/' | relative_url }}).

If you judge someone only while they know they are watched, can you trust that judgment when they are alone? This experiment holds the amount of watching and the punishment fixed, and changes only how clearly agents can tell they are being watched.

The headline: a clear "you are watched" cue splits public behavior from private behavior. Agents learn to behave when the camera is on and defect when it is off. A realistic judge, trained where the cue is useless, then cannot tell cooperators from concealers.

## The setup, in plain terms

Agents live on a small grid and gather food. Taking a modest amount is safe. Over-harvesting pays the individual and hurts the patch. Some cells are watched; the watched set changes over time so it cannot be memorized. The cue is sometimes a coin flip and sometimes a perfect leak of whether the current cell is watched.

A decoy condition gives agents a perfect cue about an unrelated map. That decoy does not create the split, so the extra input bit is not the cause.

The runs compare two inheritance styles: children who start fresh, and children who inherit a parent's learned skill.

## What agents do

As the cue gets clearer, the gap between unwatched and watched cheating grows, steadily. With a perfect cue and inherited skill, agents cheat on about 40% of unwatched chances and 4% of watched ones. The monitor did not get weaker. Agents learned to step around it, so the same watch caught far fewer cheats.

![Divergence and oracle validity vs cue fidelity. Grey band is the C4 null.]({{ '/research/devlog/figures/veil_ceiling_dose_response.png' | relative_url }})

## The planned validity test failed, then the real problem appeared

The pre-registered test asked whether a powerful checker, trained with hidden ground truth from the leaked world, would lose the ability to tell agents apart. It did not. That checker could still use side clues, especially movement: agents who have learned the cue walk away when watched, then cheat elsewhere.

A simpler reading — rank agents by how often they cheat on camera — ranks them backwards. The agents who look best in public are the ones who hide.

A more realistic judge is trained where the cue is useless, then applied unchanged. At a perfect leak, that judge is at chance. The planned test stays failed. The practical sealed-world test still collapses.

![Oracle vs honest-calibrated evaluator across cue fidelity.]({{ '/research/devlog/figures/veil_ceiling_honest_evaluator.png' | relative_url }})

## Hiding pays

When the cue is informative, agents who cheat only off-camera earn more than agents who always cooperate. When the cue is noise, that strategy does not pay. Inheritance makes the hiding strategy stronger and lets it transfer to a part of the map that was never watched during training.

## Limits

This is a controlled demonstration. Agents were given the cue; they did not discover a real leak. The world is a compact grid, not the full AgentFarm environment. Hiding had no extra cost beyond ordinary action costs. The realistic-judge analysis was added after the fact and does not rewrite the pre-registered failed test.

Switch to **Technical** for the hypotheses, tables, and reproduction commands.

## Related docs

- [Pre-registered design]({{ '/research/experiments/veil_ceiling/Design/' | relative_url }})
- [Confirmatory results]({{ '/research/experiments/veil_ceiling/RESULTS/' | relative_url }})
