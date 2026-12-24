The previous gate found a small real prize: a trained policy forages a little better than its own fresh start. This post asks whether richer ways of handing that skill to a child actually help. It compares five inheritance styles, from a fresh-start child up to a child that receives a blend of the parent's skill plus extra learning state.

The answer is sharp and negative. No richer style beats a fresh-start child. Every reliable early-life effect is a loss, and the richer the handoff, the bigger the loss. Warm-start does not merely fail to help. It pins offspring to a low reward path that ignores how rich the world is.

![Baldwinian offspring track the ecology; P4 offspring are clamped flat]({{ '/research/devlog/figures/lp_early_life_reward_vs_age_p4.png' | relative_url }})

## What ran

Ninety matched runs: five inheritance styles, three food worlds, six seeds. Unlike the gate, reproduction stayed on, because inheritance happens at birth. Offspring were scored on reward over their first 10, 25, and 50 steps.

## The ladder only goes down

Sixteen early-life comparisons cleared the project's reliability bar. All sixteen were losses. In the comfortable-food world, every richer style lost at every age. Whole-population numbers again barely moved. The harm shows up in the child's first steps.

Fresh-start children earned more when the world was richer. Warm-started children collapsed into the same low band in all three worlds. They did not die more. They foraged worse.

## More inheritance, more harm

If the problem were "we did not transfer enough," richer handoffs would help. They did the opposite. The fullest handoff was usually the worst.

## Was crowding the cause?

This sweep ran in a crowded colony, while the earlier gate used a sparse world. Crowding could have made a parent's skill a bad fit for the child. The next post reran the same comparison in a sparse colony. Warm-start still lost. Crowding changed the size of the gap, not the ranking.

For this design, the recommendation stays the same: children should start fresh. Richer skill handoffs do not help, and they usually hurt.

Switch to **Technical** for the tables, regime details, and reproduction commands.

## Related docs

- [Sparse ecology doesn't save the ladder]({{ '/research/devlog/2026-07-09-lowchurn-inheritance-still-loses/' | relative_url }})
- [The transferable-signal gate]({{ '/research/devlog/2026-06-20-transferable-signal-budget/' | relative_url }})
