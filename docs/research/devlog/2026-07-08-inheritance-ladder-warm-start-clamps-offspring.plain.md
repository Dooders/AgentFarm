> **Superseded, 2026-12-29.** The main conclusions of this post do not hold. In the version of the simulation it used, agents could not move and saw almost no food. We fixed that and asked the question again in a new way.
>
> - **The "fullest handoff" was really the smallest.** We described it as skill plus extra learning state. It was only half the parent's skill, mixed with half a random start.
> - **"More inheritance, more harm" does not hold up.** In the new runs, children gathered more food the more of their parent's learning they started with.
> - **Starting fresh is not always better.** Children that got a full copy of their parent's skill gathered 6.93 food in their first 50 steps. Those that started fresh gathered 3.73.
>
> The new runs add one child at a time to a settled colony. We have not yet tested a colony where every child inherits. The original post follows unchanged. The new numbers are in the [results]({{ '/research/experiments/intrinsic_evolution/inheritance_dose_ladder_results/' | relative_url }}).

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
