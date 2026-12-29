> **Superseded, 2026-12-29.** The main conclusions of this post do not hold. In the version of the simulation it used, agents could not move and saw almost no food. We fixed that and asked the question again in a new way.
>
> - **The "richest handoff" was really the smallest.** It was only half the parent's skill, mixed with half a random start.
> - **"Richer handoffs make it worse" does not hold up.** In the new runs, children gathered more food the more of their parent's learning they started with.
> - **Inheriting does not always lose.** Children that got a full copy of their parent's skill gathered 6.93 food in their first 50 steps. Those that started fresh gathered 3.73.
>
> The new runs add one child at a time to a settled colony. They do not compare crowded and sparse colonies again. The original post follows unchanged. The new numbers are in the [results]({{ '/research/experiments/intrinsic_evolution/inheritance_dose_ladder_results/' | relative_url }}).

The previous inheritance-ladder post left one doubt open. Every run filled the colony to its cap, while the earlier "is there skill worth inheriting?" test used a sparse world. Maybe warm-start only failed because children were born into a crowd.

This post reruns the same comparison with the colony capped at eight agents, matching that earlier sparse test.

**Warm-start still loses.** No richer inheritance style beat a fresh-start child in any food world, at any age. Average gaps were never even positive.

## What changed

Everything matched the crowded sweep except the population cap. Reproduction still happened, but births replaced agents instead of packing the colony. The same five inheritance styles, three food worlds, and six seeds ran again.

## What stayed the same

The ranking did not move. Comfortable food was still the worst world for warm-start. The richest handoff was still the worst style. If the problem had been "not enough transferred skill," richer handoffs would have helped. They still hurt more.

Absolute reward rose for everyone in the sparser world. Fresh-start children captured that gain. Warm-started children captured only about half of it, the same fraction as in the crowded run. Lower density raised the floor. It did not close the gap.

## The doubt is closed

Crowding was a reasonable explanation. It was not the cause. The inherited skill is still a poor fit for the child, and the child still pays for it.

Together with the crowded sweep, the honest claim is: for this design, copying or blending a parent's skill does not beat a fresh start in either a crowded or a sparse learning-friendly world, and richer handoffs make it worse.

Switch to **Technical** for the regime details and reproduction commands.

## Related docs

- [The crowded inheritance ladder]({{ '/research/devlog/2026-07-08-inheritance-ladder-warm-start-clamps-offspring/' | relative_url }})
- [The transferable-signal gate]({{ '/research/devlog/2026-06-20-transferable-signal-budget/' | relative_url }})
