The earlier mixed-goals experiment showed that random goals shrink the population and push behavior toward gathering. This follow-up asks whether stronger selection cleans that up: do bad goals get weeded out, and does the population recover?

**Short answer:** the mixed-goal population stays smaller at every pressure, and the diverse goals are not purged. Stronger pressure does shrink the gap with the control, but not because the mixed-goal group recovers. Most of the cost is not diversity itself. Giving every agent the *same* random goal reproduces about 85% of the damage.

![Intrinsic goals across selection pressure]({{ '/research/devlog/figures/intrinsic_goals_pressure_sweep.png' | relative_url }})

## Three groups, not two

The experiment now has three matched groups:

- **Control:** every agent keeps the usual tuned goal.
- **Shared random goal:** every agent in a run gets the same randomly drawn goal.
- **Unique random goals:** each starting agent gets its own random goal.

That split matters. "Random goals" mixes two things: agents disagreeing with each other, and the average goal sitting away from the tuned default. The shared group isolates the second.

## What pressure does

At low, medium, and high pressure, unique-goal populations stayed smaller, peaked lower, and produced fewer births. The gap versus the control got smaller as pressure rose. Absolute numbers show why: the control fell faster. Crowding costs more when a group is denser, and the control is denser. The mixed-goal group itself also declined a little. It did not bounce back.

## Diversity is not the main cost

The shared random-goal group reproduced most of the population drop and almost all of the extra gathering. Unique goals on top of that cost only a few more agents, and that extra cost was not statistically reliable. A population that agrees on the same wrong goal does about as badly as a population that disagrees.

## Goals are not purged

A fairer diversity measure, which stops one large-scale gene from drowning out the others, stayed near its starting value at every pressure. No gene collapsed toward a single value. One caution: 600 steps is only a few generations, so this shows slow purging at most, not that selection can never purge bad goals.

Behavior stayed the same at every pressure: unique-goal agents gathered about 17 percentage points more often than the control.

## How to read this

Selection pressure changes how heavily a population pays for un-tuned goals. It does not, in this horizon, change which goals persist. What the population pays for is mainly being off the tuned default, not being diverse.

Switch to **Technical** for the full tables, the shared-goal split, and the diversity metric.

## Related docs

- [When every agent has a different goal]({{ '/research/devlog/2026-06-09-every-agent-a-different-goal/' | relative_url }})
- [Intrinsic goals experiment notes]({{ '/research/experiments/intrinsic_evolution/intrinsic_goals/' | relative_url }})
