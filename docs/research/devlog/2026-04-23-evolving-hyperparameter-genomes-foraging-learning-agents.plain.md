How much useful behavior can appear if agents have to feed themselves, resources are limited, and reproduction is expensive — without a hand-written score that says what "good" looks like? This experiment is a small, bounded step toward that question.

Each agent carries a set of inherited settings, like a tiny genome. Some genes shape how the agent learns during its life. Others bias what it tends to do before learning kicks in: how eagerly it moves, gathers, shares, or attacks. The learned skill itself is not inherited. A child starts with a fresh learner, using the priors it received from its parent.

![Hyperparameter chromosome anatomy]({{ '/research/devlog/figures/chromosome_map.png' | relative_url }})

## How selection happens

There is no referee picking winners. Selection comes from the world:

- Food patches run down as agents gather from them.
- Every step costs energy.
- An agent that stays empty for too long dies.
- Having offspring costs resources.

Lineages whose settings help them gather enough food to live and reproduce persist. Lineages that cannot, disappear.

![Foraging on the environment grid: agents (blue) gathering from resource nodes (green) over time.]({{ '/research/devlog/figures/foraging-grid.gif' | relative_url }})

## What this is, and what it is not

This is real evolutionary machinery on top of learning agents. It is not open-ended evolution, and it is not a genome that encodes full behavior. By default, a child does not inherit the parent's trained decision skill. A later opt-in mode can copy that skill, but it is not the default and did not show a reliable fitness gain.

Later posts test whether the amount of food changes which settings get favored, and whether copying a parent's skill actually helps offspring.

Switch to **Technical** for the chromosome layout, inheritance rules, and the original experiment notes.

## Related docs

- [Glossary]({{ '/reference/glossary/' | relative_url }})
- [Hyperparameter chromosome design]({{ '/design/hyperparameter_chromosome/' | relative_url }})
- [Later post: does the resource buffer pick the genes?]({{ '/research/devlog/2026-05-04-resource-buffer-shapes-intrinsic-evolution/' | relative_url }})
