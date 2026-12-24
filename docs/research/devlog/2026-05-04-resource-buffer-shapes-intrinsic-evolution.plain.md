Does a little more or less food change *what* evolution favors, not just how many agents survive? This post compared three similar worlds: tight, middling, and comfortable starting food. Everything else stayed the same.

The first run used a single random seed, and some of its sharper claims did not survive a later six-seed check. The later posts matter here:

- [When one seed disagrees with six]({{ '/research/devlog/2026-05-12-seed-sweep-reality-check/' | relative_url }}) found that the "food flips this gene" stories were mostly noise. What held up is broader: populations tend to become less aggressive, and groups of similar agents keep spreading apart over time.
- [Gene flow and the buffer]({{ '/research/devlog/2026-05-18-gene-flow-and-the-buffer/' | relative_url }}) found that mixing genes between parents slightly compresses that spread in the tight-food world, without collapsing it.

![Resource buffer shapes selection direction and population structure]({{ '/research/devlog/figures/resource_buffer_selection_structure.png' | relative_url }})

## What changed, and what stayed fixed

The three worlds differed only modestly in starting food, number of food patches, and how quickly food grew back. Each run lasted the same length. The point was sensitivity, not crashing one world.

By the end, population sizes were fairly close. The interesting differences were in the inherited settings and in how spread-out the population became.

## What the first run thought it saw

Across all three worlds, agents drifted toward cheaper, less aggressive habits: less attacking, less sharing, less wandering when hungry, and smaller decision networks. That general "spend less" pattern is the part that later replication still supports.

The first run also claimed that learning speed and a few reproduction settings flipped direction depending on food, and that tight food made groups merge while comfortable food made them split. Those flip-and-split claims were the ones that failed the six-seed check.

## How to read this post now

Treat this as the opening comparison, not the final word. A single seed can make a noisy difference look like a clean rule. The durable lesson is that ecology can shape both survival and the mix of inherited settings, but a direction change between worlds needs replication before it belongs in a headline.

Switch to **Technical** for the original tables, figures, and caveats.

## Related docs

- [When one seed disagrees with six]({{ '/research/devlog/2026-05-12-seed-sweep-reality-check/' | relative_url }})
- [Gene flow and the buffer]({{ '/research/devlog/2026-05-18-gene-flow-and-the-buffer/' | relative_url }})
- [Glossary]({{ '/reference/glossary/' | relative_url }})
