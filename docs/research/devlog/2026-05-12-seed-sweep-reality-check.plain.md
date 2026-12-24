A week after the resource-buffer comparison, this post asked a harder question: which of those findings were the experiment, and which were just one lucky or unlucky run?

The earlier post used one seed per world. This follow-up ran six seeds in each of the three food worlds — 18 runs total. Most of the flashy "this flips when food changes" claims disappeared. One broad pattern survived strongly, and a few milder trends survived weakly.

## What survived

In every run, groups of similar agents kept spreading apart over time. That was true in tight, middling, and comfortable food worlds.

Population size still rose with food, as expected. More food really did support more agents.

A few inherited settings also moved the same way regardless of food: agents became less aggressive and less altruistic, and learning became a bit more stable. The size of those shifts varied by run, but the direction was consistent enough to keep.

![Speciation index per profile, all seeds (mean ribbon overlaid)]({{ '/research/devlog/figures/seed_sweep_speciation_trajectories.png' | relative_url }})

## What did not survive

The earlier claim that tight food makes groups merge, middling food makes them dip then split, and comfortable food makes them spread — gone. With six seeds, every world spread apart.

The headline gene story also failed. The earlier comfortable-food run showed learning speed jumping 23%. Across six seeds, that setting wandered around zero, and seeds disagreed about the sign. The same thing happened to the other claimed flips.

![learning_rate % shift distribution by profile (6 seeds each)]({{ '/research/devlog/figures/seed_sweep_learning_rate_boxplot.png' | relative_url }})

![Per-profile mean % gene shift across the sweep]({{ '/research/devlog/figures/seed_sweep_gene_shift_heatmap.png' | relative_url }})

## A surprise in the middle

The middling-food world was not the calm midpoint. It had the lowest average spread and the widest run-to-run variation. That is still an open question.

## The methods lesson

Broad patterns that show up across many runs can be trusted more than a precise percentage from one run. Claims that a setting *flips direction* when the world changes are the most fragile of all. Report a direction and a rough size from one seed if you must, but do not publish a flip until several seeds agree.

Switch to **Technical** for the tables, confidence ranges, and the original methods discussion.

## Related docs

- [Does the resource buffer pick the genes?]({{ '/research/devlog/2026-05-04-resource-buffer-shapes-intrinsic-evolution/' | relative_url }})
- [Gene flow and the buffer]({{ '/research/devlog/2026-05-18-gene-flow-and-the-buffer/' | relative_url }})
