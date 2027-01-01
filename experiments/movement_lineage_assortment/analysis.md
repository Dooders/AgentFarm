# Analysis

**Verdict: Supported.**

Cutting `max_movement` from 8 to 2 raised late founding-lineage excess assortment by **0.0706** (95% interval **0.0536 to 0.0876**; 20 paired seeds). The manipulation check passed. An independent recompute from the raw databases matched the frozen analysis.

These numbers come from `results/results.json` and `results/recompute_primary.json`.

## Primary result

| Quantity | Value |
|---|---|
| Mean late assortment, slow | 0.08099 |
| Mean late assortment, fast | 0.01041 |
| Slow minus fast | 0.07058 |
| 95% interval | 0.05356 to 0.08760 |
| p | 4.88e-8 |
| Cohen's dz | 1.941 |
| Verdict | Supported |

Slow was higher in all 20 seeds. Seven of those paired differences were smaller than 0.05; the verdict rule applies to the mean interval, not to each seed.

## Rival explanations

- Starvation breakup: window deaths differed by 1.70 (−0.71 to 4.11). The interval includes zero, so extra deaths in the slow arm are uncertain. Assortment still rose.
- Census confounding: window-mean census differed by −0.26 (−1.55 to 1.02). Residualizing the paired assortment differences on census left a mean of 0.0696 (0.0533 to 0.0859).
- Manipulation failure: saved `max_movement` and median successful-move distance matched each arm.

Learning stayed on in both arms. Later policy differences are part of the treatment, as the design said. This study does not isolate step length from any learned change that the step length caused.

## Fragility and secondary results

Leave-one-out kept the Supported verdict in every case. That check was planned in Phase 6, not as a second primary test.

The early window (steps 50 to 99) favoured slow by 0.1104 (0.0982 to 0.1226). That is a secondary measure and cannot support the primary conclusion.

Successful shares went to a same-lineage target more often in the slow arm: 0.0680 (0.0184 to 0.1177). Secondary.

## What this does not show

This is spatial assortment of founding lineages, not cooperation and not evidence that a lineage acts as a unit. Movement is a random cardinal step. The result is inside this development ecology.
