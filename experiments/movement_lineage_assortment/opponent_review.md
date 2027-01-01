# Opponent review

A separate explore agent reviewed the design, scripts, result files, and figures. It was asked to reject the study.

## Findings

- The primary verdict follows the frozen table.
- Numbers in `analysis.md` matched the JSON files within the stated rounding.
- Literature was used as background, not as a claim that AgentFarm replicates those papers.
- Independent recompute and leave-one-out were not listed as hypothesis tests in `Design.md`. They are audit and fragility checks.
- The early-window result had been placed under the primary heading. That was moved.
- Learning stayed on, so the contrast is the full treatment, not a claim that step length is the only channel.
- Seven of 20 paired differences were below 0.05. The smallest-effect rule applies to the mean interval.

## Recommendation

Accept with limits. The finding stays inside this engine commit, development ecology, and late-window assortment measure.

## Fixes made after the review

- Moved the early-window sentence out of the primary section and labeled it secondary.
- Softened the starvation sentence so it does not treat a non-significant death gap as a closed rival.
- Stated that learning remained on.
