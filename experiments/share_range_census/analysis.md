# Analysis

**Verdict: No effect that matters.**

Cutting `share_range` from 30 to 6 changed late census by **0.10 agents** (95% interval **−1.97 to 2.17**; 20 paired seeds). The whole interval lies closer to zero than the pre-registered 3-agent threshold.

The independently written recompute script returned the same difference and interval.

## Manipulation

The manipulation check passed. Saved configs matched the arms. Logged successful-share ranges matched. Both arms completed successful shares (wide 4,284; local 3,363).

## Secondary

These were planned as secondary and cannot support the primary conclusion.

- Successful shares: local minus wide = −46.05 [−58.72, −33.38]
- Deaths by step 400: local minus wide = 10.55 [8.16, 12.94]
- Failed shares with no target in range: local minus wide = 91.85 [86.29, 97.41]
- No run finished step 400 at the cap of 50. No run went extinct.

## Rival explanations

1. Share is rare, so range never binds. The prediction that shares would be uncommon did not hold. Local runs recorded many no-target failures, and successful shares were lower. That shows the range changed sharing. It does not show why census stayed flat.
2. Donors in the wide arm give away resources they need. The prediction was a higher local census. The census interval includes zero, so that prediction is not supported. Deaths were higher in the local arm, which is the opposite of a simple donor-depletion story.
3. The cap hides the gap. No run finished at the cap.

The primary measure does not test the proposed survival mechanism. A flat census does not show that transfers failed to keep agents alive.

## Fragility

Leave-one-seed-out mean differences ranged from −0.37 to 0.53. Census at step 300 differed by 1.95 [0.12, 3.78]. That alternative window is a fragility check, not a second confirmatory test. The late-run contrast is not the same at every step.

## Exploratory

Births by step 400: local minus wide = 10.65 [8.35, 12.95], from `results/secondary.json`. This can suggest a next question. It cannot support the primary conclusion.
