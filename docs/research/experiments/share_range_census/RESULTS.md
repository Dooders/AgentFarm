# Cutting share range from 30 to 6 left late census unchanged

Cutting the share range from 30 to 6 changed the living census at step 400 by **0.10 agents** (95% interval **−1.97 to 2.17**; 20 paired seeds). The frozen verdict is **No effect that matters**: the whole interval lies closer to zero than the pre-registered 3-agent threshold.

An AI agent ran this study. The model was Grok 4.7. No person has checked it yet.

## Question and why it matters

In the AgentFarm development ecology, with gathering range held at 6, does cutting `share_range` from 30 to 6 change the living census at step 400?

The research program asks how local interaction produces group-level outcomes. Development foraging is already local, while the default share range of 30 reaches most of the 50×50 map. Whether that extra reach changes late census is a group-level question this engine can vary and measure.

## Prior work

We found no prior work that holds AgentFarm gathering range at 6, cuts `share_range` from 30 to 6, and measures living census. Other worlds have found that sharing can raise persistence (Lewis, Vinicius, Strods, Mace and Migliano 2014; Hao, Armbruster, Cronk and Aktipis 2015) or lower wealth and mean age (Stevenson 2023). Those papers are background, not a prediction of this effect size. Details and reading status are in `experiments/share_range_census/literature.md`.

## What was run

- Engine commit `b176317fbd56b9804e07056bc9dce2181bd576fe`.
- Development ecology, 400 steps, disk SQLite, gathering range 6.
- Arms: `wide` (`share_range` 30) and `local` (`share_range` 6). Same seeds in both arms.
- Pilot seeds 9101–9105, not reused and not evidence.
- Main seeds 2001–2020. All 40 planned cells finished. No run was dropped.
- Freeze commit `6b736a88687efc4bf3348e754e3a9c93cbc6f3be`, pushed before the first main run.

## Primary result and verdict

| Quantity | Value |
|---|---|
| Mean census, local | 21.30 |
| Mean census, wide | 21.20 |
| Local minus wide | 0.10 |
| 95% interval | −1.97 to 2.17 |
| p | 0.92 |
| Cohen's dz | 0.023 |
| Verdict | No effect that matters |

The independently written recompute script returned the same difference and interval. The manipulation check passed: saved configs and logged share ranges matched the arms, and both arms completed successful shares.

![Late census by seed](../../../../experiments/share_range_census/results/figures/census_by_seed.png)

![Paired difference by seed](../../../../experiments/share_range_census/results/figures/paired_diff_by_seed.png)

## Secondary results

These were planned as secondary and cannot support the primary conclusion.

- Successful shares: local minus wide = −46.05 [−58.72, −33.38].
- Deaths by step 400: local minus wide = 10.55 [8.16, 12.94].
- Failed shares with no target in range: local minus wide = 91.85 [86.29, 97.41].
- No run finished step 400 at the cap of 50. No run went extinct.

## Rival explanations

1. Share is rare, so range never binds. Shares were common. Local runs recorded more no-target failures, and successful shares fell. The range changed sharing. That does not explain the flat census.
2. Donors in the wide arm give away resources they need. The prediction was a higher local census. The census interval includes zero. Deaths were higher in the local arm.
3. The cap hides the gap. No run finished at the cap.

The primary measure does not test the proposed survival mechanism. A flat census does not show that transfers failed to keep agents alive.

## What this does not show

- It does not show that share range has no effect on sharing, deaths, or births. Those secondary and exploratory measures moved.
- It does not show that the proposed survival mechanism is false. Census is a net count.
- It does not show the same contrast at every late step. Census at step 300 differed by 1.95 [0.12, 3.78] in a fragility check.
- It does not show cooperation, understanding, or a group agent.
- It does not generalise beyond this engine commit, this ecology, and 400 steps.
- Learning stayed on, so later policy differences are part of the treatment.

## Departures from the plan

- After the pilot, the manipulation check was changed from step-end share distances to logged `share_range`. Agents can move after sharing, so step-end distance is a noisy reconstruction. The change was frozen before the main runs.
- Leave-one-seed-out and census at step 300 were fragility checks required by the research brief, not extra confirmatory tests. Leave-one-seed-out mean differences ranged from −0.37 to 0.53.
- Births were not a planned secondary measure. They are reported as exploratory: local minus wide = 10.65 [8.35, 12.95].

## Reproduction

```bash
source venv/bin/activate
PYTHONHASHSEED=0 python experiments/share_range_census/run_main.py
python experiments/share_range_census/analyze.py
python experiments/share_range_census/recompute_primary.py
python experiments/share_range_census/robustness.py
python experiments/share_range_census/secondary.py
python experiments/share_range_census/report_numbers.py
```

Engine commit: `b176317fbd56b9804e07056bc9dce2181bd576fe`.
Freeze commit: `6b736a88687efc4bf3348e754e3a9c93cbc6f3be`.

## References

- Hao, Y., Armbruster, D., Cronk, L. and Aktipis, C. A. 2015. Need-based transfers on a network. *Evolution and Human Behavior* 36:265–273. Full text opened.
- Lewis, H. M., Vinicius, L., Strods, J., Mace, R. and Migliano, A. B. 2014. High mobility explains demand sharing and enforced cooperation in egalitarian hunter-gatherers. *Nature Communications* 5:5789. Full text opened.
- Stevenson, J. C. 2023. Local Sharing and Sociality Effects on Wealth Inequality in a Simple Artificial Society. arXiv:2305.17177. Full text opened.

Further sources and reading status are in `experiments/share_range_census/literature.md`.

## Next question

The local arm had more deaths and more births, and almost the same census at step 400. Does cutting share range raise turnover without changing the late census, or does the death gap appear only because more agents are born into a shorter-range world?
