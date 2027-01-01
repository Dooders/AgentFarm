# Cutting the move step from 8 to 2 raised late lineage assortment by 0.0706

Cutting `max_movement` from 8 to 2 raised founding-lineage excess assortment over steps 300 to 399 by **0.0706** (95% interval **0.0536 to 0.0876**; 20 paired seeds). The frozen verdict is **Supported**: the interval excludes zero in the predicted direction, and its lower end sits above the pre-registered 0.05 threshold.

An AI agent ran this study. The model was Grok 4.7. No person has checked it yet.

## Question and why it matters

In the AgentFarm development ecology, does cutting `max_movement` from 8 to 2 raise founding-lineage spatial assortment of living agents over steps 300 to 399?

The research program asks how local interaction produces group-level outcomes. In this engine, offspring are born on the parent, and a move is a random cardinal step. Whether a shorter step keeps lineages spatially assorted is a group-structure question this engine can vary and measure.

## Prior work

Limited dispersal raising neighbour relatedness is an established idea (Hamilton 1964; Wilson, Pollock and Dugatkin 1992; Nadell, Foster and Xavier 2010). Movement-scale studies of strategy clusters disagree on whether mobility always breaks groups (Smaldino and Schank 2012; Vainstein, Silva and Arenzon 2007; Joshi, Couzin and Levin 2017). We found no prior work that varies AgentFarm `max_movement` and measures founding-lineage assortment. Details and reading status are in `experiments/movement_lineage_assortment/literature.md`.

## What was run

- Engine commit `b176317fbd56b9804e07056bc9dce2181bd576fe`.
- Development ecology, 400 steps, disk SQLite, learning on.
- Arms: `fast` (`max_movement` 8) and `slow` (`max_movement` 2). Same seeds in both arms.
- Pilot seeds 9201–9205, not reused and not evidence.
- Main seeds 3001–3020. All 40 planned cells finished. No run was dropped.
- Freeze commit `a167190777229fb05ec2c4819f79fc8715045675`, pushed before the first main run.

## Primary result and verdict

| Quantity | Value |
|---|---|
| Mean late assortment, slow | 0.08099 |
| Mean late assortment, fast | 0.01041 |
| Slow minus fast | 0.07058 |
| 95% interval | 0.05356 to 0.08760 |
| p | 4.88e-8 |
| Cohen's dz | 1.941 |
| Verdict | Supported |

The independently written recompute script returned the same difference and interval. The manipulation check passed: saved configs and median successful-move distances matched the arms. Slow was higher in all 20 seeds. A same-seed rerun of `fast` seed 3001 reproduced the original position digest.

![Late assortment by seed](../../../../experiments/movement_lineage_assortment/results/figures/assortment_by_seed.png)

![Paired difference by seed](../../../../experiments/movement_lineage_assortment/results/figures/paired_diff_by_seed.png)

## Secondary results

These cannot support the primary conclusion.

- Early-window assortment (steps 50 to 99) differed by 0.1104 (0.0982 to 0.1226).
- Window-mean census differed by −0.26 (−1.55 to 1.02).
- The same-lineage share fraction differed by 0.0680 (0.0184 to 0.1177).

## Rival explanations

Window deaths differed by 1.70 (−0.71 to 4.11). Extra deaths in the slow arm are uncertain, and assortment still rose. Residualizing paired assortment differences on census left 0.0696 (0.0533 to 0.0859). Learning stayed on, so later policy differences are part of the treatment.

## What this does not show

This does not show cooperation, kin recognition, or that a lineage acts as a unit. It does not show that the same contrast would hold with learning off, on another map, or with directed movement. Seven of 20 paired differences were smaller than 0.05; the verdict is about the mean.

## Departures from the plan

A two-worker pilot attempt was stopped after memory pressure slowed the runs. No pilot cell from that attempt finished. The sequential pilot and all main runs used the frozen code. Leave-one-out and the independent recompute were Phase 6 checks, not extra primary tests.

## Reproduction

```bash
PYTHONHASHSEED=0 python experiments/movement_lineage_assortment/run_main.py
python experiments/movement_lineage_assortment/audit_main.py
python experiments/movement_lineage_assortment/analyze.py
python experiments/movement_lineage_assortment/recompute_primary.py
python experiments/movement_lineage_assortment/secondary.py
python experiments/movement_lineage_assortment/robustness.py
python experiments/movement_lineage_assortment/rival_checks.py
python experiments/movement_lineage_assortment/plot_results.py
python experiments/movement_lineage_assortment/report_numbers.py
```

Engine commit: `b176317fbd56b9804e07056bc9dce2181bd576fe`.
Freeze commit: `a167190777229fb05ec2c4819f79fc8715045675`.

## References

- Hamilton, W. D. 1964. The genetical evolution of social behaviour. I and II. *Journal of Theoretical Biology* 7: 1–52. Full text.
- Wilson, D. S., Pollock, G. B. and Dugatkin, L. A. 1992. Can altruism evolve in purely viscous populations? *Evolutionary Ecology* 6: 331–341. Abstract.
- Nadell, C. D., Foster, K. R. and Xavier, J. B. 2010. Emergence of spatial structure in cell groups and the evolution of cooperation. *PLoS Computational Biology* 6: e1000716. Full text.
- Smaldino, P. E. and Schank, J. C. 2012. Movement patterns, social dynamics, and the evolution of cooperation. *Theoretical Population Biology* 82: 48–58. Full text.
- Vainstein, M. H., Silva, A. T. C. and Arenzon, J. J. 2007. Does mobility decrease cooperation? *Journal of Theoretical Biology* 244: 722–728. Full text.
- Joshi, J., Couzin, I. D. and Levin, S. A. 2017. Mobility can promote the evolution of cooperation via emergent self-assortment dynamics. *PLoS Computational Biology* 13: e1005732. Full text.

## Next question

Does the same movement contrast still raise lineage assortment when learning is off?
