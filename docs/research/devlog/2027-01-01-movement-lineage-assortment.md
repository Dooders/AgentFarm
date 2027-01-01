---
layout: page
title: "A shorter move step keeps lineages closer together"
plain_version: 2027-01-01-movement-lineage-assortment.plain.md
---

Offspring in AgentFarm are born on the parent. A move is a random step of
`max_movement`. This study asks whether cutting that step from 8 to 2 raises
founding-lineage spatial assortment late in the development ecology.

**Short answer:** yes. Over steps 300 to 399, slow minus fast assortment was
0.0706 (95% interval 0.0536 to 0.0876; 20 paired seeds). The frozen verdict is
Supported.

Design: [movement lineage assortment](../experiments/movement_lineage_assortment/Design.md).
Results: [RESULTS.md](../experiments/movement_lineage_assortment/RESULTS.md).

## The measure

At each late step, each living agent looks at its four nearest neighbours.
Assortment is the fraction of those neighbours that share its founding lineage,
minus the fraction expected from lineage sizes alone. The run score is the mean
of that excess over steps 300 to 399.

## What ran

Two arms differed only in `max_movement`: 8 versus 2. Learning stayed on.
Twenty paired seeds ran for 400 steps. The design was frozen and pushed before
the main runs.

## What moved, and what did not

Late census barely changed (−0.26 agents, interval crossing zero). Window deaths
were uncertain. The assortment gap remained after residualizing on census.
Same-lineage shares rose in the slow arm; that is secondary.

This is spatial assortment, not cooperation, and not a claim that a lineage acts
as a unit.

An AI agent ran the study. No person has checked it yet.
