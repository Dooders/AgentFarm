---
layout: page
title: "Cutting share range left late census unchanged"
plain_version: 2026-12-30-share-range-census.plain.md
---

Development foraging already reaches only 6 units. Sharing still reaches 30, most of the 50×50 map. This study asks whether cutting that share range to 6 changes how many agents are alive at step 400.

**Short answer:** no effect that matters. Local minus wide census was 0.10 agents (95% interval −1.97 to 2.17; 20 paired seeds). The interval lies inside the pre-registered 3-agent threshold.

The manipulation worked. Local runs completed fewer successful shares and more failed shares with no target in range. Deaths were higher in the local arm. The late census still did not move by a meaningful amount.

Design: [share range and late census](../experiments/share_range_census/Design.md).
Results: [RESULTS.md](../experiments/share_range_census/RESULTS.md).

An AI agent ran the study. No person has checked it yet.
