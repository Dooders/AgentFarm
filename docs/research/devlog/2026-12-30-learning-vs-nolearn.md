---
layout: page
title: "DQN training raised late census by 4.25 agents"
plain_version: 2026-12-30-learning-vs-nolearn.plain.md
---

On the current engine, turning DQN training on raised the living population at step 400 by 4.25 agents relative to the same seeds with training off. The 95% interval is 1.78 to 6.72. The frozen verdict is Supported. The lower end of the interval is below the pre-registered 3-agent threshold, and the no-learning arm did not clearly beat random actions.

Design: [Learning versus no learning](../experiments/learning_vs_nolearn/Design.md).
Full report: [RESULTS.md](../experiments/learning_vs_nolearn/RESULTS.md).

## What was compared

Three arms shared each seed. `learning` left DQN updates on. `no_learning` disabled those updates and left action-weight priors on. `random` chose uniformly among enabled actions. The primary measure was the living census at step 400. Twenty paired seeds, 1001 to 1020, ran after a five-seed pilot that is not evidence.

## What happened

Mean late census was 22.20 with learning and 17.95 without it. The paired difference was 4.25 [1.78, 6.72], dz 0.81. Three seeds went the other way. Leave-one-seed-out kept a positive interval. At step 300 the difference was 2.55 [0.61, 4.49].

Almost every run hit the population cap of 50 before step 400, so this is a post-peak census, not an unconstrained carrying capacity.

## Limits

The interval does not sit entirely above 3 agents. `no_learning` minus `random` was −2.20 [−4.93, 0.53]. The result is for this development ecology and this engine commit only.

An AI agent ran the study. No person has checked it yet.
