# Inheritance dose ladder: Stage 1 results

A newborn that started with everything its parent had learned gathered about two and a half
times as much food in its first 50 steps as one that started with only the network its
parent was born with: 6.93 against 2.77. The July claim of "more payload, more harm" does
not hold up.

This tests one newborn at a time in a settled colony. It does not show what happens when
every child inherits.

**Protocol:** [Inheritance dose ladder](inheritance_dose_ladder.md) ·
**Issue:** [#1271](https://github.com/Dooders/AgentFarm/issues/1271) ·
**Replaces:** the [2026-07-08](../../devlog/2026-07-08-inheritance-ladder-warm-start-clamps-offspring.md)
and [2026-07-09](../../devlog/2026-07-09-lowchurn-inheritance-still-loses.md) posts

## What ran

- Seeds 11 to 40, each with a `patchy` and a `spread` colony grown for 3,000 steps. All 60
  colonies survived.
- 5,520 newborn runs. Each newborn was placed in the same moment of the same colony once per
  start, so within a set only the start differs.
- The size was fixed before the first run, and no seeds or repeats were added afterwards.
- The pilot (seeds 1 to 6) is reported
  [on the issue](https://github.com/Dooders/AgentFarm/issues/1271#issuecomment-8165071112).
  Its seeds are not used here.

## Primary tests

Food gathered by age 50, with parents that had the most training. Both tests use 30 seeds
and 10 repeats, with Holm correction across the two.

| Comparison | Difference | 95% interval | p (Holm) | Result |
| --- | ---: | --- | ---: | --- |
| Full dose vs none, at home | +4.157 | +2.873 to +5.441 | < 0.0001 | higher |
| Gain at home vs gain in the other world | +0.125 | -1.247 to +1.497 | 0.85 | unclear |

**The first test is the main result.** The protocol counts a difference as large enough to
matter from 0.373 food, 10% of what a cold newborn gathers. This one is about 11 times that.
In 27 of 30 seeds the full dose did better. In seeds 12, 21 and 24 it did slightly worse.

**The second test stayed unclear**, as the protocol expected at this size. This page makes
no claim about whether inherited learning depends on the world it came from.

## The dose

Only `cold`, `dose_0` and `dose_1` were run 10 times. The other starts were run once, so
this table uses the first repeat for every start. Within a repeat, every start shares the
same luck.

| Start | What the newborn gets | Food by age 50 | Against `dose_0` | 95% interval |
| --- | --- | ---: | ---: | --- |
| `dose_0` | The network its parent was born with | 2.73 | | |
| `dose_0.25` | A quarter of the parent's learning | 3.75 | +1.017 | +0.002 to +2.032 |
| `dose_0.5` | Half | 4.85 | +2.117 | +0.715 to +3.519 |
| `dose_0.75` | Three quarters | 5.58 | +2.850 | +1.075 to +4.625 |
| `dose_1` | All of it | 6.00 | +3.27 | not reported |
| `dose_1_memories` | All of it, the optimizer state and 64 past experiences | 6.42 | +3.683 | +1.281 to +6.086 |
| `scrambled` | A change as large as the parent's, shuffled | 2.50 | -0.233 | -0.625 to +0.158 |

These comparisons are secondary and not corrected. The first-repeat values for `dose_0` and
`dose_1` are worked out from the differences `analyze` reported, so they may be off by 0.01.

- **Food rises at every step of the dose.** Each dose is above none. Neighboring doses were
  not tested against each other, so the shape of the curve between them is a guide only.
- **What was learned matters, not the size of the change.** A shuffled change of the same
  size did not help. The full dose beat it by 3.500 (+1.085 to +5.915).
- **Adding memories did not hurt here.** Over 10 repeats `dose_1` averages 6.93, which makes
  6.42 look like a drop. On the repeat they share, memories are slightly ahead, 6.42 to 6.00.
  That gap was not tested either.

Over all 10 repeats, `cold` averaged 3.73, `dose_0` 2.77 and `dose_1` 6.93. The interval for
`cold` against `dose_0` includes zero (+0.955, -0.234 to +2.144).

## Does "more payload, more harm" hold up?

No. It fails in two separate ways.

**The arms were in the wrong order.** The July posts call `p4` the richest payload: weights,
optimizer state, replay and a fitness gate. It never carried optimizer state or replay.
[`apply_p4_policy_warmstart`](../../../../farm/core/policy_inheritance.py) passes on weights
only, averaged 50/50 with the child's own random network. The version those runs used did
the same.

| July arm | What the child got | What the July posts said |
| --- | --- | --- |
| `p4` | Half the parent's weights, mixed with half a random network | Richest payload, most harm |
| `lamarckian` | All the parent's weights | Harm in between |
| `p2` | All the weights, with the learning rate and exploration halved | Harm in between |
| `p3` | All the weights, the optimizer state and up to 256 past experiences | Usually the least harm |

In the right order, July's own table says something else. At age 50, `p4` passed on the
least and lost the most in all three profiles. `p3` passed on the most and lost the least in
two of them. That is not evidence for inheritance, because the engine was broken. It shows
that the claim did not follow from its own numbers.

**On the current engine, the direction is reversed.** The more of its parent's learning a
newborn started with, the more food it gathered.

### And "no payload beats a cold start"?

That was July's headline, and it does not hold for a full copy of the parent's network,
which is what `lamarckian` passes on. Those newborns gathered 6.93 food, against 3.73 from a
cold start: 3.20 more. `analyze` does not report an interval for this pair. The two
intervals it does report put it somewhere inside +0.73 to +5.68, which leaves out zero. This
was not a planned test.

`p2` and `p4` have not been run on the current engine. Nothing here says whether they help
or harm.

## Secondary measures

Full dose against none, at home, most trained parents unless stated. Not corrected.

| Measure | Difference | 95% interval |
| --- | ---: | --- |
| Reward by age 50 | +3.145 | +2.236 to +4.054 |
| Food by age 50, in the other world | +4.032 | +3.125 to +4.939 |
| Food by age 50, least trained parents | +0.933 | -1.201 to +3.068 |
| Food from age 51 to 300 | +14.467 | +5.721 to +23.212 |
| Share alive at age 300 | +0.317 | +0.174 to +0.459 |
| Offspring by age 300 | +0.117 | +0.023 to +0.211 |
| Training updates by age 300 | +16.783 | +7.023 to +26.544 |

The gain at home appears in both worlds: from 2.23 to 6.16 food in `patchy`, and from 3.32
to 7.70 in `spread`.

## What this does not show

- **Living colonies.** Each run adds one child to a colony where every other birth started
  cold. When many newborns inherit, they compete with each other. Stage 2 of the protocol
  tests that by drawing each birth's start at random, and it needs new code
  ([#1383](https://github.com/Dooders/AgentFarm/issues/1383)). Comparing whole colonies
  where every child inherits is a separate test. `baldwinian` stays the default for now.
- **Skill apart from survival.** A newborn that dies keeps the food it had. By age 50, 72%
  were alive after a full dose and 47% after none, so part of the gain may come from living
  longer. The report does not separate the two.
- **Reproductive success.** The offspring row comes from 8 children against 1, across 60
  newborns on each side. The pilot's check that early food predicts offspring passed only
  narrowly, 0.33 against a bar of 0.3.
- **Any parent.** The gain is for the most trained parent alive in each colony. For the
  least trained, the interval includes zero.
- **More than one generation.** The parents themselves started cold.

## Record

- **Commit:** `565c9574473fe6d1c0acf9acb0a100ac10f0c871`, for every colony and newborn.
- **Machine:** one `n2-standard-32` on Google Cloud, CPU only, `PYTHONHASHSEED=0`, one thread
  per process.
- **Full tables:**
  [Stage 1 results on #1271](https://github.com/Dooders/AgentFarm/issues/1271#issuecomment-8190127766).
- **Raw records:** newborn files, colony settings, birth logs and `analyze` output are in a
  private bucket, `gs://agent-farm-experiments-ladder-cpu/stage1`. They are not in this
  repository.
- **Commands:** [Run](inheritance_dose_ladder.md#run) in the protocol.
