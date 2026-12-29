# Inheritance dose ladder

When does a newborn do better by starting from what its parent learned?

This protocol replaces the five-arm re-run in
[Baldwinian vs Lamarckian A/B](inheritance_mode_ab.md). The pilot ran on 2026-12-28, and
its results are on
[#1271](https://github.com/Dooders/AgentFarm/issues/1271#issuecomment-8165071112).
Stage 1 finished on 2026-12-29. See [Stage 1 results](inheritance_dose_ladder_results.md).
Stage 2 is [planned](#stage-2-plan) but has not started, and neither has Stage 3.

Issues: [#1330](https://github.com/Dooders/AgentFarm/issues/1330) (the dose),
[#1271](https://github.com/Dooders/AgentFarm/issues/1271) (the re-run it replaces),
[#1384](https://github.com/Dooders/AgentFarm/issues/1384) (Stage 2)

## Why the July ladder is not repeated

- **The engine was broken.** Agents could not move and saw almost no food. See
  [Engine changes](../../engine-changes.md).
- **The arms were not in order of size.** `p4` was written up as the richest payload.
  `apply_p4_policy_warmstart` passes on weights only, averaged 50/50 with an unrelated
  random network, so it carried the least. "More payload, more harm" does not follow
  from the July numbers.
- **The score now depends on genes.** Since
  [#1197](https://github.com/Dooders/AgentFarm/pull/1197), `total_reward` uses each
  agent's own reward genes, which mutate. Arms can differ in reward without differing in
  behavior.

## The dose

Every agent keeps a copy of the network it was born with. The difference from its
current network is what it has learned, and a child gets a share of it:

`child = parent at birth + dose × (parent now − parent at birth)`

| Start | What the newborn gets | What it tests |
| --- | --- | --- |
| `cold` | A new random network | Baseline (`baldwinian`) |
| `dose_0` | The network its parent was born with | Whether copying does anything by itself |
| `dose_0.25`, `dose_0.5`, `dose_0.75` | Part of the parent's learning | Whether some is better than all |
| `dose_1` | The parent's current network | The same as `lamarckian` |
| `dose_1_memories` | Dose 1, the optimizer state and 64 past experiences | The same as `p3` |
| `scrambled` | A change as large as the parent's, shuffled within each weight tensor | Whether any harm is only disruption |

The first donors all start from random networks, so `cold` and `dose_0` should be close in
Stage 1. A gap means a bug, or that parents who live long enough to be chosen were born
with better networks than most. It does not affect the primary tests, which compare
`dose_1` with `dose_0`.

In code this is `inheritance_mode="dose"` with `warmstart_dose` and
`warmstart_scramble` on `IntrinsicEvolutionPolicy`. It is off by default.

## Two worlds

Both grow 4.8 food per step, enough for about 32 agents at 0.15 food per agent per step.

| World | Food nodes | Regrowth chance | Amount | Average nodes in reach |
| --- | ---: | ---: | ---: | ---: |
| `patchy` | 8 | 0.20 | 3 | 0.4 |
| `spread` | 48 | 0.10 | 1 | 2.2 |

The three July profiles grew enough for 90 to 115 agents under a cap of 32, so foraging
skill hardly mattered. These values are a starting point, and the pilot may change them.

## Held fixed

- 24 independent founders with 10 food each, and a population cap of 48.
- Every gene at its default, with no mutation. `selection_pressure="none"`.
- Newborn exploration at 0.2 for every start.
- The default learning settings. Since
  [#1356](https://github.com/Dooders/AgentFarm/pull/1356) these include a light pull
  towards the default action weights, so even a cold newborn forages sensibly. What a
  newborn gains by inheriting comes on top of that, and may be smaller than it would have
  been before.
- The settings themselves. Each colony saves its full config, and newborns are tested with
  it even if the defaults have changed since. A newborn cannot have a parent from a colony
  that grew with other settings.
- Control colonies (`--control-arm random`) seed each agent's action RNG from
  the run seed and `agent_id`, so founders and newborns keep independent
  streams. Checkpoints save that RNG state, so a resumed random-arm colony
  matches an uninterrupted run.

## Stages

1. **Pilot.** Seeds 1 to 6, which are not used again. Each newborn from the most trained
   parent is tested 10 times under `cold`, `dose_0` and `dose_1`: 720 runs of 50 steps. It
   checks that:
   - Stage 1 could find an effect of a full dose (`pilot-check`, below),
   - both worlds keep a colony alive,
   - newborns gain less from a parent from the other world (the second primary test, from
     `analyze`),
   - food by age 50 ranks newborns by offspring at age 300, with an average rank
     correlation of at least 0.3 (`food-check`). Failing this one narrows what Stage 1 can
     claim but does not stop it (below).
2. **Stage 1, matched newborns.** 30 seeds, 11 to 40. Restore one moment once per start
   and follow the same newborn. Parents are the most and the least trained agents alive.
   Each is tested at home and in the other world: 1,920 runs of 100 steps, with `dose_0`
   and `dose_1` run on to 300. The three pilot starts are then run 10 times each, at 360
   runs of 50 steps for each repeat. [After the pilot](#after-the-pilot) says why.
3. **Stage 2, living colonies.** Whole colonies grow under four birth rules, including one
   where each birth draws its start at random. The [plan](#stage-2-plan) is below, and so
   are the [commands](#run-stage-2).
4. **Stage 3, evolved dose.** The dose becomes a gene. Needs code that does not exist
   yet.

### Repeats

One newborn's food by age 50 is mostly luck, so each can be run several times
(`--repeats`). A repeat is the same newborn with the same parent in the same colony. From
birth on it has its own luck: every random draw and where food regrows. A `cold` newborn
also gets another random network, and one born in the other world gets another place to
start. Within a repeat, every start still shares the same luck.

Repeats are averaged before testing. They make each seed's number steadier, but they never
count as extra seeds. `scrambled` uses the same shuffle in every repeat.

### The pilot check

`pilot-check` compares a full dose with none for the same newborn in the same colony, at
home with the most trained parent. It uses the first primary test below, on the pilot
seeds. It fails in two cases:

- **Too small.** The whole 95% interval is inside ±10% of a cold newborn's food. The pilot
  has already ruled out an effect that matters.
- **Too noisy.** The interval includes zero, and even 20 repeats would usually miss a 10%
  effect with 24 seeds. Six seeds are a poor guide to how much seeds differ, so this needs
  clear evidence (a one-sided 5% test). In simulations it wrongly failed 7% of pilots or
  fewer when 20 repeats were enough.

That rule is how the pilot was judged: 24 seeds and up to 20 repeats. Stage 1 is now sized
at 30 seeds and 10 repeats ([After the pilot](#after-the-pilot)). `pilot-check` defaults to
30 seeds, and still uses 20 as the most repeats it will consider.

If it passes, it says how many repeats each primary test needs. The plan was for Stage 1 to
use the larger number, up to 20. That changed [after the pilot](#after-the-pilot).

This replaces a check that learning colonies gather more food than `random` and
`no_learning` ones. A colony's food total cannot show skill here. Each world grows a fixed
amount of food, and a full colony eats most of it however well it forages. In 20 paired
development runs, trained and untrained colonies gathered the same food per decision: the
difference was 0.0000 on a base of 0.158, with a 95% interval of ±0.0032. Control colonies
(`--control-arm`) still work, but no check depends on them.

### If the food check fails

Decided on 2026-12-28, before any runs: food by age 50 stays the primary measure. The
write-up can then make claims about foraging only, not about reproductive success.

The check may fail through noise alone. Development runs have had about half as many
births since [#1356](https://github.com/Dooders/AgentFarm/pull/1356). Offspring by age 300
does not become the primary measure instead, because the counts are probably too low to
test on their own. It is still reported as a secondary measure.

### After the pilot

Decided on 2026-12-28, after seeing the pilot and before any Stage 1 run.

- **30 seeds with 10 repeats, not 24 with 20.** Colonies differ far more than expected, and
  repeats cannot average that out. Both plans take about 650,000 simulated steps. That
  count includes growing every colony (3,000 steps, two worlds per seed) and every newborn
  run: the first pass of 100-step runs, with `dose_0` and `dose_1` run on to 300, plus the
  50-step repeats of `cold`, `dose_0` and `dose_1` for the most trained parent. 24 seeds
  with 20 repeats come to 662,400 steps (144,000 colony + 230,400 first-pass + 288,000
  repeat). 30 seeds with 10 repeats come to 648,000 steps (180,000 colony + 288,000
  first-pass + 180,000 repeat). More seeds find slightly smaller differences:

  | Primary test | 24 seeds, 20 repeats | 30 seeds, 10 repeats | Seen in the pilot |
  | --- | ---: | ---: | ---: |
  | 1. Full dose vs none, at home | 44% | 41% | 96% |
  | 2. Gain at home vs in the other world | 57% | 54% | 29% |

  These are the smallest differences each plan would usually find, as a share of a cold
  newborn's food. They are estimates from six seeds.
- **The first primary test is the main result.** The second is still run and reported, and
  Holm correction still covers both. It will probably stay unclear, because finding a
  difference the size of the pilot's would take about 100 seeds. If it does, the write-up
  makes no claim about whether inherited learning depends on the world it came from.
- **Stage 1 goes ahead with one pilot check unclear.** The pilot could not tell whether
  newborns gain less from a parent from the other world. That was meant to pass first. It
  is the second primary test, so it no longer decides whether Stage 1 runs.
- **No small-effect claims.** Stage 1 is unlikely to find a 10% effect or to rule one out.
  If the first test is unclear, it is reported as unclear.
- **The size is fixed.** No seeds or repeats are added once Stage 1 results have been seen.
- **The network stays as it is.** 4x4 pooling
  ([#1327](https://github.com/Dooders/AgentFarm/issues/1327)) stays off.

## Measures

**Primary:** food gathered in the first 50 steps of life, counting every newborn. One
that dies keeps the total it had.

**Primary tests:** paired t-tests on seed averages, for parents with the most training,
with Holm correction across the two.

1. At home, `dose_1` gathers more than `dose_0`.
2. That advantage is smaller in the other world.

**Smallest effect that matters:** 10% of what a cold newborn gathers by age 50. "No
effect" is claimed only when the whole 95% interval is inside ±10%.

**Secondary:** reward by age 50, offspring by age 300, food from age 51 to 300, survival,
training updates. These are reported without correction.

Reward is what newborns train on, and it includes a penalty of 10 for dying. It can be
compared between starts here because the reward genes are held fixed. It is recorded beside
food because training raised it in the development runs above, where food per decision did
not move.

`analyze` runs the primary tests and reports every secondary measure. A seed that is
missing a run a comparison needs is left out of that comparison, and the report lists it. A
seed with no newborns at all, because a colony died out in both worlds, is not in the
report, so check the list of seeds at the top.

## Run

Use one commit from the first colony to the last newborn, and write it down.

```bash
ROOT=experiments/inheritance_dose_ladder/pilot
SEEDS="1 2 3 4 5 6"

PYTHONHASHSEED=0 python scripts/run_inheritance_ladder.py colonies \
  --output-dir $ROOT/colonies --seeds $SEEDS

python scripts/run_inheritance_ladder.py food-check --colonies $ROOT/colonies

PYTHONHASHSEED=0 python scripts/run_inheritance_ladder.py newborns \
  --colonies $ROOT/colonies --output-dir $ROOT/newborns --seeds $SEEDS \
  --starts cold dose_0 dose_1 --donors most_trained \
  --steps 50 --long-starts --repeats 10

python scripts/run_inheritance_ladder.py pilot-check --newborns $ROOT/newborns

python scripts/run_inheritance_ladder.py analyze \
  --newborns $ROOT/newborns --output $ROOT/results.json
```

Stage 1 has its own directory and seeds, and skips the two checks. Run `newborns` twice
into the same directory: once with no options after `--seeds`, for every start and parent,
then with the options above, including `--repeats 10`.

`scripts/ladder_cpu_run.sh` runs either stage on one CPU machine in Google Cloud. See the
[GCP guide](../../../guides/gcp-spot-vm-sweep.md#inheritance-ladder-one-command-cpu-only).

Add `--dry-run` to list the runs first. `newborns` skips runs it has already recorded, so
raising `--repeats` later adds only the new ones. Seeds can run side by side.

Each colony directory holds:

- `ladder_config.json`, every simulation setting it grew with,
- its checkpoint, which has every living agent's networks, birth network and replay, so
  allow for a large file,
- `births.jsonl`, one row per birth with the parent's age and training updates,
- the simulation database.

Each line in `newborns/seed_N.jsonl` is one newborn, with its food, reward, survival,
offspring and training updates at ages 10, 25, 50, 100 and 300.

## Stage 2 plan

Decided on 2026-12-29, after seeing Stage 1 and before any Stage 2 run. Anything not
mentioned here stays as it was in Stage 1.

**Question.** Does inheriting what a parent learned help the whole colony, or only the
child that gets it? Stage 1 added one child at a time to a settled colony, and only the
most trained parents gave a clear gain. When every birth inherits, parents are ordinary,
children compete for the same food, and learning can build up over generations.

### Colonies

Four birth rules, in both worlds:

| Colony | What each newborn gets | What it is for |
| --- | --- | --- |
| All cold | A new random network | Baseline |
| Mixed | A coin flip: `cold` or `dose_1` | Compares the two side by side |
| All full | Its parent's current network (`dose_1`) | Shows what happens when everyone inherits |
| All copied | The network its parent was born with (`dose_0`) | Separates passing on learning from copying a lucky founder's network |

- **Mixed colonies have two starts, not three.** Nothing in Stage 1 clearly beat a full
  dose, and a third start would cut the births per start by a third.
- **All-copied colonies stay in.** Without them, a colony gain could not be credited to
  learning.
- **`cold` is the baseline, not `dose_0`.** In a mixed colony, a `dose_0` child of an
  inheritor still gets what its grandparent learned.
- **All-cold colonies are grown again.** Stage 1's databases and checkpoints were not kept.

These settings change:

| Setting | Stage 1 | Stage 2 | Why |
| --- | --- | --- | --- |
| Colony length | 3,000 steps | 4,000 steps | Unvisited food piles up to 30 per node, and better foragers can live off it for a while. Only the last 1,000 steps are scored for population |
| Population cap | 48 | 96, for all four rules | Food should limit the colony. Cold colonies already reached 39, so a cap of 48 could hide a gain |
| Seeds | 11 to 40 | 41 to 80 | Stage 1 shaped these hypotheses, so they need fresh seeds |

### The trial

Seeds 7 to 10, which are not used again: 32 colonies, about 1.5 hours. The birth rules are
not compared in it. It has to pass four checks before the main run:

| Check | Pass | If it fails |
| --- | --- | --- |
| Coin flip | 45% to 55% of births in mixed colonies inherit, all pooled | Treat it as a bug |
| Cap | No colony reaches 96 | Raise it for all four rules and repeat the trial |
| Food left in the world | Its average changes by less than 75 between steps 3,001 to 3,500 and 3,501 to 4,000, for each world and birth rule | Repeat the trial at 6,000 steps |
| Births | Every mixed colony has both cold and inheriting newborns | Revise the design before the main run |

One agent eats 75 food in 500 steps, so a smaller change could not support even one extra
agent. A colony that dies out is left out of the food check, because its food is no longer
simulated. The births check counts only newborns that can be followed to age 50, as the
first test does.

The trial also reports, for the sections below:

- the births and different parents in each colony,
- the average population of all-cold colonies over the last 1,000 steps,
- the food all-cold colonies gather over the last 1,000 steps, as a share of the 4.8 per
  step that can grow, for each world.

### Size

40 seeds, so 320 colonies and 1,280,000 steps. That is about 8 hours on an
`n2-standard-32` at Stage 1's speed, and larger colonies would run slower. At 6,000 steps
it would take nearly 12, so the machine's time limit is set after the trial. It is 12 hours
unless changed.

The first plan was 30 seeds. Finding that the colony gains nothing needs the whole 95%
interval inside ±10%. If that were true, 30 seeds would show it about 47% to 65% of the
time, and 40 seeds about 71% to 84%. This assumes the worst case in the table below and
about 25 agents in a cold colony. Smaller colonies would lower the odds, so this is checked
again with the trial's all-cold population. The number of seeds is then fixed before the
main run, and none are added once results have been seen.

| Primary test | Smallest difference 40 seeds usually find | For scale |
| --- | ---: | --- |
| 1. The child | About 0.8 to 1.5 food | Full beat cold by 3.2 in Stage 1 |
| 2. The colony | About 2.3 agents at worst | Cold colonies ended with 13 to 39 |

These are estimates from how much Stage 1's colonies differed. The first depends on how
many different parents the births come from: six per colony gives 0.8, and one gives 1.5.
Test 1 can't rule out a small effect.

### Tests

**Primary**, as paired t-tests with Holm correction across the two:

1. **Inheriting helps the child.** In mixed colonies, newborns that inherit gather more
   food by age 50 than cold ones. This counts every newborn born at least 50 steps before
   the end. One that dies keeps the total it had.
2. **Inheriting helps the colony.** Over the last 1,000 steps, all-full colonies hold more
   agents than all-cold ones.

**Secondary**, reported without correction:

- Cold newborns do worse in mixed colonies than in all-cold ones.
- All-full colonies hold more agents than all-copied ones.
- The gain in mixed colonies grows with the parent's training, and with the number of
  births in a row that inherited.
- Inheritors have more offspring by age 300.

"Grows with" is measured by splitting each mixed colony's newborns in two: by whether their
parent had trained more than the colony's middle parent, and by whether their parent had
inherited too. The own gain (below) of one group is compared with that of the other. Cold
newborns are split the same way, so a parent that is simply better placed does not count as
a gain from inheriting.

The food results are reported in three parts, all by age 50:

- **Own gain:** full minus cold newborns, inside mixed colonies.
- **Shared gain:** newborns in all-full colonies minus newborns in all-cold ones.
- **Neighbor cost:** cold newborns in mixed colonies minus cold newborns in all-cold ones.

**Unit:** the seed. Each gives one number per test, averaged over both worlds. Each world
is also reported alone.

**Smallest effect that matters:** 10% of the all-cold value. "No effect" is claimed only
when the whole 95% interval is inside ±10%.

**Colonies that die out** count as zero agents from then on. They are not left out, because
that would hide the harm if a birth rule kills colonies. Their newborns still count in the
first test.

### What each result would mean

| Child | Colony | Conclusion |
| --- | --- | --- |
| Better | Larger | Inheriting learning pays at both scales |
| Better | Within ±10% | Inheritors win food from others. The colony gains nothing, unless there was no room to show a gain (below) |
| Better | Smaller | What is good for each child harms the colony |
| Unclear | Larger | The gain may need several generations to build up. Check it against unbroken inheritance |
| Better | Unclear | Claim the child's gain only |
| Unclear | Unclear | No claim. Check whether the gain follows the parent's training |

**No room to show a gain.** At most 4.8 food grows per step, enough for about 32 agents.
Cold `spread` colonies ended Stage 1 with 21 to 39, so they may already eat nearly all of
it. If all-cold colonies in a world gather more than 90% of the 4.8 in the trial, a flat
result there is reported as "no room to show a gain", not "the colony gains nothing". The
primary test does not change.

Whether `baldwinian` stays the default is decided after the main run. A gain for the child
alone is not enough to settle it.

### Limits of Stage 2

- **Few generations.** Only 48 of 1,118 pilot newborns had a child within 300 steps, so
  build-up may be hard to see.
- **Shared gain includes build-up.** Chains of inheritance break about half the time in
  mixed colonies and never in all-full ones. Own and shared gain are therefore also
  compared at the same chain length.
- **The 4,000 steps come from a small stand-in model**, not from AgentFarm. It was fitted
  to the pilot and Stage 1. The trial has to confirm that colonies have settled by then.

### Run Stage 2

`scripts/ladder_cpu_run.sh` runs the trial and then the main run on one machine in Google
Cloud. See the
[GCP guide](../../../guides/gcp-spot-vm-sweep.md#inheritance-ladder-one-command-cpu-only).
Record the commit on [#1384](https://github.com/Dooders/AgentFarm/issues/1384) before each.
The main run does not start until the trial checks pass and seed 11's birth logs match Stage 1.

The trial also grows seed 11 again with every birth cold, 3,000 steps and a cap of 48. Its
birth log has to match Stage 1's, which shows that the engine has not changed underneath
Stage 2. The same seed grows a different colony on another type of CPU, so if the logs
differ, compare the CPUs first.

By hand, each birth rule needs its own directory:

```bash
ROOT=experiments/inheritance_dose_ladder/stage_2_trial

for BIRTHS in cold mixed full copied; do
  PYTHONHASHSEED=0 python scripts/run_inheritance_ladder.py colonies \
    --births $BIRTHS --output-dir $ROOT/colonies/$BIRTHS --seeds 7 8 9 10 \
    --num-steps 4000 --max-population 96 --no-checkpoint
done

python scripts/run_inheritance_ladder.py score \
  --colonies $ROOT/colonies --output-dir $ROOT/scores

python scripts/run_inheritance_ladder.py trial-check --scores $ROOT/scores
```

For the main run, use another directory and its own seeds, then:

```bash
python scripts/run_inheritance_ladder.py analyze-colonies \
  --scores $MAIN/scores --trial $ROOT/scores --output $MAIN/results.json
```

`score` writes one small file per colony, so its database can be deleted afterwards. The file
holds the population, the food left and the food gathered at every step, and one row per
newborn: its start, its food and offspring by ages 10, 25, 50, 100 and 300, when it died, its
parent's training, and how many births in a row inherited.

In code, the coin flip is `cold_birth_share` on `IntrinsicEvolutionPolicy`, which is off by
default. Each draw comes from the run's seed and the child's ID, so it repeats exactly and
uses none of the simulation's random numbers. `mode` in `births.jsonl` is the start that child
got.

## Limits

- Luck may still hide a small effect. One newborn gathers only about 7 or 8 food in 50
  steps, a few pieces at a time. If gathers arrive independently, 24 seeds tested once
  would usually find only a difference of about a third, and finding 10% would take about
  9 to 12 repeats. That estimate was too hopeful. The pilot found that colonies differ far
  more than it assumed, so more than 20 repeats would be needed.
- Repeats only average out luck after birth. How much colonies and their parents differ
  can only be averaged out with more seeds.
- Moving picks a random direction, so agents can learn when to move but not where. There
  may be little skill to pass on. The pilot is there to find out.
- Agents act in the order they joined, so a newborn acts after everyone already alive and
  gets a late pick of the food. This is the same for every start, so it does not favor one
  over another, but it may lower what all of them gather.
  [#1089](https://github.com/Dooders/AgentFarm/issues/1089) would make the order random.
- Stage 1 adds one child to a settled colony. It does not show what happens when every
  child inherits.
- Runs in a matched set share their random state at birth and drift apart once the
  newborns act differently.
