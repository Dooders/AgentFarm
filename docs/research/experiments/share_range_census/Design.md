# Share range and late census: frozen design

**Status:** Frozen before the main runs.
**Engine commit:** `b176317fbd56b9804e07056bc9dce2181bd576fe`
**Runner:** `farm.experiments.share_range_census`

## Question

In the AgentFarm development ecology, with gathering range held at 6, does cutting `share_range` from 30 to 6 change the living census at step 400?

## Primary hypothesis

Cutting `share_range` from 30 to 6 lowers late census. The proposed mechanism is that fewer needy agents receive a 2-resource transfer that would have kept them alive through the post-peak crash.

## Arms

| Arm | `modules.share_range` | Everything else |
|---|---|---|
| `wide` | 30 | development defaults |
| `local` | 6 | development defaults |

The same seeds run in both arms. Gathering range stays 6. Learning stays on, with default `prior_strength` 0.1. This is not a learning claim.

## Controls

A `no_learning` arm is not required, because the cause is share range, not training. A no-share arm is not in the primary contrast.

## Manipulation check

The test did not happen unless all of the following hold on the main runs:

1. Every `wide` run's saved `config.json` has `modules.share_range` 30, and every `local` run has 6.
2. Every run's saved `agent_behavior.gathering_range` is 6.
3. Every successful share's logged `details.share_range` matches the arm.
4. Both arms complete at least one successful share across the main runs.

Step-end donor-target distances are recorded, but they are not part of the pass/fail check. Agents can move after sharing, so a local share can appear farther than 6 at step end.

## Primary measure

Living census at step 400: the number of `agent_states` rows with `step_number = 400`. Extinct populations count as 0. A census of 50 counts as 50. The seed is the unit of evidence.

## Analysis

Paired t-test of `local` minus `wide` census, using `farm.stats.paired_ttest`. Report the mean difference, the 95% interval, and Cohen's `dz`. One primary comparison, so no Holm correction.

## Exclusion

Drop a run only if it crashes twice. Do not drop a run because of its census. If missing runs cluster in one arm, report that.

## Smallest effect that matters

3 agents of late census.

## Verdict table

The first matching row is the verdict. The contrast is local minus wide.

| Primary result | Verdict |
|---|---|
| The manipulation check fails | No verdict: the test did not happen |
| The whole interval lies closer to zero than 3 agents | No effect that matters |
| The interval excludes zero in the predicted direction (upper end below 0) | Supported |
| The interval excludes zero in the other direction (lower end above 0) | Contradicted |
| Anything else | Unclear |

## Sample size

Pilot seeds 9101–9105, never reused. The pilot paired standard deviation was 3.63 agents. The normal-approximation sample for 80% power to detect 3 agents is 12, rounded up to the floor of 20. Main seeds are 2001–2020.

## Secondary measures

Successful shares, deaths by step 400, and failed shares with no target in range. These cannot support the primary conclusion.

## Attack on the plan

1. Share may be rare, so range never binds. The manipulation check requires both arms to complete successful shares, and requires the logged share range to match the arm.
2. Step-end positions can differ from positions at the moment of sharing. Distances are reported as approximate and are not the pass/fail check.
3. The population cap of 50 may hide a gap. Peak census and time at the cap will be reported as a rival check, not as a change to the primary measure.
4. Learning stays on, so a census gap could mix share range with later policy differences. The arms share seeds and differ only in `share_range` at the start; later divergence is part of the treatment.
5. Five pilot seeds estimate variance poorly. The main sample is rounded up, with a floor of 20.

## Horizon

400 steps. Phase 0 deaths on seed 424242 began at step 147, so 400 steps leaves time for a post-peak census.
