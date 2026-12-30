# Question and hypotheses

## Question

In the AgentFarm development ecology, with gathering range held at 6, does cutting `share_range` from 30 to 6 change the living census at step 400?

## Definitions

- **Share range:** the live config field `modules.share_range`. A share succeeds only if another living agent lies within that Euclidean radius, the donor keeps `min_keep_resources` (5) and can give `share_amount` (2), and the target is the nearby agent with the lowest resource level.
- **Local interaction:** `share_range = 6`, matching development `gathering_range`.
- **Wide interaction:** `share_range = 30`, the development default. On a 50×50 world this reaches most of the map from the centre.
- **Late census:** number of agents with a row in `agent_states` at step 400. An extinct population counts as 0. A population at the cap of 50 counts as 50.
- **Learning:** left at the development default. This is not a learning claim, so a `no_learning` arm is not required for the primary contrast.

## Primary hypothesis

Cutting `share_range` from 30 to 6 **lowers** late census. The proposed mechanism is that fewer needy agents receive a 2-resource transfer that would have kept them alive through the post-peak crash, so more of them die before step 400.

## What would prove it wrong

The 95% interval for local minus wide late census lies entirely at or above 0, or the interval excludes 0 in the positive direction (local census higher).

## Rival explanations

1. **Share is rare, so range never binds.** Prediction: successful shares are uncommon in both arms, and the wide arm almost never completes a share whose donor-target distance exceeds 6. If the wide arm never uses the extra range, the manipulation check fails.
2. **Donors in the wide arm give away resources they need.** Prediction: local census is higher, not lower, and donor resource levels after failed or successful shares are higher in the local arm.
3. **The cap hides the gap.** Prediction: both arms spend most of the run at census 50, and late census differs by less than the smallest effect that matters even if peak timing differs.

## Smallest effect that matters

**3 agents** of late census. Phase 0's 200-step development run finished at 32 living agents. Three agents is about one tenth of that census, large enough that a reader would treat the two ranges as different group outcomes. This number is set before any share-range run.

## Secondary questions

These cannot support the primary conclusion.

1. Does the local arm complete fewer successful shares by step 400?
2. Does the local arm record more deaths by step 400?
3. Does the local arm have more failed shares whose recorded error is that no target was in range?
