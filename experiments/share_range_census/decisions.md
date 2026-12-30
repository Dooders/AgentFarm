# Decisions

## 2026-12-30 — Branch from current `dev`

Choice: start from `dev` at `b176317fbd56b9804e07056bc9dce2181bd576fe`.
Alternatives: the previous iteration's branch `research/learning-vs-nolearn`, or the older local snapshot `959013a8`.
Why: the brief says to branch from `dev` and record the commit. The previous study is not merged. The two commits after `959013a8` only add a dose-mode test, so they do not change the engine.

## 2026-12-30 — Previous study is a candidate, not a seed

Choice: treat PR 1394 and its suggested next question as one Phase 1 candidate among others.
Alternatives: continue that study as the default next question.
Why: the launch instructions say not to repeat that study and not to treat its next question as a seed. Scoring decides.

## 2026-12-30 — Winner is share range, not the uncapped learning follow-up

Choice: candidate 3, `share_range` 30 vs 6.
Alternatives: uncapped learning gap (candidate 1); heterogeneous goals (candidate 2).
Why: candidate 3 scored 24, candidate 6 scored 23, candidates 1 and 2 scored 22. Candidate 3 is affordable and sits on local interaction. Candidate 1 has a memory risk on this host.

## 2026-12-30 — Literature verdict is partly answered

Choice: keep the AgentFarm share-range question, narrowed to this engine and late census.
Alternatives: switch to the runner-up because sharing-versus-not-sharing is already studied.
Why: the brief says to narrow when the question is partly answered. The missing part is the range contrast on this engine.

## 2026-12-30 — Primary direction is a lower local census

Choice: predict that `share_range` 6 lowers late census relative to 30.
Alternatives: predict a rise, because Stevenson 2023 found sharing harmful; or a two-sided test with no direction.
Why: AgentFarm share is a need-based transfer to the poorest nearby agent, closer to Hao et al. than to Stevenson's neighbour rescue. The hypothesis needs one direction. A rise would count as Contradicted.

## 2026-12-30 — Manipulation check uses logged share_range, not step-end distance

Choice: pass the manipulation check from saved config and logged `details.share_range`.
Alternatives: require reconstructed step-end distances to lie inside the arm range.
Why: the pilot showed local successful shares with step-end distances above 6. Agents can move after sharing, so step-end distance is a noisy reconstruction. The logged share range is the setting the action actually used.

## 2026-12-30 — Main sample is 20 paired seeds

Choice: seeds 2001–2020.
Alternatives: 12 seeds from the power formula alone.
Why: the pilot paired SD was 3.63, which gives about 12 seeds for 80% power at 3 agents. Five pilot seeds estimate variance poorly, so the design floor is 20.

## 2026-12-30 — Smallest effect is 3 agents

Choice: 3 agents of late census.
Alternatives: 1 agent; 5 agents.
Why: Phase 0 finished a 200-step run at 32 agents. Three is about one tenth of that census, set before any share-range run.
