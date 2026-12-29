# Decisions

## 2026-12-29 — Branch point

- Choice: treat local `dev` at `959013a8ff87cbf69033cd7f07cad1c805560a17` as the engine commit.
- Alternatives: wait for a later `dev`.
- Why: `git fetch origin dev` showed local `dev` already matched `origin/dev`. The brief says record the commit branched from and not bring in newer changes until every run is finished.

## 2026-12-29 — Draft folder

- Choice: keep Phase 0 notes under `experiments/_draft/` until a slug exists.
- Alternatives: pick a slug before knowing the instrument.
- Why: the brief says to use `experiments/_draft/` until a slug exists, then rename.

## 2026-12-29 — Nested database settings

- Choice: set `config.database.use_in_memory_db` and `config.database.persist_db_on_completion`, then read the saved `config.json`.
- Alternatives: set flat attributes on `SimulationConfig`.
- Why: the first Phase 0 attempt set the flat names, the saved config still had in-memory DB with persist off, and no `.db` was written.

## 2026-12-29 — Speed figure for planning

- Choice: plan with 19.21 ms per agent-step from the 200-step development run on this host.
- Alternatives: use the brief's 12 to 15 ms figure.
- Why: the brief says to use the measured figure. This host is slower.

## 2026-12-29 — Winning question

- Choice: candidate 1, learning versus `no_learning` and late census. Runner-up: candidate 2, heterogeneous intrinsic goals.
- Alternatives: observation radius, type mix, withholding attack, scarcity interaction, communication, random versus priors.
- Why: candidate 1 scored 5 on testable, affordable and not built in, and a yes or a no both matter. Communication and random-versus-priors scored 1 or 2 on "not built in". Scarcity is a possible secondary contrast, not the first question.

## 2026-12-29 — Narrow the question after literature

- Choice: keep the learning-versus-`no_learning` census question, narrowed to this engine with action-weight priors left on.
- Alternatives: switch to the runner-up on heterogeneous intrinsic goals.
- Why: literature verdict was partly answered. Other worlds have compared learning with non-learning or heuristic agents, but none answered this contrast on the current AgentFarm engine.

## 2026-12-29 — Main sample size

- Choice: 20 paired seeds, 1001–1020.
- Alternatives: 7 seeds from the raw power calculation, or 12 after a 50% inflation.
- Why: the pilot paired SD was 2.68. Five seeds estimate variance poorly, and 20 still fits the budget. The pilot sign was not used to choose the sample.
