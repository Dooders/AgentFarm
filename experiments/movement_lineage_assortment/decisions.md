# Decisions

## 2027-01-01 — Branch commit

Choice: branch from `dev` at `b176317fbd56b9804e07056bc9dce2181bd576fe`.
Alternatives: wait for a newer `dev`.
Reason: the brief says record the commit and do not bring in newer changes until every run is finished. Local `dev` matched `origin/dev` after fetch.

## 2027-01-01 — Phase 0 horizons

Choice: 80-step paired determinism runs, then a 200-step speed and behavior run.
Alternatives: 1000-step speed run as in the brief's example.
Reason: 80 steps is enough to hash trajectories; 200 steps is enough for deaths to appear (first death at 165) and to measure ms per agent-step. A 1000-step run would spend budget before the question is chosen.

## 2027-01-01 — Sequential runs

Choice: run pilot and main cells one at a time.
Alternatives: two or four parallel workers.
Reason: a two-worker pilot used about 2 GB RSS per worker, left 1.4 GB available, and slowed steps from about 0.2 s to several seconds. Sequential runs keep the host inside memory. The aborted parallel attempt produced no completed cells and is not evidence.

## 2027-01-01 — Planning speed

Choice: plan with 6 ms per agent-step and a 1.5× wall-time margin.
Alternatives: use the brief's 12 to 15 ms, or the fastest Phase 0 figure (3.85 ms).
Reason: the brief says use the measured figure. 6 ms sits above the 200-step measurement of 4.524 and the slower 80-step measurement of 5.401.
