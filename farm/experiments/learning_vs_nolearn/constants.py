"""Frozen constants for the learning-versus-no-learning census study."""

from __future__ import annotations

ARMS: tuple[str, ...] = ("learning", "no_learning", "random")
PRIMARY_ARMS: tuple[str, ...] = ("learning", "no_learning")
HORIZON = 400
SESOI_AGENTS = 3.0
PILOT_SEEDS: tuple[int, ...] = (9101, 9102, 9103, 9104, 9105)
# Set from the pilot paired-difference SD, then frozen. Pilot seeds are excluded.
MAIN_SEEDS: tuple[int, ...] = tuple(range(1001, 1021))
ENGINE_COMMIT = "959013a8ff87cbf69033cd7f07cad1c805560a17"
RUNNER_NAME = "learning_vs_nolearn"
PRIMARY_ENDPOINT = {
    "name": "late_census_step_400",
    "formula": "count of agent_states rows at step_number == 400; extinct runs count as 0",
    "contrast": "learning minus no_learning, paired by seed",
    "window": "step 400",
}
PLANNED_ANALYSIS = "paired_ttest"
CORRECTION_METHOD = "none"
