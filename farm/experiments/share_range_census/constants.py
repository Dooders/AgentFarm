"""Frozen constants for the share-range census study."""

SLUG = "share_range_census"
ENGINE_COMMIT = "b176317fbd56b9804e07056bc9dce2181bd576fe"
HORIZON = 400
GATHERING_RANGE = 6
ARMS = {
    "wide": 30.0,
    "local": 6.0,
}
SMALLEST_EFFECT = 3.0
PILOT_SEEDS = (9101, 9102, 9103, 9104, 9105)
