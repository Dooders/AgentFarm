"""Unit tests for lineage assortment measurement and the frozen verdict rule."""

from farm.experiments.movement_lineage_assortment.analysis import analyze_pairs, verdict_from_interval
from farm.experiments.movement_lineage_assortment.measure import (
    excess_assortment_at_step,
    founding_lineage_map,
)


def test_founding_lineage_walks_genome_ids() -> None:
    agents = [
        ("founder_a", "::1"),
        ("founder_b", "::2"),
        ("child_a", "founder_a:1"),
        ("grand_a", "child_a:1"),
    ]
    mapping = founding_lineage_map(agents)
    assert mapping["founder_a"] == "founder_a"
    assert mapping["child_a"] == "founder_a"
    assert mapping["grand_a"] == "founder_a"
    assert mapping["founder_b"] == "founder_b"


def test_excess_assortment_is_positive_when_lineages_are_clumped() -> None:
    lineage_of = {
        "a1": "A",
        "a2": "A",
        "a3": "A",
        "b1": "B",
        "b2": "B",
        "b3": "B",
    }
    positions = [
        ("a1", 0.0, 0.0),
        ("a2", 0.5, 0.0),
        ("a3", 0.0, 0.5),
        ("b1", 20.0, 20.0),
        ("b2", 20.5, 20.0),
        ("b3", 20.0, 20.5),
    ]
    value = excess_assortment_at_step(positions, lineage_of, k=2, min_living=3)
    assert value is not None
    assert value > 0.3


def test_excess_assortment_near_zero_when_lineages_alternate() -> None:
    lineage_of = {f"a{i}": "A" for i in range(4)}
    lineage_of.update({f"b{i}": "B" for i in range(4)})
    positions = []
    for i in range(4):
        positions.append((f"a{i}", float(i), 0.0))
        positions.append((f"b{i}", float(i), 0.4))
    value = excess_assortment_at_step(positions, lineage_of, k=2, min_living=3)
    assert value is not None
    assert abs(value) < 0.35


def test_verdict_table_order() -> None:
    assert (
        verdict_from_interval(manipulation_ok=False, ci_low=0.2, ci_high=0.3)
        == "No verdict: the test did not happen"
    )
    assert verdict_from_interval(manipulation_ok=True, ci_low=-0.02, ci_high=0.03) == "No effect that matters"
    assert verdict_from_interval(manipulation_ok=True, ci_low=0.01, ci_high=0.08) == "Supported"
    assert verdict_from_interval(manipulation_ok=True, ci_low=-0.09, ci_high=-0.01) == "Contradicted"
    assert verdict_from_interval(manipulation_ok=True, ci_low=-0.02, ci_high=0.08) == "Unclear"


def test_analyze_pairs_supported_when_slow_is_higher() -> None:
    slow = [0.20, 0.22, 0.18, 0.21, 0.19, 0.23]
    fast = [0.10, 0.11, 0.09, 0.12, 0.10, 0.11]
    result = analyze_pairs(slow, fast, manipulation_ok=True)
    assert result["mean_diff_slow_minus_fast"] > 0.05
    assert result["verdict"] == "Supported"
