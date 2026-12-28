"""Tests for scripts/analyze_early_life_fitness.py helper logic.

Covers the parts most likely to break silently: parent-id parsing, the
robustness verdict, the JSON portability sanitizer, and the per-run
extraction (offspring selection, right-censoring, survivor-conditioned reward
vs. action cohorts, and parent-anchored reward gap).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

_repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from scripts.analyze_early_life_fitness import (  # noqa: E402
    PRIMARY_GATE_METRIC,
    _collect_robust_hits,
    _extract_run_early_life,
    _greedy_share_by_profile,
    _greedy_share_lines,
    _json_safe,
    _pair_profile,
    _parent_of,
    _read_ecology_context,
    _read_newborn_greedy_share,
    _run_multi_arm_analysis,
    _run_single_pair_analysis,
    _resolve_treatment_arms,
    _summarize_ecology,
    _verdict,
    food_offspring_pairs,
)


class TestParentOf(unittest.TestCase):
    def test_normal(self):
        self.assertEqual(_parent_of("P:7"), "P")

    def test_founder(self):
        self.assertIsNone(_parent_of("::1"))

    def test_uuid_parent(self):
        self.assertEqual(_parent_of("abc-123-def:42"), "abc-123-def")

    def test_none_and_empty(self):
        self.assertIsNone(_parent_of(None))
        self.assertIsNone(_parent_of(""))

    def test_two_parent_genome_returns_none(self):
        self.assertIsNone(_parent_of("P1:P2:7"))


class TestVerdict(unittest.TestCase):
    def test_too_few_samples(self):
        out = _verdict([0.5])
        self.assertEqual(out["n"], 1)
        self.assertFalse(out["robust"])
        # Single sample cannot exclude zero.
        self.assertFalse(out["ci_excludes_zero"])

    def test_robust_effect(self):
        # Tightly clustered, same-sign deltas -> CI excludes zero, full agreement.
        out = _verdict([1.0, 1.1, 0.9, 1.05, 0.95, 1.0])
        self.assertTrue(out["ci_excludes_zero"])
        self.assertEqual(out["sign_agreement"], 1.0)
        self.assertTrue(out["robust"])

    def test_non_robust_when_straddling_zero(self):
        out = _verdict([1.0, -1.0, 0.5, -0.5, 0.2, -0.2])
        self.assertFalse(out["ci_excludes_zero"])
        self.assertFalse(out["robust"])

    def test_nans_dropped(self):
        out = _verdict([float("nan"), 1.0])
        self.assertEqual(out["n"], 1)


class TestJsonSafe(unittest.TestCase):
    def test_replaces_non_finite(self):
        cleaned = _json_safe(
            {"a": float("nan"), "b": [1.0, float("inf"), -float("inf")], "c": "x"}
        )
        self.assertIsNone(cleaned["a"])
        self.assertEqual(cleaned["b"], [1.0, None, None])
        self.assertEqual(cleaned["c"], "x")

    def test_round_trips_in_strict_json(self):
        payload = _json_safe({"ci": [float("nan"), 0.5]})
        # allow_nan=False raises on NaN/Infinity tokens; this must not raise.
        text = json.dumps(payload, allow_nan=False)
        self.assertEqual(json.loads(text), {"ci": [None, 0.5]})


def _build_db(path: Path) -> None:
    """Create a tiny simulation DB exercising the extraction edge cases.

    Layout (warmup=2, last_step=20):
    - ``P`` founder (genome ``::1``), parent of all offspring.
    - ``A`` born at 3, survives the whole run.
    - ``B`` born at 3, dies at 6 (reaches age 3 but not age 5).
    - ``C`` born at 18, too late to reach age 3 before the run ends (censored).
    """
    con = sqlite3.connect(str(path))
    cur = con.cursor()
    cur.execute(
        "CREATE TABLE agents (agent_id TEXT, birth_time INT, death_time INT, "
        "genome_id TEXT)"
    )
    cur.execute(
        "CREATE TABLE agent_states (agent_id TEXT, step_number INT, "
        "total_reward REAL, resource_level REAL, current_health REAL, age INT)"
    )
    cur.execute(
        "CREATE TABLE agent_actions (agent_id TEXT, step_number INT, reward REAL)"
    )

    cur.executemany(
        "INSERT INTO agents VALUES (?, ?, ?, ?)",
        [
            ("P", 0, None, "::1"),
            ("A", 3, None, "P:1"),
            ("B", 3, 6, "P:2"),
            ("C", 18, None, "P:3"),
        ],
    )

    states = []
    # Parent P: cumulative reward = 2 * step, for steps 0..20.
    for step in range(0, 21):
        states.append(("P", step, 2.0 * step, 10.0, 100.0, step))
    # A: cumulative reward = 1 * (step - birth), steps 3..20.
    for step in range(3, 21):
        states.append(("A", step, 1.0 * (step - 3), 10.0, 100.0, step - 3))
    # B: cumulative reward = 0.5 * (step - birth), steps 3..6 (dies at 6).
    for step in range(3, 7):
        states.append(("B", step, 0.5 * (step - 3), 10.0, 100.0, step - 3))
    # C: present but never reaches a scored age.
    for step in range(18, 21):
        states.append(("C", step, 1.0 * (step - 18), 10.0, 100.0, step - 18))
    cur.executemany("INSERT INTO agent_states VALUES (?, ?, ?, ?, ?, ?)", states)

    actions = [
        ("A", 3, 0.135),
        ("A", 4, -0.1),
        ("A", 5, 0.135),
        ("A", 6, 0.135),
        ("A", 7, 0.135),
        ("B", 3, 0.135),
        ("B", 4, 0.135),
        ("B", 5, 0.135),
    ]
    cur.executemany("INSERT INTO agent_actions VALUES (?, ?, ?)", actions)
    con.commit()
    con.close()


class TestExtractRunEarlyLife(unittest.TestCase):
    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "simulation_sim_test.db"
        _build_db(self.db_path)
        self.data = _extract_run_early_life(self.db_path, warmup=2, ages=[3, 5])

    def tearDown(self):
        self._tmp.cleanup()

    def test_offspring_selection_excludes_founder(self):
        # P (born 0 <= warmup) is excluded; A, B, C are offspring.
        self.assertEqual(self.data["n_offspring"], 3)
        self.assertEqual(self.data["last_step"], 20)

    def test_age3_censors_late_offspring(self):
        age3 = self.data["per_age"][3]
        # C (born 18) cannot reach age 3 before step 20, so only A and B count.
        self.assertEqual(age3["n_uncensored"], 2.0)
        self.assertEqual(age3["survival_rate"], 1.0)
        self.assertEqual(age3["n_reached"], 2.0)
        # A snap=3.0, B snap=1.5 -> mean 2.25.
        self.assertAlmostEqual(age3["rl_reward_at_age"], 2.25)
        self.assertAlmostEqual(age3["resource_at_age"], 10.0)

    def test_age3_parent_gap(self):
        # Parent window [3, 6] = 12 - 6 = 6. |3-6|=3, |1.5-6|=4.5 -> mean 3.75.
        self.assertAlmostEqual(self.data["per_age"][3]["parent_reward_gap"], 3.75)

    def test_age5_cohorts_differ(self):
        age5 = self.data["per_age"][5]
        # B dies at 6: reaches age 3 but not age 5.
        self.assertEqual(age5["survival_rate"], 0.5)
        # Reward cohort is survivors only (A); action cohort includes B too.
        self.assertEqual(age5["n_reached"], 1.0)
        self.assertEqual(age5["n_acted"], 2.0)
        self.assertAlmostEqual(age5["rl_reward_at_age"], 5.0)

    def test_curves_present(self):
        self.assertTrue(self.data["survival_curve"])
        self.assertTrue(self.data["rl_reward_curve"])

    def test_no_offspring_returns_none(self):
        # With a warmup past every birth, there are no offspring.
        self.assertIsNone(_extract_run_early_life(self.db_path, warmup=100, ages=[3]))


class TestFoodAndOffspring(unittest.TestCase):
    """Food and offspring count every newborn, including the ones that died."""

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "simulation_sim_test.db"
        _build_db(self.db_path)
        con = sqlite3.connect(str(self.db_path))
        con.execute("ALTER TABLE agent_actions ADD COLUMN action_type TEXT")
        con.execute("ALTER TABLE agent_actions ADD COLUMN details TEXT")
        con.executemany(
            "INSERT INTO agent_actions (agent_id, step_number, action_type, details) VALUES (?, ?, ?, ?)",
            [
                # Born at 3, so step 4 is A's first and step 8 its fifth.
                ("A", 4, "gather", json.dumps({"amount_gathered": 3})),
                ("A", 8, "gather", json.dumps({"amount_gathered": 2})),
                ("A", 9, "gather", json.dumps({"amount_gathered": 1})),
                ("A", 5, "gather", json.dumps({"gathering_range": 6})),
                ("A", 6, "move", json.dumps({"amount_gathered": 99})),
                ("A", 7, "gather", None),
                # Dies at 6 and keeps what it gathered.
                ("B", 5, "gather", json.dumps({"amount_gathered": 1})),
            ],
        )
        con.execute("INSERT INTO agents VALUES ('A1', 7, NULL, 'A:1')")
        con.execute("INSERT INTO agents VALUES ('A2', 12, NULL, 'A:2')")
        con.commit()
        con.close()

    def tearDown(self):
        self._tmp.cleanup()

    def test_dead_newborns_are_counted(self):
        data = _extract_run_early_life(self.db_path, warmup=2, ages=[5])
        age5 = data["per_age"][5]
        # A, B, A1 and A2 could all reach age 5: food 5, 1, 0 and 0.
        self.assertEqual(age5["n_uncensored"], 4.0)
        self.assertAlmostEqual(age5["food_by_age"], 6.0 / 4)
        # Only A1 was born within A's first 5 steps.
        self.assertAlmostEqual(age5["offspring_by_age"], 1.0 / 4)

    def test_food_is_missing_without_action_details(self):
        plain = Path(self._tmp.name) / "plain.db"
        _build_db(plain)
        data = _extract_run_early_life(plain, warmup=2, ages=[3])
        self.assertTrue(math.isnan(data["per_age"][3]["food_by_age"]))
        self.assertEqual(data["per_age"][3]["offspring_by_age"], 0.0)
        self.assertEqual(food_offspring_pairs(plain), [])

    def test_pairs_leave_out_newborns_the_run_was_too_short_for(self):
        pairs = food_offspring_pairs(self.db_path, food_age=5, offspring_age=10)
        # A and B, then A1 (born 7). A2 (born 12) and C (born 18) are too late.
        self.assertEqual(sorted(pairs), [(0.0, 0.0), (1.0, 0.0), (5.0, 2.0)])
        # The longer of the two ages decides, whichever it is.
        swapped = food_offspring_pairs(self.db_path, food_age=10, offspring_age=5)
        self.assertEqual(sorted(swapped), [(0.0, 0.0), (1.0, 0.0), (6.0, 1.0)])


class TestMultiArmHelpers(unittest.TestCase):
    def test_resolve_treatment_arms_prefers_list(self):
        args = argparse.Namespace(treatment_arm="lamarckian", treatment_arms=["p2", "p3"])
        self.assertEqual(_resolve_treatment_arms(args), ["p2", "p3"])

    def test_resolve_treatment_arms_single_fallback(self):
        args = argparse.Namespace(treatment_arm="lamarckian", treatment_arms=None)
        self.assertEqual(_resolve_treatment_arms(args), ["lamarckian"])

    def test_collect_robust_hits(self):
        paired_by_arm = {
            "p2": {
                "balanced": {
                    "ages": {
                        10: {
                            "verdicts": {
                                PRIMARY_GATE_METRIC: {
                                    "robust": True,
                                    "mean_delta": 1.5,
                                }
                            }
                        }
                    }
                }
            }
        }
        hits = _collect_robust_hits(paired_by_arm, ages=[10])
        self.assertEqual(len(hits), 1)
        self.assertIn("p2", hits[0])
        self.assertIn("balanced", hits[0])

    def test_pair_profile_delta_shape(self):
        baseline = {
            42: {"per_age": {10: {"rl_reward_at_age": 5.0, "survival_rate": 1.0}}},
        }
        treatment = {
            42: {"per_age": {10: {"rl_reward_at_age": 7.0, "survival_rate": 1.0}}},
        }
        out = _pair_profile(baseline, treatment, ages=[10])
        delta = out["ages"][10]["per_seed_delta"][42]["rl_reward_at_age"]
        self.assertAlmostEqual(delta, 2.0)


class TestReadEcologyContext(unittest.TestCase):
    """Tests for _read_ecology_context — ecology density context from metadata."""

    def test_missing_metadata_returns_empty(self):
        with TemporaryDirectory() as tmp:
            self.assertEqual(_read_ecology_context(Path(tmp)), {})

    def test_reads_final_population_and_max_population(self):
        with TemporaryDirectory() as tmp:
            meta = {
                "final_population": 30,
                "resolved_initial_conditions": {"max_population": 32},
            }
            (Path(tmp) / "intrinsic_evolution_metadata.json").write_text(
                json.dumps(meta), encoding="utf-8"
            )
            ctx = _read_ecology_context(Path(tmp))
        self.assertEqual(ctx["final_population"], 30)
        self.assertEqual(ctx["configured_max_population"], 32)
        self.assertAlmostEqual(ctx["saturation_ratio"], 30 / 32)

    def test_saturation_ratio_1_when_fully_saturated(self):
        with TemporaryDirectory() as tmp:
            meta = {
                "final_population": 8,
                "resolved_initial_conditions": {"max_population": 8},
            }
            (Path(tmp) / "intrinsic_evolution_metadata.json").write_text(
                json.dumps(meta), encoding="utf-8"
            )
            ctx = _read_ecology_context(Path(tmp))
        self.assertAlmostEqual(ctx["saturation_ratio"], 1.0)

    def test_malformed_json_returns_empty(self):
        with TemporaryDirectory() as tmp:
            (Path(tmp) / "intrinsic_evolution_metadata.json").write_text(
                "not json", encoding="utf-8"
            )
            self.assertEqual(_read_ecology_context(Path(tmp)), {})

    def test_read_error_returns_empty(self):
        with TemporaryDirectory() as tmp:
            meta_path = Path(tmp) / "intrinsic_evolution_metadata.json"
            meta_path.write_text("{}", encoding="utf-8")
            with patch.object(Path, "read_text", side_effect=OSError("denied")):
                self.assertEqual(_read_ecology_context(Path(tmp)), {})

    def test_partial_metadata_no_saturation_ratio(self):
        """If max_population is absent, saturation_ratio should not be set."""
        with TemporaryDirectory() as tmp:
            meta = {"final_population": 12}
            (Path(tmp) / "intrinsic_evolution_metadata.json").write_text(
                json.dumps(meta), encoding="utf-8"
            )
            ctx = _read_ecology_context(Path(tmp))
        self.assertEqual(ctx["final_population"], 12)
        self.assertNotIn("saturation_ratio", ctx)

    def test_invalid_nested_metadata_types_are_ignored(self):
        with TemporaryDirectory() as tmp:
            meta = {
                "final_population": "not-an-int",
                "resolved_initial_conditions": [],
                "policy": {"max_population": "32"},
            }
            (Path(tmp) / "intrinsic_evolution_metadata.json").write_text(
                json.dumps(meta), encoding="utf-8"
            )
            ctx = _read_ecology_context(Path(tmp))
        self.assertEqual(ctx["configured_max_population"], 32)
        self.assertNotIn("final_population", ctx)
        self.assertNotIn("saturation_ratio", ctx)


class TestNewbornGreedyShare(unittest.TestCase):
    """The report must show how often each arm's newborns used their network."""

    SHARES = {"baldwinian": 0.25, "lamarckian": 0.5, "p2": 0.75}

    def _write_metadata(self, run_dir: Path, metrics: object) -> None:
        run_dir.mkdir(parents=True, exist_ok=True)
        meta = {"initial_conditions": {"warmup_steps": 2}, "policy_inheritance_metrics": metrics}
        (run_dir / "intrinsic_evolution_metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    def _write_arms(self, root: Path) -> None:
        for arm, share in self.SHARES.items():
            run_dir = root / arm / "stable_balanced" / "seed_1"
            self._write_metadata(run_dir, {"newborn_greedy_share": {"10": share, "25": None}})
            _build_db(run_dir / "simulation_sim_1.db")

    def test_reads_horizons_and_drops_empty_ones(self):
        with TemporaryDirectory() as tmp:
            self._write_metadata(Path(tmp), {"newborn_greedy_share": {"10": 0.25, "25": 0.5, "50": None}})
            self.assertEqual(_read_newborn_greedy_share(Path(tmp)), {10: 0.25, 25: 0.5})

    def test_missing_or_older_metadata_returns_empty(self):
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            self.assertEqual(_read_newborn_greedy_share(run_dir), {})
            for metrics in ({"warmstart_applied": 1}, None):
                self._write_metadata(run_dir, metrics)
                self.assertEqual(_read_newborn_greedy_share(run_dir), {})
            (run_dir / "intrinsic_evolution_metadata.json").write_text("not json", encoding="utf-8")
            self.assertEqual(_read_newborn_greedy_share(run_dir), {})

    def test_averages_runs_and_ignores_runs_without_counts(self):
        runs = {
            "balanced": {1: {"newborn_greedy_share": {10: 0.2}}, 2: {"newborn_greedy_share": {10: 0.4}}, 3: {}},
            "buffered": {1: {}},
        }
        summary = _greedy_share_by_profile(runs)
        self.assertEqual(set(summary), {"balanced"})
        self.assertAlmostEqual(summary["balanced"][10], 0.3)

    def test_table_is_omitted_when_nothing_was_recorded(self):
        self.assertEqual(_greedy_share_lines(None, ["balanced"], ["baldwinian"]), [])
        self.assertEqual(_greedy_share_lines({"baldwinian": {}}, ["balanced"], ["baldwinian"]), [])

    def test_ladder_report_lists_every_arm(self):
        with TemporaryDirectory() as tmp:
            root, out = Path(tmp), Path(tmp) / "out"
            self._write_arms(root)
            code = _run_multi_arm_analysis(root, "baldwinian", ["lamarckian", "p2"], ["balanced"], [3], out)
            markdown = (out / "early_life_ladder_summary.md").read_text(encoding="utf-8")
            summary = json.loads((out / "early_life_ladder_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(code, 0)
        self.assertIn("## Newborn decisions made by the network", markdown)
        for arm, share in self.SHARES.items():
            self.assertIn(f"| balanced | {arm} | {share:.3f} |", markdown)
            self.assertEqual(summary["newborn_greedy_share_by_arm"][arm]["balanced"], {"10": share})

    def test_single_pair_report_lists_both_arms(self):
        with TemporaryDirectory() as tmp:
            root, out = Path(tmp), Path(tmp) / "out"
            self._write_arms(root)
            code = _run_single_pair_analysis(root, "baldwinian", "p2", ["balanced"], [3], out)
            markdown = (out / "early_life_summary.md").read_text(encoding="utf-8")
        self.assertEqual(code, 0)
        self.assertIn("| balanced | baldwinian | 0.250 |", markdown)
        self.assertIn("| balanced | p2 | 0.750 |", markdown)


class TestSummarizeEcology(unittest.TestCase):
    """Tests for _summarize_ecology — aggregate ecology context dicts."""

    def test_empty_list_returns_empty(self):
        self.assertEqual(_summarize_ecology([]), {})

    def test_aggregates_mean_final_population(self):
        eco_list = [
            {
                "final_population": 30,
                "configured_max_population": 32,
                "saturation_ratio": 30 / 32,
            },
            {
                "final_population": 32,
                "configured_max_population": 32,
                "saturation_ratio": 1.0,
            },
        ]
        summary = _summarize_ecology(eco_list)
        self.assertEqual(summary["n_runs"], 2)
        self.assertAlmostEqual(summary["mean_final_population"], 31.0)
        self.assertAlmostEqual(summary["mean_saturation_ratio"], (30 / 32 + 1.0) / 2)
        self.assertEqual(summary["configured_max_population"], 32)

    def test_uses_first_configured_max_population(self):
        eco_list = [
            {"configured_max_population": 8},
            {"configured_max_population": 8},
        ]
        summary = _summarize_ecology(eco_list)
        self.assertEqual(summary["configured_max_population"], 8)

    def test_missing_saturation_excluded_from_mean(self):
        eco_list = [
            {"final_population": 5},  # no saturation_ratio
            {"final_population": 7, "saturation_ratio": 0.875},
        ]
        summary = _summarize_ecology(eco_list)
        # mean_saturation_ratio computed from only the one run with it
        self.assertAlmostEqual(summary["mean_saturation_ratio"], 0.875)


if __name__ == "__main__":
    unittest.main()
