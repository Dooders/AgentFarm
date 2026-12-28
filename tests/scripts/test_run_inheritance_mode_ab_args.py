"""Tests for the ``scripts/run_inheritance_mode_ab.py`` CLI / preset table.

Covers the subset that can be exercised without a full simulation: parser
defaults, choice validation, and the ARM_PRESETS / DEFAULT_ARMS constants.
"""

from __future__ import annotations

import os
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO

_repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

from farm.core.policy_inheritance import (  # noqa: E402
    P2_PLASTICITY_DAMPING,
    P3_REPLAY_BUFFER_LIMIT,
    P4_BLEND_ALPHA,
    P4_FITNESS_GATE_MIN_RESOURCES,
)
from scripts.run_inheritance_mode_ab import (  # noqa: E402
    ARM_PRESETS,
    DEFAULT_ARMS,
    _build_parser,
    _build_runner_args,
    _print_dry_run,
)


class TestArmPresetsConstant(unittest.TestCase):
    def test_all_p_modes_present(self):
        for mode in ("p2", "p3", "p4"):
            self.assertIn(mode, ARM_PRESETS, f"ARM_PRESETS missing '{mode}'")

    def test_baseline_arms_present(self):
        self.assertIn("baldwinian", ARM_PRESETS)
        self.assertIn("lamarckian", ARM_PRESETS)

    def test_each_preset_maps_to_correct_mode(self):
        for arm, preset in ARM_PRESETS.items():
            self.assertEqual(
                preset["inheritance_mode"],
                arm,
                f"ARM_PRESETS[{arm!r}]['inheritance_mode'] != {arm!r}",
            )

    def test_default_arms_are_subset_of_presets(self):
        for arm in DEFAULT_ARMS:
            self.assertIn(arm, ARM_PRESETS)


class TestABParserArmChoices(unittest.TestCase):
    def test_default_arms_are_baseline_pair(self):
        args = _build_parser().parse_args([])
        self.assertEqual(args.arms, ["baldwinian", "lamarckian"])

    def test_p2_arm_accepted(self):
        args = _build_parser().parse_args(["--arms", "p2"])
        self.assertEqual(args.arms, ["p2"])

    def test_p3_arm_accepted(self):
        args = _build_parser().parse_args(["--arms", "p3"])
        self.assertEqual(args.arms, ["p3"])

    def test_p4_arm_accepted(self):
        args = _build_parser().parse_args(["--arms", "p4"])
        self.assertEqual(args.arms, ["p4"])

    def test_multiple_arms_including_new_modes(self):
        args = _build_parser().parse_args(["--arms", "baldwinian", "p2", "p3", "p4"])
        self.assertEqual(args.arms, ["baldwinian", "p2", "p3", "p4"])

    def test_invalid_arm_rejected(self):
        with pytest.raises(SystemExit):
            _build_parser().parse_args(["--arms", "epigenetic"])

    def test_all_arms_accepted_together(self):
        args = _build_parser().parse_args(
            ["--arms", "baldwinian", "lamarckian", "p2", "p3", "p4"]
        )
        self.assertEqual(set(args.arms), set(ARM_PRESETS))


class TestWarmstartTuningForwarding(unittest.TestCase):
    def test_defaults_forwarded_to_runner_args(self):
        args = _build_parser().parse_args(["--arms", "p4"])
        runner_args = _build_runner_args(args, "p4", Path("/tmp/out"))
        self.assertEqual(
            runner_args.warmstart_plasticity_damping, P2_PLASTICITY_DAMPING
        )
        self.assertEqual(
            runner_args.warmstart_replay_buffer_limit, P3_REPLAY_BUFFER_LIMIT
        )
        self.assertEqual(runner_args.warmstart_blend_alpha, P4_BLEND_ALPHA)
        self.assertEqual(
            runner_args.warmstart_fitness_gate_min_resources,
            P4_FITNESS_GATE_MIN_RESOURCES,
        )
        self.assertIsNone(runner_args.newborn_epsilon)

    def test_overrides_forwarded_to_runner_args(self):
        args = _build_parser().parse_args(
            [
                "--arms", "p4",
                "--warmstart-plasticity-damping", "0.25",
                "--warmstart-replay-buffer-limit", "64",
                "--warmstart-blend-alpha", "0.75",
                "--warmstart-fitness-gate-min-resources", "5.0",
                "--newborn-epsilon", "0.2",
            ]
        )
        runner_args = _build_runner_args(args, "p4", Path("/tmp/out"))
        self.assertEqual(runner_args.warmstart_plasticity_damping, 0.25)
        self.assertEqual(runner_args.warmstart_replay_buffer_limit, 64)
        self.assertEqual(runner_args.warmstart_blend_alpha, 0.75)
        self.assertEqual(runner_args.warmstart_fitness_gate_min_resources, 5.0)
        self.assertEqual(runner_args.newborn_epsilon, 0.2)

    def test_newborn_epsilon_is_the_same_for_every_arm(self):
        args = _build_parser().parse_args(["--newborn-epsilon", "0.2"])
        values = {_build_runner_args(args, arm, Path("/tmp/out")).newborn_epsilon for arm in ARM_PRESETS}
        self.assertEqual(values, {0.2})


class TestLowChurnFlag(unittest.TestCase):
    """Tests for the --low-churn ecology variant (Issue #963)."""

    def test_low_churn_flag_accepted(self):
        args = _build_parser().parse_args(["--low-churn"])
        self.assertTrue(args.low_churn)

    def test_low_churn_default_is_false(self):
        args = _build_parser().parse_args([])
        self.assertFalse(args.low_churn)

    def test_low_churn_sets_max_population_to_population(self):
        """With --low-churn, runner_args.max_population = population (no growth)."""
        args = _build_parser().parse_args(
            ["--population", "16", "--low-churn"]
        )
        runner_args = _build_runner_args(args, "baldwinian", Path("/tmp/out"))
        self.assertEqual(runner_args.max_population, 16)
        self.assertEqual(runner_args.population, 16)

    def test_low_churn_no_population_does_not_override_max_population(self):
        """--low-churn is ignored when --population is not set."""
        args = _build_parser().parse_args(["--low-churn"])
        runner_args = _build_runner_args(args, "baldwinian", Path("/tmp/out"))
        # population is None => max_population remains None (not overridden).
        self.assertIsNone(runner_args.population)
        self.assertIsNone(runner_args.max_population)

    def test_low_churn_overrides_explicit_max_population(self):
        """--low-churn takes precedence over --max-population when population is set."""
        args = _build_parser().parse_args(
            ["--population", "12", "--max-population", "64", "--low-churn"]
        )
        runner_args = _build_runner_args(args, "baldwinian", Path("/tmp/out"))
        self.assertEqual(runner_args.max_population, 12)

    def test_saturated_default_preserves_explicit_max_population(self):
        """Without --low-churn, an explicit --max-population is forwarded unchanged."""
        args = _build_parser().parse_args(
            ["--population", "8", "--max-population", "32"]
        )
        runner_args = _build_runner_args(args, "baldwinian", Path("/tmp/out"))
        self.assertEqual(runner_args.max_population, 32)

    def test_low_churn_dry_run_reports_population_as_cap(self):
        args = _build_parser().parse_args(["--population", "16", "--low-churn"])
        stdout = StringIO()
        with redirect_stdout(stdout):
            _print_dry_run(args, Path("/tmp/out"))
        output = stdout.getvalue()
        self.assertIn("population : 16 independent-only", output)
        self.assertIn("max 16", output)
        self.assertIn("ecology=low-churn (max = start)", output)


if __name__ == "__main__":
    unittest.main()
