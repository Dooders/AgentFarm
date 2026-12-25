"""farm.stats public exports."""

from __future__ import annotations

import farm.stats as stats

EXPECTED = {
    "AutocorrCIResult",
    "BootstrapCIResult",
    "TTestResult",
    "WilcoxonResult",
    "autocorr_aware_ci",
    "bh_adjust",
    "bh_reject",
    "bootstrap_ci",
    "cliffs_delta",
    "cluster_bootstrap_ci",
    "cohens_d",
    "cohens_dz",
    "holm_adjust",
    "one_sample_ttest",
    "paired_ttest",
    "student_ttest",
    "welch_ttest",
    "wilcoxon_signed_rank",
}


def test_public_exports() -> None:
    assert set(stats.__all__) == EXPECTED
    for name in EXPECTED:
        assert hasattr(stats, name)
