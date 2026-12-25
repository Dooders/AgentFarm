"""farm.stats public exports."""

from __future__ import annotations

import subprocess
import sys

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


def test_package_import_does_not_require_statsmodels() -> None:
    """Consensus reproduce CI installs a slim lock without statsmodels."""
    script = (
        "import sys\n"
        "sys.modules['statsmodels'] = None\n"
        "sys.modules['statsmodels.api'] = None\n"
        "from farm.stats import holm_adjust, one_sample_ttest, wilcoxon_signed_rank, cohens_dz\n"
        "import farm.experiments.consensus.contrasts as contrasts\n"
        "assert holm_adjust([0.01, 0.2])\n"
        "assert contrasts.holm_adjust is holm_adjust\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
