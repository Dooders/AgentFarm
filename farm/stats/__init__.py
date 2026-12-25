"""Shared statistical helpers for experiments and analysis."""

from farm.stats.bootstrap import bootstrap_ci, cluster_bootstrap_ci
from farm.stats.corrections import bh_adjust, bh_reject, holm_adjust
from farm.stats.effect_sizes import cliffs_delta, cohens_d, cohens_dz
from farm.stats.hypothesis import one_sample_ttest, paired_ttest, student_ttest, welch_ttest, wilcoxon_signed_rank
from farm.stats.timeseries import autocorr_aware_ci
from farm.stats.types import AutocorrCIResult, BootstrapCIResult, TTestResult, WilcoxonResult

__all__ = [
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
]
