"""Unit tests for Holm and Benjamini–Hochberg corrections."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.multitest import multipletests

from farm.stats import bh_adjust, bh_reject, holm_adjust

pytestmark = pytest.mark.unit

PVALUES = [0.01, 0.04, 0.03, 0.005, 0.20, 0.50]
TIED = [0.02, 0.02, 0.04, 0.20]


def test_holm_matches_statsmodels() -> None:
    expected = multipletests(PVALUES, method="holm")[1]
    assert holm_adjust(PVALUES) == pytest.approx(expected.tolist())
    assert holm_adjust(TIED) == pytest.approx(multipletests(TIED, method="holm")[1].tolist())


def test_bh_matches_statsmodels_and_scipy() -> None:
    expected = multipletests(PVALUES, method="fdr_bh")[1]
    assert bh_adjust(PVALUES) == pytest.approx(expected.tolist())
    if hasattr(stats, "false_discovery_control"):
        assert bh_adjust(PVALUES) == pytest.approx(stats.false_discovery_control(PVALUES, method="bh").tolist())
    rejected, *_ = multipletests(PVALUES, method="fdr_bh", alpha=0.05)
    assert bh_reject(PVALUES, alpha=0.05).tolist() == rejected.tolist()


def test_corrections_preserve_nans_and_order() -> None:
    raw = [0.01, np.nan, 0.04, np.nan, 0.20]
    holm = holm_adjust(raw)
    bh = bh_adjust(raw)
    finite = [0.01, 0.04, 0.20]
    assert np.isnan(holm[1]) and np.isnan(holm[3])
    assert np.isnan(bh[1]) and np.isnan(bh[3])
    assert [holm[0], holm[2], holm[4]] == pytest.approx(holm_adjust(finite))
    assert [bh[0], bh[2], bh[4]] == pytest.approx(bh_adjust(finite))
    mask = bh_reject(raw, alpha=0.05)
    assert mask.tolist() == [True, False, False, False, False]


def test_empty_and_all_nan() -> None:
    assert holm_adjust([]) == []
    assert bh_adjust([]) == []
    assert bh_reject([]).size == 0
    assert all(np.isnan(v) for v in holm_adjust([np.nan, np.nan]))
