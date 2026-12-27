"""Tests for shared experiment-replication defaults and warnings."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from farm.runners.replication import (
    DEFAULT_EXPERIMENT_SEEDS,
    MIN_RECOMMENDED_REPLICATES,
    check_replication,
    low_replication_message,
)


def test_recommended_minimum_is_five():
    assert MIN_RECOMMENDED_REPLICATES == 5
    assert len(DEFAULT_EXPERIMENT_SEEDS) == MIN_RECOMMENDED_REPLICATES


def test_check_replication_returns_none_at_or_above_minimum():
    with patch("farm.runners.replication.logger") as mock_logger:
        assert check_replication(MIN_RECOMMENDED_REPLICATES) is None
        assert check_replication(MIN_RECOMMENDED_REPLICATES + 1) is None
    mock_logger.warning.assert_not_called()


def test_check_replication_warns_below_minimum():
    with patch("farm.runners.replication.logger") as mock_logger:
        warning = check_replication(1, unit="seeds")
    assert warning == low_replication_message(1, unit="seeds")
    mock_logger.warning.assert_called_once()
    assert mock_logger.warning.call_args.kwargs["count"] == 1
    assert mock_logger.warning.call_args.kwargs["min_recommended"] == 5


def test_check_replication_raises_when_required():
    with pytest.raises(ValueError, match="recommended minimum of 5"):
        check_replication(3, require_min_replicates=True)
