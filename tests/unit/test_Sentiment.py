"""Tests for the Sentiment module."""

import numpy as np
import pandas as pd
import pytest

from hyperdrive.Sentiment import Analyst

analyst = Analyst()


class TestAbnormalAttention:
    """Tests for attention against the days before."""

    def test_known_answers(self) -> None:
        """Test a day at ten times the usual count, and one without views."""
        counts = pd.Series([99, 5000, 99, 999, 0])

        result = analyst.get_abnormal_attention(counts, window=3)

        # The windows are 99, 5000, 99 and then 5000, 99, 999.
        expected = [np.nan, np.nan, np.nan, np.log(1000 / 100), -np.log(1000)]
        np.testing.assert_allclose(result, expected)

    def test_later_counts_change_no_earlier_result(self) -> None:
        """Test every day's result with other, and with no, days after it."""
        rng = np.random.default_rng(0)
        days = pd.date_range("2026-01-01", periods=60)
        counts = pd.Series(rng.integers(0, 10_000, len(days)), index=days)
        result = analyst.get_abnormal_attention(counts, window=7)
        assert result.notna().sum() == 53

        for known in range(1, len(days)):
            changed = counts.copy()
            changed.iloc[known:] = rng.integers(0, 10_000, len(days) - known)
            for other in (changed, counts.iloc[:known]):
                again = analyst.get_abnormal_attention(other, window=7)
                pd.testing.assert_series_equal(again[:known], result[:known])

    def test_a_days_own_count_is_outside_its_window(self) -> None:
        """Test the usual count of a day does not move with the day itself."""
        before = [10, 20, 30]
        for count in (0, 7, 10**9):
            counts = pd.Series([*before, count])
            result = analyst.get_abnormal_attention(counts, window=3)
            assert result.iloc[-1] == pytest.approx(np.log((count + 1) / 21))

    def test_a_missing_count_leaves_its_windows_empty(self) -> None:
        """Test a gap gives no result until it has left the window."""
        counts = pd.Series([5, np.nan, 5, 5, 5])
        result = analyst.get_abnormal_attention(counts, window=2)
        assert result.isna().tolist() == [True, True, True, True, False]

    def test_counts_from_new_to_old_are_refused(self) -> None:
        """Test a reversed series raises, since its window would hold later days."""
        days = pd.date_range("2026-01-01", periods=5)
        counts = pd.Series(range(5), index=days)
        with pytest.raises(ValueError, match="old to new"):
            analyst.get_abnormal_attention(counts[::-1], window=2)

    def test_negative_counts_are_refused(self) -> None:
        """Test a series that holds no counts raises."""
        with pytest.raises(ValueError, match="negative"):
            analyst.get_abnormal_attention(pd.Series([3, -1, 4]), window=1)
