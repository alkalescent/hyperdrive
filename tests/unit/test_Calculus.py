"""Tests for the Calculus module."""

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from hyperdrive.Calculus import Calculator

calc = Calculator()


class TestCalculator:
    """Tests for the Calculator math utility class."""

    def test_avg(self) -> None:
        """Test calculating average of a list."""
        nums = [1, 2, 3, 4, 5]
        avg = calc.avg(nums)
        assert avg == 3

    def test_delta(self) -> None:
        """Test calculating percentage change."""
        series = pd.Series([50, 100, 25])
        shifted = calc.delta(series)
        expected = pd.Series([np.nan, 1, -0.75])
        assert shifted.equals(expected)

    def test_roll(self) -> None:
        """Test rolling average calculation."""
        series = pd.Series([1, 2, 3])
        rolled = calc.roll(series, 2)
        expected = pd.Series([np.nan, 1.5, 2.5])
        assert rolled.equals(expected)

    def test_smooth(self) -> None:
        """Test Savitzky-Golay smoothing filter."""
        series = pd.Series([0, 25, 50, 100, 50, 25, 0])
        smoothed = calc.smooth(series, 3, 2)
        expected = [-8, 36, 63, 79, 63, 36, -8]
        for idx, s in enumerate(smoothed):
            assert round(s) == expected[idx]

    def test_smooth_missing(self) -> None:
        """Test that points whose window reaches a NaN come back NaN."""
        values = np.arange(30, dtype=float) ** 1.5
        smoothed = calc.smooth(pd.Series(np.r_[np.nan, np.nan, values]), 4, 2)
        # the window of 5 reaches two points past the last leading NaN
        assert np.isnan(smoothed[:4]).all()
        assert np.allclose(smoothed[4:], savgol_filter(values, 5, 2)[2:])
        values[10] = np.nan
        smoothed = calc.smooth(pd.Series(values), 4, 2)
        assert np.flatnonzero(np.isnan(smoothed)).tolist() == [8, 9, 10, 11, 12]

    def test_derive(self) -> None:
        """Test numerical derivative calculation."""
        series = pd.Series(calc.fib(9))
        derived = calc.derive(series)
        expected = pd.Series([1, 0.5, 0.5, 1, 1.5, 2.5, 4, 6.5, 8])
        assert np.array_equal(derived, expected)

    def test_cv(self) -> None:
        """Test coefficient of variation calculation."""
        series = pd.Series([2, 4, 6])
        cvd = calc.cv(x=series, ddof=1)
        expected = 0.5
        assert cvd == expected

    def test_fib(self) -> None:
        """Test Fibonacci sequence generation."""
        assert calc.fib(9) == [0, 1, 1, 2, 3, 5, 8, 13, 21]

    def test_derive_with_series_x(self) -> None:
        """Test derive with pd.Series for x (line 41)."""
        y = np.array([0, 1, 4, 9, 16])  # x^2
        x = pd.Series([0, 1, 2, 3, 4])
        derived = calc.derive(y, x)
        # Derivative of x^2 is 2x
        assert len(derived) == 5

    def test_cv_numpy_array(self) -> None:
        """Test cv with 2D numpy array (line 50)."""
        arr = np.array([[2, 4, 6], [1, 2, 3]])
        cvd = calc.cv(x=arr, ddof=0)
        assert isinstance(cvd, np.ndarray)
        assert len(cvd) == 2  # One cv per row

    def test_fib_edge_cases(self) -> None:
        """Test fib with edge cases (lines 54-56)."""
        assert calc.fib(0) == [0]  # n < 1
        assert calc.fib(1) == [0]  # n <= 1
        assert calc.fib(2) == [0, 1]  # n == 2

    def test_find_centroid_mean(self) -> None:
        """The default centroid is the mean of every coordinate."""
        points = np.array([[0, 0, 0], [2, 4, 6], [1, 2, 3], [5, 2, 3]])
        assert calc.find_centroid(points) == [2, 2, 3]
        assert calc.find_centroid(points, method="extrema") == [2.5, 2, 3]

    def test_find_centroid_minmax(self) -> None:
        """Test find_centroid with method != mean (line 18)."""
        points = np.array([[0, 0, 0], [2, 4, 6], [1, 2, 3]])
        centroid = calc.find_centroid(points, method="minmax")
        # Should use min/max instead of mean
        assert len(centroid) == 3

    def test_get_difference(self) -> None:
        """Test get_difference between sets."""
        old = {"a", "b", "c"}
        new = {"b", "c", "d"}
        minus, plus = calc.get_difference(old, new)
        assert minus == {"a"}
        assert plus == {"d"}
