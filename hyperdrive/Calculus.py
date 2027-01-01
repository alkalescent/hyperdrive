"""Mathematical and geometric calculation utilities."""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


class Calculator:
    """Mathematical utility class for various calculations.

    Provides methods for statistics, derivatives, and centroids.
    """

    def avg(self, xs: Sequence[float] | np.ndarray) -> float:
        """Calculate the mean of a collection of numbers.

        Args:
            xs: Collection of numbers.

        Returns:
            The arithmetic mean.
        """
        return np.mean(xs)

    def find_centroid(self, points: np.ndarray, method: str = "mean") -> list[float]:
        """Find the centroid of a set of points.

        Args:
            points: Array of points with shape (n_points, n_dimensions).
            method: 'mean' for average, 'extrema' for midpoint of bounds.

        Returns:
            List of coordinates for the centroid.
        """
        components = points.T
        if method != "mean":
            components = [[min(component), max(component)] for component in components]
        return [self.avg(component) for component in components]

    def delta(self, series: pd.Series, window: int = 1) -> pd.Series:
        """Calculate percentage change over a rolling window.

        Args:
            series: Input time series.
            window: Lag period for comparison.

        Returns:
            Series of percentage changes.
        """
        return series / series.shift(window) - 1

    def roll(self, series: pd.Series, window: int) -> pd.Series:
        """Calculate rolling mean of a series.

        Args:
            series: Input time series.
            window: Rolling window size.

        Returns:
            Rolling mean series.
        """
        return series.rolling(window).mean()

    def smooth(self, series: pd.Series, window: int, order: int) -> np.ndarray:
        """Smooth a series using Savitzky-Golay filter.

        A point comes back NaN when its window holds a NaN or infinite value,
        and so does each end of the series when the window fitted to that end
        holds one. scipy 1.17 raises on such an end window, where scipy 1.16
        returned NaN, so the filter runs with those values zeroed and the
        points they reach are set back to NaN.

        Args:
            series: Input time series.
            window: Filter window size (will be adjusted to odd number).
            order: Polynomial order for fitting.

        Returns:
            Smoothed array.
        """
        length = window + 1 if window % 2 == 0 else window + 2
        values = np.asarray(series, dtype=np.float64)
        missing = ~np.isfinite(values)
        smoothed = savgol_filter(np.where(missing, 0.0, values), length, order)
        reached = np.convolve(missing, np.ones(length), mode="same") > 0
        half = length // 2
        reached[:half] |= missing[:length].any()
        reached[len(values) - half :] |= missing[len(values) - length :].any()
        smoothed[reached] = np.nan
        return smoothed

    def get_difference(self, old: set[Any], new: set[Any]) -> tuple[set[Any], set[Any]]:
        """Find elements removed and added between two sets.

        Args:
            old: Original set.
            new: New set.

        Returns:
            Tuple of (removed elements, added elements).
        """
        minus = old.difference(new)
        plus = new.difference(old)
        return minus, plus

    def derive(
        self, y: np.ndarray | pd.Series, x: np.ndarray | pd.Series | None = None
    ) -> np.ndarray:
        """Compute the numerical derivative of y with respect to x.

        Args:
            y: Dependent variable array.
            x: Independent variable array. Defaults to [0, 1] for unit spacing.

        Returns:
            Array of derivative values.
        """
        if isinstance(x, pd.Series):
            x_values = x.to_numpy()
        elif isinstance(x, np.ndarray):
            x_values = x
        else:
            x_values = np.array([0, 1])
        x_values = x_values.astype("float64")
        x_delta = x_values[1] - x_values[0]
        return np.gradient(y, x_delta)

    def cv(self, x: pd.Series | np.ndarray, ddof: int = 0) -> float | np.ndarray:
        """Calculate coefficient of variation.

        Args:
            x: Input data (Series or 2D array).
            ddof: Delta degrees of freedom for std calculation.

        Returns:
            Coefficient of variation (std/mean).
        """
        if isinstance(x, pd.Series):
            axis = 0
        else:
            axis = 1
        return x.std(axis=axis, ddof=ddof) / x.mean(axis=axis)

    def fib(self, n: int) -> list[int]:
        """Generate Fibonacci sequence up to n terms.

        Args:
            n: Number of terms to generate.

        Returns:
            List of Fibonacci numbers.
        """
        if n <= 1:
            return [0]
        elif n == 2:
            return [0, 1]
        else:
            lst = self.fib(n - 1)
            return self.fib(n - 1) + [lst[-1] + lst[-2]]

    # TODO: four Platonic solids remain unimplemented: tetrahedron, cube,
    # dodecahedron, and icosahedron.
