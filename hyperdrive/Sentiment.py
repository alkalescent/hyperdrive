"""Analysis of attention and text."""

import numpy as np
import pandas as pd


class Analyst:
    """Measures of attention and text, for research on any company or coin."""

    def get_abnormal_attention(self, counts: pd.Series, window: int = 28) -> pd.Series:
        """Compare each day's count with the days before it.

        The result is the log of the count over the median of the window, each
        raised by one so that a count of zero has a value: 0 is an ordinary day,
        and 0.7 is about twice the usual count. The median keeps one busy day from
        hiding the next one. The window ends the day before, so a later count never
        changes an earlier result.

        Args:
            counts: Daily counts from old to new, such as page views or volume.
            window: Rows to compare with (default: 28, in which a series of every
                calendar day has each weekday four times).

        Returns:
            Series with the index of the counts. It is NaN where the window is not
            full or misses a count.

        Raises:
            ValueError: If the index is not in rising order, or a count is negative.
        """
        if not counts.index.is_monotonic_increasing:
            raise ValueError("The counts need an index that rises from old to new.")
        if (counts < 0).any():
            raise ValueError("A count cannot be negative.")
        usual = counts.shift(1).rolling(window).median()
        return np.log1p(counts) - np.log1p(usual)
