"""Analysis of attention and text."""

from collections.abc import Iterable
from datetime import time
from typing import Any

import numpy as np
import pandas as pd

from . import Constants as C

TONES = {"positive": 1, "neutral": 0, "negative": -1}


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

    def get_daily_scores(
        self,
        articles: pd.DataFrame,
        days: Iterable[Any] | None = None,
        close: str = "16:00",
    ) -> pd.DataFrame:
        """Average the sentiment of each day's articles, as known at its close.

        An article counts for the first day whose close comes after its publication.
        The score of a day is thus complete at its close, and no later article
        changes it.

        Args:
            articles: Articles with [SYMBOL, TIME, ARTICLE, SENTIMENT] columns, as
                from Polygon.get_news. TIME is in UTC.
            days: Trading days, such as the TIME column of daily prices (default:
                every calendar day). News of a weekend then counts for Monday.
            close: Time of day in New York. An earlier one, such as "13:00", leaves
                room for short trading days and for news that a provider lists late.

        Returns:
            DataFrame with [SYMBOL, TIME, SCORE, COUNT] columns. SCORE goes from -1
            (all negative) to 1 (all positive), over the COUNT articles that have a
            sentiment. A day without one has no row.
        """
        df = articles.drop_duplicates([C.SYMBOL, C.ARTICLE])
        df = df.assign(**{C.SCORE: df[C.SENTIMENT].map(TONES)}).dropna(subset=[C.SCORE])
        published = pd.to_datetime(df[C.TIME], utc=True).dt.tz_convert(C.TZ)
        late = published.dt.time >= time.fromisoformat(close)
        day = published.dt.tz_localize(None).dt.normalize()
        day += pd.to_timedelta(late.astype(int), unit="D")
        if days is not None:
            # Past the last trading day there is no close to count for yet
            calendar = np.unique(pd.to_datetime(list(days)).values).astype("M8[D]")
            place = np.searchsorted(calendar, day.to_numpy())
            closes = np.append(calendar, np.datetime64("NaT"))[place]
            day = pd.Series(closes, index=df.index).astype("datetime64[ns]")
        scores = df.assign(**{C.TIME: day}).groupby([C.SYMBOL, C.TIME])[C.SCORE]
        columns = {"mean": C.SCORE, "count": C.COUNT}
        return scores.agg(["mean", "count"]).rename(columns=columns).reset_index()
