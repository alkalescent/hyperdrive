"""Analysis of attention and text."""

import re
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from datetime import time
from math import sqrt
from typing import Any

import numpy as np
import pandas as pd

from . import Constants as C

TONES = {"positive": 1, "neutral": 0, "negative": -1}
WORD = re.compile(r"[a-z]+")

# A text model: it takes a list of passages and returns one score for each, from -1
# (negative) to 1 (positive).
Scorer = Callable[[list[str]], Sequence[float]]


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
                from Polygon.get_news. TIME is in UTC. A SCORE column, as from
                NewsModel.score_articles, takes the place of SENTIMENT. With an
                UPDATED column, as from AlpacaData.get_news, an article counts from
                the time of its text, and only its first version counts.
            days: Trading days, such as the TIME column of daily prices (default:
                every calendar day). News of a weekend then counts for Monday.
            close: Time of day in New York. An earlier one, such as "13:00", leaves
                room for short trading days and for news that a provider lists late.

        Returns:
            DataFrame with [SYMBOL, TIME, SCORE, COUNT] columns. SCORE goes from -1
            (all negative) to 1 (all positive), over the COUNT articles that have a
            sentiment. A day without one has no row.
        """
        known = articles[C.TIME]
        if C.UPDATED in articles:
            known = articles[[C.TIME, C.UPDATED]].max(axis=1)
        df = articles.assign(**{C.TIME: known}).sort_values(C.TIME, kind="stable")
        df = df.drop_duplicates([C.SYMBOL, C.ARTICLE])
        if C.SCORE not in df:
            df = df.assign(**{C.SCORE: df[C.SENTIMENT].map(TONES)})
        df = df.dropna(subset=[C.SCORE])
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

    def get_score_table(
        self,
        articles: pd.DataFrame,
        revision: str,
        days: Iterable[Any] | None = None,
        close: str = "16:00",
    ) -> pd.DataFrame:
        """Get daily scores that can be kept without the articles behind them.

        Some providers want their articles deleted when a plan ends. Store this table
        in a file of its own: it holds no title, text, link, or article number.

        Args:
            articles: Articles as for get_daily_scores.
            revision: What gave the scores, such as NewsModel.revision. Scores of
                two revisions do not compare.
            days: Trading days (default: every calendar day).
            close: Time of day in New York.

        Returns:
            DataFrame with [TIME, SYMBOL, SCORE, COUNT, REVISION] columns only.

        Raises:
            ValueError: If the revision is empty.
        """
        if not revision:
            raise ValueError("The scores need the revision of their model.")
        scores = self.get_daily_scores(articles, days, close)
        columns = pd.Index([C.TIME, C.SYMBOL, C.SCORE, C.COUNT, C.REVISION])
        return scores.assign(**{C.REVISION: revision})[columns]

    def get_similarity(self, old: str, new: str) -> tuple[float, float]:
        """Compare the words of two texts, without numbers, case, or order.

        Args:
            old: First text.
            new: Second text.

        Returns:
            The cosine of the two word counts, and the Jaccard index: the share of
            all the different words that is in both texts. Each goes from 0 (no word
            in common) to 1, and is NaN if a text has no words.
        """
        before, after = (Counter(WORD.findall(text.lower())) for text in (old, new))
        if not before or not after:
            return np.nan, np.nan
        shared = before.keys() & after.keys()
        product = sum(before[word] * after[word] for word in shared)
        squares = [sum(n * n for n in words.values()) for words in (before, after)]
        cosine = product / sqrt(squares[0] * squares[1])
        return cosine, len(shared) / len(before.keys() | after.keys())

    def compare_filings(
        self, filings: pd.DataFrame, column: str = C.TEXT
    ) -> pd.DataFrame:
        """Compare each filing with the same company's previous one of its form.

        Args:
            filings: Filings with [TIME, CIK, FORM, PERIOD] columns and their text,
                as from Edgar.get_filing_texts, of any number of companies.
            column: Column of the text, such as RISKS or MDA (default: TEXT).

        Returns:
            The filings from old to new with the columns COSINE and JACCARD. They
            are NaN for the first filing, and where either filing lacks the text.
        """
        df = filings.sort_values([C.TIME, C.PERIOD], ignore_index=True)
        texts = df[column].fillna("")
        previous = texts.groupby([df[C.CIK], df[C.FORM]]).shift().fillna("")
        pairs = [
            self.get_similarity(old, new)
            for old, new in zip(previous, texts, strict=True)
        ]
        df[[C.COSINE, C.JACCARD]] = np.array(pairs, dtype=float).reshape(-1, 2)
        return df

    def get_text_score(self, text: str, scorer: Scorer, words: int = 200) -> float:
        """Score a text of any length with the caller's own text model.

        Many models read a few hundred words at most, so the model gets the text in
        passages. A model knows the time it was trained in: test a rule only on texts
        from after its training data ends.

        Args:
            text: Text to score, such as a part of a filing.
            scorer: Model that returns a score from -1 to 1 for each passage.
            words: Most words in a passage (default: 200).

        Returns:
            The mean score, in which each passage counts by its words, or NaN for an
            empty text.

        Raises:
            ValueError: If the model does not return one score for each passage.
        """
        split = text.split()
        if not split:
            return np.nan
        parts = [split[idx : idx + words] for idx in range(0, len(split), words)]
        scores = scorer([" ".join(part) for part in parts])
        if len(scores) != len(parts):
            raise ValueError(f"The model gave {len(scores)} scores for {len(parts)}.")
        return float(np.average(scores, weights=[len(part) for part in parts]))
