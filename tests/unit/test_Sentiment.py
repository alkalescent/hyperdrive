"""Tests for the Sentiment module."""

import numpy as np
import pandas as pd
import pytest

from hyperdrive import Constants as C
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


def get_articles(
    rows: list[tuple[str, str | None]], symbol: str = "AAPL"
) -> pd.DataFrame:
    """Build articles from their time in UTC and their sentiment."""
    times, tones = zip(*rows, strict=True)
    return pd.DataFrame(
        {
            C.SYMBOL: symbol,
            C.TIME: pd.to_datetime(list(times)),
            C.ARTICLE: [f"{symbol}-{time}-{idx}" for idx, time in enumerate(times)],
            C.SENTIMENT: tones,
        }
    )


def get_rows(scores: pd.DataFrame) -> list[tuple[str, str, float, int]]:
    """List the rows of daily scores with their day as text."""
    scores = scores.assign(**{C.TIME: scores[C.TIME].dt.strftime(C.DATE_FMT)})
    columns = [C.SYMBOL, C.TIME, C.SCORE, C.COUNT]
    return list(scores[columns].itertuples(index=False, name=None))


class TestDailyScores:
    """Tests for the daily score of news articles."""

    def test_an_article_after_the_close_counts_for_the_next_day(self) -> None:
        """Test the last second before the close in winter and in summer."""
        articles = get_articles(
            [
                ("2026-12-30 20:59:59", "positive"),  # 15:59:59 in New York
                ("2026-12-30 21:00:00", "negative"),
                ("2026-07-01 19:59:59", "positive"),
                ("2026-07-01 20:00:00", "negative"),
                ("2026-07-02 03:59:59", "neutral"),  # still July 1 in New York
            ]
        )
        assert get_rows(analyst.get_daily_scores(articles)) == [
            ("AAPL", "2026-07-01", 1.0, 1),
            ("AAPL", "2026-07-02", -0.5, 2),
            ("AAPL", "2026-12-30", 1.0, 1),
            ("AAPL", "2026-12-31", -1.0, 1),
        ]

    def test_later_articles_change_no_finished_day(self) -> None:
        """Test each day's score with, and without, the articles after its close."""
        rng = np.random.default_rng(0)
        minutes = np.sort(rng.integers(0, 30 * 24 * 60, 400))
        times = pd.Timestamp("2026-10-20") + pd.to_timedelta(minutes, unit="min")
        tones = rng.choice(["positive", "neutral", "negative"], len(times))
        articles = get_articles(list(zip(times.astype(str), tones, strict=True)))
        days = pd.bdate_range("2026-10-19", "2026-11-20")
        scores = analyst.get_daily_scores(articles, days)
        assert scores[C.COUNT].sum() == 400

        for day in scores[C.TIME]:
            close = (day + pd.Timedelta(hours=16)).tz_localize(C.TZ).tz_convert("UTC")
            known = articles[articles[C.TIME] < close.tz_localize(None)]
            then = analyst.get_daily_scores(known, days)
            pd.testing.assert_frame_equal(then, scores[scores[C.TIME] <= day])

    def test_trading_days(self) -> None:
        """Test a weekend's news counts for Monday, and the newest for no day yet."""
        articles = get_articles(
            [
                ("2026-12-18 22:00", "positive"),  # Friday after the close
                ("2026-12-20 12:00", "negative"),
                ("2026-12-21 15:00", "positive"),
                ("2026-12-21 22:00", "negative"),
            ]
        )
        days = ["2026-12-21", "2026-12-18"]
        scores = analyst.get_daily_scores(articles, days)
        assert get_rows(scores) == [("AAPL", "2026-12-21", pytest.approx(1 / 3), 3)]
        assert scores[C.TIME].dtype == "datetime64[ns]"

    def test_an_earlier_close(self) -> None:
        """Test the time of day that ends a day can be chosen."""
        articles = get_articles([("2026-12-24 18:30", "positive")])
        scores = analyst.get_daily_scores(articles, close="13:00")
        assert get_rows(scores) == [("AAPL", "2026-12-25", 1.0, 1)]

    def test_symbols_repeats_and_articles_without_sentiment(self) -> None:
        """Test each symbol has its own score, and each article counts once."""
        apple = get_articles(
            [("2026-12-30 15:00", "positive"), ("2026-12-30 16:00", None)]
        )
        other = get_articles([("2026-12-30 15:00", "negative")], symbol="MSFT")
        scores = analyst.get_daily_scores(pd.concat([apple, other, apple]))
        assert get_rows(scores) == [
            ("AAPL", "2026-12-30", 1.0, 1),
            ("MSFT", "2026-12-30", -1.0, 1),
        ]

    def test_no_articles(self) -> None:
        """Test an empty frame gives no scores."""
        articles = get_articles([("2024-01-02 15:00", None)])
        columns = [C.SYMBOL, C.TIME, C.SCORE, C.COUNT]
        for days in (None, ["2024-01-02"]):
            scores = analyst.get_daily_scores(articles, days)
            assert scores.empty
            assert list(scores.columns) == columns
