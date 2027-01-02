"""Tests for the prices, dividends, and splits from Polygon."""

from collections.abc import Generator
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pandas as pd
import pytest
from market_samples import polygon_bar
from massive.rest.models import TickerNews

from hyperdrive import Constants as C
from hyperdrive.Sentiment import Analyst


class TestPolygon:
    """Unit tests for Polygon class."""

    def test_init(self, polygon: Any) -> None:
        """Test Polygon initialization."""
        assert hasattr(polygon, "client")
        assert hasattr(polygon, "provider")

    def test_get_dividends(self, polygon: Any, mock_polygon_client: MagicMock) -> None:
        """Test getting dividend data from Polygon."""
        df = polygon.get_dividends(symbol="AAPL", timeframe="5y")
        assert {C.EX, C.PAY, C.DEC, C.DIV}.issubset(df.columns)
        mock_polygon_client.list_dividends.assert_called()

    def test_get_splits(self, polygon: Any, mock_polygon_client: MagicMock) -> None:
        """Test getting splits data from Polygon."""
        df = polygon.get_splits(symbol="AAPL")
        assert {C.EX, C.RATIO}.issubset(df.columns)
        mock_polygon_client.list_splits.assert_called()

    @pytest.mark.parametrize(
        ("symbol", "utc_times", "dates"),
        [
            # midnight in New York, on each side of the March clock change
            (
                "AAPL",
                ["2024-03-08 05:00", "2024-03-11 04:00"],
                ["2024-03-08", "2024-03-11"],
            ),
            # 21:00 the evening before, for a Monday in winter and a day in summer
            (
                "AAPL",
                ["2026-12-07 02:00", "2027-07-07 01:00"],
                ["2026-12-07", "2027-07-07"],
            ),
            # 08:00 in New York, when over-the-counter trading starts
            ("BYDDY", ["2026-12-07 13:00"], ["2026-12-07"]),
            ("X%3ABTCUSD", ["2024-03-10 00:00"], ["2024-03-10"]),
        ],
        ids=["stock", "stock from the evening", "over the counter", "crypto"],
    )
    def test_get_ohlc(
        self,
        polygon: Any,
        mock_polygon_client: MagicMock,
        symbol: str,
        utc_times: list[str],
        dates: list[str],
    ) -> None:
        """Test stock bars are dated in New York and crypto bars in UTC."""
        polygon.traveller.convert_dates = lambda timeframe: ("2024-01-01", "2027-12-31")
        mock_polygon_client.get_aggs.return_value = [
            polygon_bar(utc_time) for utc_time in utc_times
        ]
        df = polygon.get_ohlc(symbol=symbol, timeframe="1m")
        assert df[C.TIME].tolist() == [pd.Timestamp(date) for date in dates]

    def test_log_api_call_time(self, polygon: Any) -> None:
        """Test API call time logging."""
        if hasattr(polygon, "last_api_call_time"):
            delattr(polygon, "last_api_call_time")
        polygon.log_api_call_time()
        assert hasattr(polygon, "last_api_call_time")


class TestPolygonNews:
    """Unit tests for Polygon's news articles."""

    def test_get_news(self, polygon: Any, mock_polygon_client: MagicMock) -> None:
        """Test an article gets the sentiment of the requested stock only."""
        insights = [
            {"ticker": "MSFT", "sentiment": "negative", "sentiment_reasoning": "Lost."},
            {"ticker": "AAPL", "sentiment": "positive", "sentiment_reasoning": "Won."},
        ]
        replies = [
            {"id": "a", "published_utc": "2024-07-01T12:00:00Z", "title": "Early"},
            {
                "id": "b",
                "published_utc": "2026-12-30T20:30:00Z",
                "title": "Case closed",
                "description": "A court decided.",
                "article_url": "https://news.example/b",
                "publisher": {"name": "Example News"},
                "insights": insights,
            },
            {
                "id": "c",
                "published_utc": "2026-12-31T01:00:00Z",
                "insights": [insights[0]],
            },
        ]
        mock_polygon_client.list_ticker_news.return_value = map(
            TickerNews.from_dict, replies
        )
        polygon.traveller.convert_dates = lambda timeframe: ("2024-01-01", "2026-12-31")

        df = polygon.get_news(symbol="AAPL", timeframe="3y")

        mock_polygon_client.list_ticker_news.assert_called_once_with(
            "AAPL",
            published_utc_gte="2024-01-01",
            published_utc_lt=None,
            order="asc",
            sort="published_utc",
            limit=C.POLY_MAX_LIMIT,
        )
        assert df[C.ARTICLE].tolist() == ["a", "b", "c"]
        assert df[C.SENTIMENT].tolist() == [None, "positive", None]
        assert df.iloc[1].to_dict() == {
            C.SYMBOL: "AAPL",
            C.TIME: pd.Timestamp("2026-12-30 20:30"),
            C.ARTICLE: "b",
            C.PUBLISHER: "Example News",
            C.TITLE: "Case closed",
            C.SUMMARY: "A court decided.",
            C.LINK: "https://news.example/b",
            C.SENTIMENT: "positive",
            C.REASON: "Won.",
        }
        scores = Analyst().get_daily_scores(df)
        assert scores[[C.SCORE, C.COUNT]].to_numpy().tolist() == [[1, 1]]

    def test_get_news_without_articles(
        self, polygon: Any, mock_polygon_client: MagicMock
    ) -> None:
        """Test a stock without news gives an empty frame with every column."""
        mock_polygon_client.list_ticker_news.return_value = iter([])
        df = polygon.get_news(symbol="AAPL", timeframe="1d")
        assert df.empty
        assert {C.SYMBOL, C.TIME, C.ARTICLE, C.SENTIMENT}.issubset(df.columns)

    def test_get_news_keeps_the_rate_limit(
        self, polygon: Any, mock_polygon_client: MagicMock, monkeypatch: Any
    ) -> None:
        """Test a second request waits for its turn, also after a failed one."""
        waits: list[float] = []
        monkeypatch.setattr("hyperdrive.DataSource.time", lambda: 1000.0)
        monkeypatch.setattr("hyperdrive.DataSource.sleep", waits.append)
        mock_polygon_client.list_ticker_news.side_effect = [ValueError, iter([])]
        with pytest.raises(ValueError):
            polygon.get_news(symbol="AAPL", retries=1)
        assert waits == []
        polygon.get_news(symbol="AAPL", retries=1)
        assert waits == [C.POLY_FREE_DELAY]

    def test_get_market_news(
        self, polygon: Any, mock_polygon_client: MagicMock
    ) -> None:
        """Test one pass over a day gives each article's symbols their own row."""
        insight = {"ticker": "BOLT", "sentiment": "negative"}
        replies = [
            {"id": "a", "published_utc": "2026-12-30T00:00:00Z", "tickers": ["ACME"]},
            {
                "id": "b",
                "published_utc": "2026-12-30T23:59:59Z",
                "tickers": ["ACME", "BOLT"],
                "insights": [insight, {"ticker": "CORT", "sentiment": "neutral"}],
            },
            {"id": "c", "published_utc": "2026-12-30T23:59:59Z"},
        ]
        mock_polygon_client.list_ticker_news.return_value = map(
            TickerNews.from_dict, replies
        )

        df = polygon.get_market_news("2026-12-30")

        mock_polygon_client.list_ticker_news.assert_called_once_with(
            None,
            published_utc_gte="2026-12-30",
            published_utc_lt="2026-12-31",
            order="asc",
            sort="published_utc",
            limit=C.POLY_MAX_LIMIT,
        )
        columns = [C.ARTICLE, C.SYMBOL, C.SENTIMENT]
        assert df[columns].to_numpy().tolist() == [
            ["a", "ACME", None],
            ["b", "ACME", None],
            ["b", "BOLT", "negative"],
            ["b", "CORT", "neutral"],
            ["c", None, None],
        ]

    @pytest.mark.parametrize(("free", "first"), [(True, "2025-01-01"), (False, None)])
    def test_the_free_plan_starts_two_years_ago(
        self, polygon: Any, free: bool, first: str | None
    ) -> None:
        """Test a day before the plan's history is not asked for."""
        polygon.free = free
        polygon.traveller.convert_dates = lambda timeframe: {
            "2y": ("2025-01-01", "2026-12-31")
        }[timeframe]
        days = polygon.get_news_days("2024-07-02")
        assert days[0] == (first or "2024-07-02")
        assert days == sorted(set(days))


class TestPolygonIntraday:
    """Unit tests for Polygon intraday methods."""

    def test_paginate(self, polygon: Any) -> None:
        """Test pagination helper."""

        def gen() -> Any:
            yield 1
            yield 2
            yield 3

        result = polygon.paginate(gen(), lambda x: x * 2)
        assert result == [2, 4, 6]

    @pytest.mark.parametrize(
        ("free", "elapsed", "expected"),
        [(True, 3.0, [10.0]), (True, 100.0, []), (False, 0.0, [])],
        ids=["too soon", "long enough", "paid"],
    )
    def test_obey_free_limit(
        self,
        polygon: Any,
        monkeypatch: pytest.MonkeyPatch,
        free: bool,
        elapsed: float,
        expected: list[float],
    ) -> None:
        """Test the free tier waits out what is left of the delay."""
        waits: list[float] = []
        monkeypatch.setattr("hyperdrive.DataSource.time", lambda: 1000.0)
        monkeypatch.setattr("hyperdrive.DataSource.sleep", waits.append)
        polygon.free = free
        polygon.last_api_call_time = 1000.0 - elapsed

        polygon.obey_free_limit(13.0)

        assert waits == expected

    def test_get_intraday_skips_empty_day(self, polygon: Any) -> None:
        """Test one request serves every day, and a day without bars is skipped."""

        class Bar:
            def __init__(self, timestamp: int) -> None:
                self.open = self.high = self.low = self.close = 1.0
                self.volume = 10.0
                self.vwap = 1.0
                self.timestamp = timestamp
                self.transactions = 1

        dates = polygon.traveller.dates_in_range("3d")
        requested: list[tuple[str, str]] = []

        def get_aggs(*args: Any, from_: str, to: str, **kwargs: Any) -> list[Bar]:
            requested.append((from_, to))
            bar_times = [
                # 17:00 UTC falls on the same date in New York
                datetime.strptime(date, C.DATE_FMT).replace(hour=17, tzinfo=UTC)
                for date in (dates[0], dates[2])
            ]
            return [Bar(int(bar_time.timestamp() * 1000)) for bar_time in bar_times]

        polygon.client.get_aggs = get_aggs
        polygon.obey_free_limit = MagicMock()

        dfs = list(polygon.get_intraday(symbol="AAPL", timeframe="3d"))

        assert requested == [(dates[0], dates[2])]
        assert [df[C.TIME].dt.strftime(C.DATE_FMT).tolist() for df in dfs] == [
            [dates[0]],
            [dates[2]],
        ]

    def test_get_intraday_splits_a_long_timeframe(self, polygon: Any) -> None:
        """Test no request can pass the limit on bars, and no date is left out."""
        polygon.obey_free_limit = MagicMock()
        get_aggs = polygon.client.get_aggs
        get_aggs.return_value = []
        dates = polygon.traveller.dates_in_range("61d")

        assert list(polygon.get_intraday(symbol="X%3ABTCUSD", timeframe="61d")) == []

        requested = [
            (request.kwargs["from_"], request.kwargs["to"])
            for request in get_aggs.call_args_list
        ]
        assert requested == [
            (dates[0], dates[29]),
            (dates[30], dates[59]),
            (dates[60], dates[60]),
        ]
        assert C.POLY_MAX_AGGS_DAYS * 24 * 60 <= C.POLY_MAX_AGGS_LIMIT
        assert polygon.obey_free_limit.call_count == 3

    def test_get_intraday_retries_a_failed_request(
        self, polygon: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test dates are requested again, within the rate limit, after a failure."""
        monkeypatch.setattr("hyperdrive.DataSource.sleep", lambda delay: None)
        polygon.obey_free_limit = MagicMock()
        polygon.traveller.dates_in_range = lambda timeframe: [
            "2024-03-11",
            "2024-03-12",
        ]
        get_aggs = polygon.client.get_aggs
        get_aggs.side_effect = [ConnectionError("reset"), []]

        assert list(polygon.get_intraday(symbol="AAPL")) == []

        requested = [
            (request.kwargs["from_"], request.kwargs["to"])
            for request in get_aggs.call_args_list
        ]
        assert requested == [("2024-03-11", "2024-03-12")] * 2
        assert polygon.obey_free_limit.call_count == 2

    def test_get_intraday_raises_when_a_date_keeps_failing(
        self, polygon: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test an outage is not taken for a run of holidays."""
        monkeypatch.setattr("hyperdrive.DataSource.sleep", lambda delay: None)
        polygon.obey_free_limit = MagicMock()
        polygon.client.get_aggs.side_effect = ConnectionError("reset")

        with pytest.raises(ConnectionError):
            list(polygon.get_intraday(symbol="AAPL", timeframe="2d"))


class TestPolygonExtended:
    """Extended tests for Polygon class."""

    def test_get_intraday(self, polygon: Any, mock_polygon_client: MagicMock) -> None:
        """Test a day holds only that New York date's bars, renamed."""
        polygon.obey_free_limit = MagicMock()
        polygon.traveller.dates_in_range = lambda timeframe: ["2024-03-11"]
        mock_polygon_client.get_aggs.return_value = [
            polygon_bar("2024-03-11 13:30"),  # 09:30 in New York
            polygon_bar("2024-03-12 04:30"),  # 00:30 the next day
        ]

        [df] = polygon.get_intraday(symbol="AAPL", timeframe="1d")

        assert df.to_dict("records") == [
            {
                C.TIME: pd.Timestamp("2024-03-11 09:30"),
                C.OPEN: 100.0,
                C.HIGH: 105.0,
                C.LOW: 99.0,
                C.CLOSE: 103.0,
                C.VOL: 1000000,
                C.AVG: 102.0,
                C.TRADES: 500,
            }
        ]


@pytest.mark.parametrize("kind", ["dividends", "splits"])
def test_polygon_event_requests(polygon: Any, kind: str) -> None:
    """Request events by their effective date and keep the provider's values."""
    start = "2024-01-01"
    polygon.traveller.convert_dates = lambda timeframe: (start, "2024-12-31")
    if kind == "dividends":
        request = polygon.client.list_dividends
        request.return_value = iter(
            [
                SimpleNamespace(
                    ex_dividend_date="2024-01-02",
                    pay_date="2024-01-22",
                    declaration_date="2023-12-20",
                    cash_amount=0.75,
                )
            ]
        )
        date_arg = "ex_dividend_date"
        expected = {
            C.EX: "2024-01-02",
            C.PAY: "2024-01-22",
            C.DEC: "2023-12-20",
            C.DIV: 0.75,
        }
    else:
        request = polygon.client.list_splits
        request.return_value = iter(
            [SimpleNamespace(execution_date="2024-01-02", split_from=1, split_to=4)]
        )
        date_arg = "execution_date"
        expected = {C.EX: "2024-01-02", C.RATIO: 0.25}

    assert getattr(polygon, f"get_{kind}")(symbol="AAPL", retries=1).to_dict(
        "records"
    ) == [expected]
    request.assert_called_once_with(
        "AAPL",
        **{f"{date_arg}_gte": start},
        order="desc",
        sort=date_arg,
        limit=C.POLY_MAX_LIMIT,
    )


def test_polygon_spaces_pages(polygon: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Wait before crossing a free-tier page boundary and keep later events."""
    steps: list[int] = []
    monkeypatch.setattr(C, "POLY_MAX_LIMIT", 2)
    monkeypatch.setattr("hyperdrive.sources.Polygon.sleep", steps.append)
    polygon.free = True

    def pages() -> Generator[int, None, None]:
        for item in (1, 2, 3):
            steps.append(item)
            yield item

    assert polygon.paginate(pages(), lambda item: item) == [1, 2, 3]
    assert steps == [1, 2, C.POLY_FREE_DELAY, 3]


def test_polygon_daily_request(polygon: Any) -> None:
    """Use adjusted daily bars for the entire window and preserve VWAP and trades."""
    polygon.traveller.convert_dates = lambda timeframe: ("2024-03-08", "2024-03-11")
    polygon.client.get_aggs.return_value = [polygon_bar("2024-03-08 05:00")]
    polygon.save_ohlc(symbol="AAPL", timeframe="4d", retries=1)

    polygon.client.get_aggs.assert_called_once_with(
        "AAPL",
        1,
        "day",
        from_="2024-03-08",
        to="2024-03-11",
        adjusted=True,
        limit=C.POLY_MAX_AGGS_LIMIT,
    )
    _, rows = polygon.writer.save_csv.call_args.args
    assert rows[[C.CLOSE, C.AVG, C.TRADES]].values.tolist() == [[103, 102, 500]]


def test_polygon_leaves_out_the_unfinished_day(polygon: Any) -> None:
    """A bar that starts on the window's last evening is today's, and not finished."""
    polygon.traveller.convert_dates = lambda timeframe: ("2026-12-28", "2026-12-29")
    polygon.client.get_aggs.return_value = [
        polygon_bar("2026-12-29 02:00"),  # 21:00 on 12-28 starts the bar of 12-29.
        polygon_bar("2026-12-30 02:00"),  # 21:00 on 12-29 starts today's bar.
    ]

    df = polygon.get_ohlc(symbol="AAPL", timeframe="2d", retries=1)

    assert df[C.TIME].tolist() == [pd.Timestamp("2026-12-29")]


def test_intraday_uses_requested_date(polygon: Any) -> None:
    """Keep the early-close bar and discard a bar outside its New York date."""
    day = "2024-11-29"
    polygon.traveller.dates_in_range = lambda timeframe: [day]
    polygon.client.get_aggs.return_value = [
        polygon_bar("2024-11-29 17:55"),
        polygon_bar("2024-11-30 14:30"),
    ]
    polygon.save_intraday(symbol="AAPL", min=5, timeframe="1d", retries=1)

    polygon.client.get_aggs.assert_called_once_with(
        "AAPL",
        5,
        "minute",
        from_=day,
        to=day,
        adjusted=True,
        limit=C.POLY_MAX_AGGS_LIMIT,
    )
    filename = polygon.finder.get_intraday_path("AAPL", day)
    assert polygon.reader.update_df.call_args_list[0].args[0] == filename
    saved, rows = polygon.writer.update_csv.call_args.args
    assert saved == filename
    assert rows[C.TIME].tolist() == [pd.Timestamp(f"{day} 12:55")]
