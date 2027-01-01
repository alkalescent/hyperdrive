"""Tests for the prices from Alpaca."""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlsplit

import pandas as pd
import pytest
import responses
from market_samples import SAMPLE_OHLC

from hyperdrive import Constants as C


class TestAlpacaData:
    """Unit tests for AlpacaData class."""

    def test_init(self, alpaca_data: Any) -> None:
        """Test AlpacaData initialization."""
        assert hasattr(alpaca_data, "base")
        assert hasattr(alpaca_data, "token")
        assert hasattr(alpaca_data, "secret")
        assert hasattr(alpaca_data, "provider")


class TestAlpacaDataOHLC:
    """Unit tests for AlpacaData OHLC methods."""

    @staticmethod
    def alpaca_bars(next_page_token: str | None = None) -> dict[str, Any]:
        """Build a single-page Alpaca stock response."""
        return {
            "bars": {
                "AAPL": [
                    {
                        "t": "2024-01-02T05:00:00Z",
                        "o": 100.0,
                        "h": 105.0,
                        "l": 99.0,
                        "c": 103.0,
                        "v": 1000000,
                        "vw": 102.0,
                        "n": 1000,
                    }
                ]
            },
            "next_page_token": next_page_token,
        }

    def test_get_ohlc(
        self, alpaca_data: Any, mock_alpaca_api: responses.RequestsMock
    ) -> None:
        """Test stock bars come back renamed and dated in New York."""
        mock_alpaca_api.add(
            responses.GET,
            "https://data.alpaca.markets/v2/stocks/bars",
            json=self.alpaca_bars(),
        )
        df = alpaca_data.get_ohlc(symbol="AAPL", timeframe="1m")
        assert df.to_dict("records") == [
            {
                C.TIME: pd.Timestamp("2024-01-02"),
                C.OPEN: 100.0,
                C.HIGH: 105.0,
                C.LOW: 99.0,
                C.CLOSE: 103.0,
                C.VOL: 1000000,
                C.AVG: 102.0,
                C.TRADES: 1000,
            }
        ]

    def test_get_ohlc_uses_request_timeout(
        self, alpaca_data: Any, mock_file_ops: dict[str, MagicMock]
    ) -> None:
        """Bound Alpaca requests so a stalled connection cannot hang a worker."""
        response = MagicMock(ok=True)
        response.json.return_value = self.alpaca_bars()

        with patch(
            "hyperdrive.sources.AlpacaData.requests.get", return_value=response
        ) as get:
            alpaca_data.get_ohlc(symbol="AAPL", timeframe="1m", retries=1)

        assert get.call_args.kwargs["timeout"] == C.API_TIMEOUT

    def test_get_ohlc_rejects_repeated_page_token(
        self, alpaca_data: Any, mock_file_ops: dict[str, MagicMock]
    ) -> None:
        """Stop pagination if Alpaca returns the same continuation token twice."""
        first = MagicMock(ok=True)
        first.json.return_value = self.alpaca_bars("repeated-token")
        second = MagicMock(ok=True)
        second.json.return_value = self.alpaca_bars("repeated-token")

        with (
            patch(
                "hyperdrive.sources.AlpacaData.requests.get",
                side_effect=[first, second],
            ) as get,
            pytest.raises(ValueError, match="repeated page token"),
        ):
            alpaca_data.get_ohlc(symbol="AAPL", timeframe="1m", retries=1)

        assert get.call_count == 2


class TestAlpacaDataExtended:
    """Extended tests for AlpacaData class."""

    def test_init_with_paper(self, mock_env_vars: None) -> None:
        """Test AlpacaData initialization with paper mode."""
        from hyperdrive.DataSource import AlpacaData

        alpaca = AlpacaData(paper=True)
        # Should initialize without provider attribute error
        assert hasattr(alpaca, "base")
        assert hasattr(alpaca, "token")

    def test_log_api_call_time(self, alpaca_data: Any) -> None:
        """Test logging API call time."""
        from time import time

        before = time()
        alpaca_data.log_api_call_time()
        assert alpaca_data.last_api_call_time >= before


class TestAlpacaDataCryptoOHLC:
    """Tests for AlpacaData crypto symbol conversion in OHLC methods."""

    def test_get_ohlc_crypto_uses_polygon_symbol_for_storage(
        self,
        alpaca_data: Any,
        mock_alpaca_api: responses.RequestsMock,
        mock_file_ops: dict[str, MagicMock],
    ) -> None:
        """Test that get_ohlc converts crypto symbols for standardize_ohlc."""
        # Mock the crypto bars endpoint
        mock_alpaca_api.add(
            responses.GET,
            "https://data.alpaca.markets/v1beta3/crypto/us/bars",
            json={
                "bars": {
                    "BTC/USD": [
                        {
                            "t": "2024-01-01T00:00:00Z",
                            "o": 42000.0,
                            "h": 43000.0,
                            "l": 41000.0,
                            "c": 42500.0,
                            "v": 100,
                            "vw": 42200.0,
                            "n": 50,
                        }
                    ]
                },
                "next_page_token": None,
            },
        )
        mock_file_ops["reader"].data_in_timeframe.side_effect = lambda df, col, tf: df

        # Track what symbol gets passed to get_ohlc_path
        path_symbols: list[str] = []
        original_get_ohlc_path = alpaca_data.finder.get_ohlc_path

        def tracking_get_ohlc_path(symbol: str, provider: str = "polygon") -> str:
            path_symbols.append(symbol)
            return original_get_ohlc_path(symbol, provider)

        alpaca_data.finder.get_ohlc_path = tracking_get_ohlc_path

        df = alpaca_data.get_ohlc(symbol="BTC/USD", timeframe="1m")
        assert df[C.TIME].tolist() == [pd.Timestamp("2024-01-01")]

        # Verify that the Polygon-format symbol was used for the path,
        # not the raw Alpaca symbol
        assert any("X%3ABTCUSD" == s for s in path_symbols), (
            f"Expected 'X%3ABTCUSD' in path symbols, got {path_symbols}"
        )
        assert not any("BTC/USD" == s for s in path_symbols), (
            "Raw Alpaca symbol 'BTC/USD' should not be used for file paths"
        )

    def test_save_ohlc_crypto_converts_symbol(
        self,
        alpaca_data: Any,
        mock_file_ops: dict[str, MagicMock],
        tmp_path: Path,
    ) -> None:
        """Test that save_ohlc converts crypto symbols for file paths."""
        ohlc_path = tmp_path / "ohlc.csv"

        # Track what symbol gets passed to get_ohlc_path
        path_symbols: list[str] = []

        def tracking_get_ohlc_path(symbol: str, provider: str = "polygon") -> str:
            path_symbols.append(symbol)
            return str(ohlc_path)

        alpaca_data.finder.get_ohlc_path = tracking_get_ohlc_path
        fetch_symbols: list[str] = []

        def get_ohlc(symbol: str, **kwargs: Any) -> pd.DataFrame:
            fetch_symbols.append(symbol)
            return SAMPLE_OHLC.copy()

        alpaca_data.get_ohlc = get_ohlc
        mock_file_ops["reader"].load_csv.return_value = SAMPLE_OHLC.copy()
        mock_file_ops["reader"].update_df.return_value = SAMPLE_OHLC.copy()
        mock_file_ops["writer"].save_csv = lambda f, df: df.to_csv(f, index=False)

        alpaca_data.save_ohlc(symbol="BTC/USD")

        # Verify the converted Polygon symbol was used for file path
        assert "X%3ABTCUSD" in path_symbols
        assert "BTC/USD" not in path_symbols
        assert fetch_symbols == ["BTC/USD"]

    def test_save_ohlc_stock_symbol_unchanged(
        self,
        alpaca_data: Any,
        mock_file_ops: dict[str, MagicMock],
        tmp_path: Path,
    ) -> None:
        """Test that save_ohlc leaves non-crypto symbols unchanged."""
        ohlc_path = tmp_path / "ohlc.csv"

        path_symbols: list[str] = []

        def tracking_get_ohlc_path(symbol: str, provider: str = "polygon") -> str:
            path_symbols.append(symbol)
            return str(ohlc_path)

        alpaca_data.finder.get_ohlc_path = tracking_get_ohlc_path
        fetch_symbols: list[str] = []

        def get_ohlc(symbol: str, **kwargs: Any) -> pd.DataFrame:
            fetch_symbols.append(symbol)
            return SAMPLE_OHLC.copy()

        alpaca_data.get_ohlc = get_ohlc
        mock_file_ops["reader"].load_csv.return_value = SAMPLE_OHLC.copy()
        mock_file_ops["reader"].update_df.return_value = SAMPLE_OHLC.copy()
        mock_file_ops["writer"].save_csv = lambda f, df: df.to_csv(f, index=False)

        alpaca_data.save_ohlc(symbol="AAPL")

        # Stock symbols should pass through unchanged
        assert "AAPL" in path_symbols
        assert fetch_symbols == ["AAPL"]


def test_stock_pages_keep_adjusted_rows(
    alpaca_data: Any, mock_alpaca_api: responses.RequestsMock
) -> None:
    """Save both pages of adjusted stock closes and send the returned cursor."""
    url = "https://data.alpaca.markets/v2/stocks/bars"
    first = TestAlpacaDataOHLC.alpaca_bars("second")
    second = TestAlpacaDataOHLC.alpaca_bars()
    second["bars"]["AAPL"][0].update(t="2024-01-03T05:00:00Z", c=104.0)
    mock_alpaca_api.add(responses.GET, url, json=first)
    mock_alpaca_api.add(responses.GET, url, json=second)
    alpaca_data.traveller.convert_dates = lambda timeframe: ("2024-01-02", "2024-01-03")
    alpaca_data.save_ohlc(symbol="AAPL", timeframe="2d", retries=1)

    _, saved = alpaca_data.writer.save_csv.call_args.args
    assert saved[C.CLOSE].tolist() == [103.0, 104.0]
    queries = [
        parse_qs(urlsplit(str(call.request.url)).query)
        for call in mock_alpaca_api.calls
    ]
    assert queries == [
        {
            "symbols": ["AAPL"],
            "timeframe": ["1D"],
            "start": ["2024-01-02"],
            "limit": ["10000"],
            "adjustment": ["all"],
        },
        {
            "symbols": ["AAPL"],
            "timeframe": ["1D"],
            "start": ["2024-01-02"],
            "limit": ["10000"],
            "adjustment": ["all"],
            "page_token": ["second"],
        },
    ]


class TestAlpacaNews:
    """Unit tests for the news articles from Alpaca."""

    URL = "https://data.alpaca.markets/v1beta1/news"

    @staticmethod
    def article(number: int, **changes: Any) -> dict[str, Any]:
        """Build an article in the form of Alpaca's documentation."""
        return {
            "id": number,
            "headline": f"Headline {number}",
            "author": "A. Writer",
            "created_at": "2026-12-30T20:30:00Z",
            "updated_at": "2026-12-30T20:30:01Z",
            "summary": "In short.",
            "content": "<p>In full.</p>",
            "url": f"https://news.example/{number}",
            "images": [],
            "symbols": ["ACME"],
            "source": "example",
        } | changes

    def queries(self, api: responses.RequestsMock) -> list[dict[str, list[str]]]:
        """List the query of each news request."""
        urls = [str(call.request.url) for call in api.calls]
        return [parse_qs(urlsplit(url).query) for url in urls if self.URL in url]

    def test_get_market_news(
        self,
        alpaca_data: Any,
        mock_alpaca_api: responses.RequestsMock,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Test every page of a day is read, at the pace of the free plan."""
        waits: list[float] = []
        monkeypatch.setattr("hyperdrive.DataSource.time", lambda: 1000.0)
        monkeypatch.setattr("hyperdrive.DataSource.sleep", waits.append)
        changed = self.article(1, created_at="2020-05-04T10:00:00Z")
        pages = [
            {"news": [self.article(2), changed], "next_page_token": "p2"},
            {
                "news": [
                    self.article(3, symbols=["ACME", "BTCUSD", "ACME"]),
                    self.article(4, symbols=[]),
                ],
                "next_page_token": None,
            },
        ]
        for page in pages:
            mock_alpaca_api.add(responses.GET, self.URL, json=page)

        df = alpaca_data.get_market_news("2026-12-30")

        first, second = self.queries(mock_alpaca_api)
        assert first == {
            "sort": ["asc"],
            "limit": ["50"],
            "include_content": ["false"],
            "start": ["2026-12-30T00:00:00Z"],
            "end": ["2026-12-30T23:59:59Z"],
        }
        assert second == first | {"page_token": ["p2"]}
        assert waits == [C.ALPACA_FREE_DELAY]
        # Alpaca allows 200 requests a minute
        assert 60 / C.ALPACA_FREE_DELAY <= 200
        assert df[[C.ARTICLE, C.SYMBOL]].to_numpy().tolist() == [
            ["1", "ACME"],
            ["2", "ACME"],
            ["3", "ACME"],
            ["3", "BTCUSD"],
            ["4", None],
        ]
        assert df.iloc[0].to_dict() == {
            C.SYMBOL: "ACME",
            C.TIME: pd.Timestamp("2020-05-04 10:00"),
            C.UPDATED: pd.Timestamp("2026-12-30 20:30:01"),
            C.ARTICLE: "1",
            C.PUBLISHER: "example",
            C.TITLE: "Headline 1",
            C.SUMMARY: "In short.",
            C.LINK: "https://news.example/1",
        }

    @pytest.mark.parametrize("symbol", ["ACME", "BTC/USD"])
    def test_get_news(
        self, alpaca_data: Any, mock_alpaca_api: responses.RequestsMock, symbol: str
    ) -> None:
        """Test a stock or coin gets its own rows, with the whole article on request."""
        name = symbol.replace("/", "")
        news = [self.article(1, symbols=["OTHER", name])]
        mock_alpaca_api.add(responses.GET, self.URL, json={"news": news})

        df = alpaca_data.get_news(symbol=symbol, timeframe="max", content=True)

        (query,) = self.queries(mock_alpaca_api)
        assert query["symbols"] == [name]
        assert query["start"] == ["2015-01-01"]
        assert query["include_content"] == ["true"]
        assert df[[C.SYMBOL, C.CONTENT]].to_numpy().tolist() == [
            [symbol, "<p>In full.</p>"]
        ]

    def test_no_articles(
        self, alpaca_data: Any, mock_alpaca_api: responses.RequestsMock
    ) -> None:
        """Test an empty day gives an empty frame with every column."""
        mock_alpaca_api.add(responses.GET, self.URL, json={"news": []})
        df = alpaca_data.get_market_news("2026-12-30")
        assert df.empty
        assert {C.SYMBOL, C.TIME, C.UPDATED, C.ARTICLE}.issubset(df.columns)

    def test_a_refusal_names_its_status_only(
        self, alpaca_data: Any, mock_alpaca_api: responses.RequestsMock
    ) -> None:
        """Test an error holds neither the reply nor the keys."""
        mock_alpaca_api.add(responses.GET, self.URL, status=403, body="Reply text")
        with pytest.raises(Exception, match="Alpaca for news") as error:
            alpaca_data.get_market_news("2026-12-30", retries=1)
        assert error.value.args[1:] == (403,)

    def test_a_repeated_page_ends_the_request(
        self, alpaca_data: Any, mock_alpaca_api: responses.RequestsMock
    ) -> None:
        """Test a page that names itself as the next one raises."""
        page = {"news": [self.article(1)], "next_page_token": "same"}
        mock_alpaca_api.add(responses.GET, self.URL, json=page)
        with pytest.raises(ValueError, match="repeated"):
            alpaca_data.get_market_news("2026-12-30", retries=1)
        assert len(self.queries(mock_alpaca_api)) == 2
