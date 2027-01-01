"""Unit tests for Broker module with mocked Robinhood API.

This test file mocks all robin_stocks API calls for fast,
deterministic, offline testing.
"""

from collections.abc import Generator
from typing import Any
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from robin_stocks.robinhood import urls

from hyperdrive import Constants as C

# ============================================================
# Sample Response Data
# ============================================================

SAMPLE_HOLDINGS = {
    "AAPL": {
        "name": "Apple Inc.",
        "quantity": "10",
        "average_buy_price": "150.00",
    },
    "AMZN": {
        "name": "Amazon.com",
        "quantity": "5",
        "average_buy_price": "3000.00",
    },
    "META": {
        "name": "Meta Platforms",
        "quantity": "20",
        "average_buy_price": "200.00",
    },
    "NFLX": {"name": "Netflix", "quantity": "8", "average_buy_price": "400.00"},
}

SAMPLE_HISTORICALS = [
    {
        "symbol": "AAPL",
        "begins_at": "2020-01-06T00:00:00Z",
        "open_price": "148.00",
        "close_price": "150.00",
        "high_price": "152.00",
        "low_price": "147.00",
        "volume": 1000000,
    },
    {
        "symbol": "AAPL",
        "begins_at": "2020-01-13T00:00:00Z",
        "open_price": "150.00",
        "close_price": "155.00",
        "high_price": "157.00",
        "low_price": "149.00",
        "volume": 1200000,
    },
]

NAME_MAPPING = {
    "AAPL": "Apple Inc.",
    "AMZN": "Amazon.com",
    "META": "Meta Platforms",
    "NFLX": "Netflix",
    "GOOGL": "Alphabet Inc.",
}


# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def mock_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set up mock environment variables."""
    monkeypatch.setenv("RH_USERNAME", "test_user")
    monkeypatch.setenv("RH_PASSWORD", "test_password")
    monkeypatch.setenv("RH_2FA", "JBSWY3DPEHPK3PXP")  # Test TOTP secret
    monkeypatch.setenv("DEV", "true")
    monkeypatch.setenv("S3_DEV_BUCKET", "test-bucket")


@pytest.fixture
def mock_robinhood(mock_env_vars: None) -> Generator[MagicMock, None, None]:
    """Mock robin_stocks.robinhood module."""
    with patch("hyperdrive.Broker.rh") as mock_rh:
        # Mock login
        mock_rh.login.return_value = {"access_token": "test_token"}

        # Mock get_stock_historicals
        def mock_historicals(
            symbol: str, interval: str, span: str
        ) -> list[dict[str, Any]]:
            return [h for h in SAMPLE_HISTORICALS if h["symbol"] == symbol]

        mock_rh.get_stock_historicals.side_effect = mock_historicals

        # Mock get_name_by_symbol
        mock_rh.get_name_by_symbol.side_effect = lambda s: NAME_MAPPING.get(
            s, "Unknown"
        )

        # Mock build_holdings
        mock_rh.build_holdings.return_value = SAMPLE_HOLDINGS.copy()

        # Dividends and option orders are paginated, so Broker.paginate walks
        # request_get itself. One page each, with no follow-on page.
        def mock_request_get(url: str, data_type: str = "regular") -> Any:
            if url == urls.dividends_url():
                record = {
                    "symbol": "AAPL",
                    "amount": "0.22",
                    "payable_date": "2024-01-15",
                }
            else:
                record = {"symbol": "AAPL", "type": "call", "quantity": "1"}
            return {"results": [record], "next": None}

        mock_rh.request_get.side_effect = mock_request_get

        # Mock get_events
        mock_rh.get_events.return_value = [
            {"symbol": "AAPL", "event_type": "dividend", "date": "2024-01-15"}
        ]

        yield mock_rh


@pytest.fixture
def mock_store() -> Generator[dict[str, MagicMock], None, None]:
    """Mock Store for file operations."""
    with (
        patch("hyperdrive.Broker.FileReader") as MockReader,
        patch("hyperdrive.Broker.FileWriter") as MockWriter,
    ):
        reader = MagicMock()
        writer = MagicMock()

        # Mock file existence checks
        reader.check_file_exists.return_value = True

        MockReader.return_value = reader
        MockWriter.return_value = writer

        yield {"reader": reader, "writer": writer}


@pytest.fixture
def rh(mock_robinhood: MagicMock, mock_store: dict[str, MagicMock]) -> Any:
    """Create Robinhood instance with mocked dependencies."""
    from hyperdrive.Broker import Robinhood

    return Robinhood()


# ============================================================
# Test Class
# ============================================================


class TestRobinhood:
    """Unit tests for Robinhood class."""

    def test_init(self, rh: Any) -> None:
        """Test Robinhood initialization."""
        assert type(rh).__name__ == "Robinhood"
        assert hasattr(rh, "api")
        assert hasattr(rh, "writer")
        assert hasattr(rh, "reader")
        assert hasattr(rh, "finder")

    def test_flatten(self, rh: Any) -> None:
        """Test list flattening utility."""
        # Empty case
        assert rh.flatten([[]]) == []

        # Single inner list
        assert rh.flatten([[1, 2]]) == [1, 2]

        # Multiple inner lists
        assert rh.flatten([[1, 2], [3, 4]]) == [1, 2, 3, 4]

        # Mixed lengths
        assert rh.flatten([[1], [2, 3], [4, 5, 6]]) == [1, 2, 3, 4, 5, 6]

    def test_get_hists(self, rh: Any, mock_robinhood: MagicMock) -> None:
        """Test getting historical data."""
        symbols = ["AAPL"]
        df = rh.get_hists(symbols, span="year", interval="week")

        # Verify API was called
        mock_robinhood.get_stock_historicals.assert_called()

        # Verify DataFrame structure
        assert isinstance(df, pd.DataFrame)
        assert "symbol" in df.columns
        assert "begins_at" in df.columns

    def test_get_hists_multiple_symbols(
        self, rh: Any, mock_robinhood: MagicMock
    ) -> None:
        """Test getting historical data for multiple symbols."""
        # Add more sample data for other symbols
        mock_robinhood.get_stock_historicals.side_effect = lambda s, i, sp: [
            {
                "symbol": s,
                "begins_at": "2020-01-06T00:00:00Z",
                "open_price": "100.00",
                "close_price": "105.00",
                "high_price": "110.00",
                "low_price": "99.00",
                "volume": 1000000,
            }
        ]

        symbols = ["AAPL", "AMZN", "META"]
        df = rh.get_hists(symbols, span="year", interval="week")

        assert len(df) == 3
        symbols_in_df = set(df["symbol"])
        assert symbols_in_df == {"AAPL", "AMZN", "META"}

    def test_get_names(self, rh: Any, mock_robinhood: MagicMock) -> None:
        """Test getting company names from symbols."""
        assert rh.get_names([]) == []

        names = rh.get_names(["AAPL", "AMZN", "META"])
        assert names == ["Apple Inc.", "Amazon.com", "Meta Platforms"]

    def test_get_names_uses_cache(self, rh: Any, mock_robinhood: MagicMock) -> None:
        """Test that get_names uses holdings cache when available."""
        # First call get_holdings to populate cache
        rh.get_holdings()

        # Now get_names should use cached data
        names = rh.get_names(["AAPL"])
        assert names == ["Apple Inc."]
        mock_robinhood.get_name_by_symbol.assert_not_called()

    def test_get_holdings(self, rh: Any, mock_robinhood: MagicMock) -> None:
        """Test getting holdings."""
        holdings = rh.get_holdings()

        mock_robinhood.build_holdings.assert_called_once()
        assert "AAPL" in holdings
        assert "AMZN" in holdings
        assert holdings["AAPL"]["name"] == "Apple Inc."

    def test_get_holdings_cached(self, rh: Any, mock_robinhood: MagicMock) -> None:
        """Test that holdings are cached after first call."""
        # First call
        rh.get_holdings()
        # Second call
        rh.get_holdings()

        # Should only call API once
        assert mock_robinhood.build_holdings.call_count == 1

    def test_get_symbols(self, rh: Any, mock_robinhood: MagicMock) -> None:
        """Test getting symbols from holdings."""
        symbols = rh.get_symbols()

        assert set(symbols) == {"AAPL", "AMZN", "META", "NFLX"}

    def test_save_symbols(self, rh: Any, mock_store: dict[str, MagicMock]) -> None:
        """Test saving symbols to file."""
        rh.save_symbols()

        # Verify writer.save_csv was called
        mock_store["writer"].save_csv.assert_called_once()

        # Check the call arguments
        call_args = mock_store["writer"].save_csv.call_args
        filename = call_args[0][0]
        df = call_args[0][1]

        assert "symbols.csv" in filename
        assert C.SYMBOL in df.columns
        assert C.NAME in df.columns
        assert "AAPL" in list(df[C.SYMBOL])

    def test_get_hists_with_save(
        self, rh: Any, mock_robinhood: MagicMock, mock_store: dict[str, MagicMock]
    ) -> None:
        """Test getting historical data with save=True (line 47)."""
        symbols = ["AAPL"]
        df = rh.get_hists(symbols, span="year", interval="week", save=True)

        # Verify DataFrame returned
        assert isinstance(df, pd.DataFrame)

        # Verify save was called
        mock_store["writer"].save_csv.assert_called()

    def test_get_dividends(self, rh: Any, mock_robinhood: MagicMock) -> None:
        """Test getting dividends."""
        dividends = rh.get_dividends()

        mock_robinhood.request_get.assert_called_once_with(
            urls.dividends_url(), "regular"
        )
        assert len(dividends) == 1
        assert dividends[0]["symbol"] == "AAPL"

    def test_get_dividends_cached(self, rh: Any, mock_robinhood: MagicMock) -> None:
        """Test that dividends are cached after first call."""
        rh.get_dividends()
        rh.get_dividends()

        # Should only call API once
        assert mock_robinhood.request_get.call_count == 1

    def test_get_options(self, rh: Any, mock_robinhood: MagicMock) -> None:
        """Test getting options."""
        options = rh.get_options()

        mock_robinhood.request_get.assert_called_once_with(
            urls.option_orders_url(), "regular"
        )
        assert len(options) == 1
        assert options[0]["symbol"] == "AAPL"
        assert options[0]["type"] == "call"

    def test_get_options_cached(self, rh: Any, mock_robinhood: MagicMock) -> None:
        """Test that options are cached after first call."""
        rh.get_options()
        rh.get_options()

        # Should only call API once
        assert mock_robinhood.request_get.call_count == 1

    def test_paginate_follows_every_page(
        self, rh: Any, mock_robinhood: MagicMock
    ) -> None:
        """Test the walk concatenates pages until next is empty."""
        mock_robinhood.request_get.side_effect = [
            {"results": [{"id": "a"}], "next": "https://api/page2"},
            {"results": [{"id": "b"}], "next": None},
        ]

        assert rh.paginate("https://api/page1") == [{"id": "a"}, {"id": "b"}]
        assert mock_robinhood.request_get.call_count == 2
        # The second call must use the url the first page handed back.
        assert mock_robinhood.request_get.call_args_list[1][0][0] == (
            "https://api/page2"
        )

    def test_paginate_retries_a_failed_page(
        self, rh: Any, mock_robinhood: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test a page that fails once and then loads completes the walk."""
        monkeypatch.setattr(C, "DEFAULT_RETRIES", 2)
        monkeypatch.setattr(C, "DEFAULT_DELAY", 0)
        mock_robinhood.request_get.side_effect = [
            {"results": [{"id": "a"}], "next": "https://api/page2"},
            None,
            {"results": [{"id": "b"}], "next": None},
        ]

        assert rh.paginate("https://api/page1") == [{"id": "a"}, {"id": "b"}]

    def test_paginate_raises_on_unreadable_page(
        self, rh: Any, mock_robinhood: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test a swallowed page error fails instead of truncating silently."""
        monkeypatch.setattr(C, "DEFAULT_RETRIES", 2)
        monkeypatch.setattr(C, "DEFAULT_DELAY", 0)
        # request_get returns None rather than raising when a page fails.
        mock_robinhood.request_get.side_effect = [
            {"results": [{"id": "a"}], "next": "https://api/page2"},
            None,
            None,
        ]

        with pytest.raises(RuntimeError, match="page2"):
            rh.paginate("https://api/page1")

    def test_failed_walk_caches_nothing(
        self, rh: Any, mock_robinhood: MagicMock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test a later call retries rather than replaying partial data."""
        monkeypatch.setattr(C, "DEFAULT_RETRIES", 2)
        monkeypatch.setattr(C, "DEFAULT_DELAY", 0)
        mock_robinhood.request_get.side_effect = [None, None]

        with pytest.raises(RuntimeError):
            rh.get_dividends()
        assert not hasattr(rh, "dividends")

        mock_robinhood.request_get.side_effect = None
        mock_robinhood.request_get.return_value = {
            "results": [{"symbol": "MSFT"}],
            "next": None,
        }
        assert rh.get_dividends() == [{"symbol": "MSFT"}]

    def test_get_events(self, rh: Any, mock_robinhood: MagicMock) -> None:
        """Test getting events for a symbol."""
        events = rh.get_events("AAPL")

        mock_robinhood.get_events.assert_called_once_with("AAPL")
        assert len(events) == 1
        assert events[0]["symbol"] == "AAPL"

    def test_get_events_cached(self, rh: Any, mock_robinhood: MagicMock) -> None:
        """Test that events are cached after first call."""
        rh.get_events("AAPL")
        rh.get_events("AAPL")

        # Should only call API once
        assert mock_robinhood.get_events.call_count == 1
