"""Tests for the Constants module."""

import os
from pathlib import Path

import pytest

from hyperdrive import Constants as C
from hyperdrive.Constants import PathFinder, get_env_int

finder = PathFinder()


def test_abs_tol_is_vectorbt_s() -> None:
    """The constant follows the library it is used with, without importing it."""
    math = pytest.importorskip("vectorbt.utils.math_")
    assert math.abs_tol == C.ABS_TOL


class TestPathFinder:
    """Tests for the PathFinder path utility class."""

    def test_init(self) -> None:
        """Test PathFinder initialization."""
        assert type(PathFinder()).__name__ == "PathFinder"

    def test_get_symbols_path(self) -> None:
        """Test getting symbols CSV path."""
        assert finder.get_symbols_path() == os.path.join("data", "symbols.csv")

    def test_get_dividends_path(self) -> None:
        """Test getting dividends CSV path for various symbols."""
        assert finder.get_dividends_path("aapl") == os.path.join(
            "data", "dividends", "polygon", "AAPL.csv"
        )
        assert finder.get_dividends_path("AMD") == os.path.join(
            "data", "dividends", "polygon", "AMD.csv"
        )
        assert finder.get_dividends_path("TSLA", "polygon") == os.path.join(
            "data", "dividends", "polygon", "TSLA.csv"
        )

    def test_get_splits_path(self) -> None:
        """Test getting splits CSV path for various symbols."""
        assert finder.get_splits_path("aapl") == os.path.join(
            "data", "splits", "polygon", "AAPL.csv"
        )
        assert finder.get_splits_path("AMD") == os.path.join(
            "data", "splits", "polygon", "AMD.csv"
        )
        assert finder.get_splits_path("TSLA", "polygon") == os.path.join(
            "data", "splits", "polygon", "TSLA.csv"
        )

    def test_get_ohlc_path(self) -> None:
        """Test getting OHLC CSV path for various symbols."""
        assert finder.get_ohlc_path("aapl") == os.path.join(
            "data", "ohlc", "polygon", "AAPL.csv"
        )
        assert finder.get_ohlc_path("AMD") == os.path.join(
            "data", "ohlc", "polygon", "AMD.csv"
        )
        assert finder.get_ohlc_path("TSLA", "polygon") == os.path.join(
            "data", "ohlc", "polygon", "TSLA.csv"
        )

    def test_crypto_storage_symbols(self) -> None:
        """Keep different coins under distinct keys understood by readers."""
        assert [
            finder.get_ohlc_path(C.ALPC_TO_POLY_CRYPTO[symbol], "alpaca")
            for symbol in ("BTC/USD", "ETH/USD", "LTC/USD")
        ] == [
            os.path.join("data", "ohlc", "alpaca", ticker + ".csv")
            for ticker in ("X%3ABTCUSD", "X%3AETHUSD", "X%3ALTCUSD")
        ]

    def test_get_intraday_path(self) -> None:
        """Test getting intraday CSV path for various symbols and dates."""
        assert finder.get_intraday_path("aapl", "2020-01-01") == os.path.join(
            "data", "intraday", "polygon", "AAPL", "2020-01-01.csv"
        )
        assert finder.get_intraday_path("AMD", "2020-01-01") == os.path.join(
            "data", "intraday", "polygon", "AMD", "2020-01-01.csv"
        )
        assert finder.get_intraday_path(
            "TSLA", "2020-01-01", "polygon"
        ) == os.path.join("data", "intraday", "polygon", "TSLA", "2020-01-01.csv")

    def test_get_all_paths(self) -> None:
        """Test getting all file paths in a directory."""
        paths = set(finder.get_all_paths("hyperdrive", False))
        assert os.path.join("hyperdrive", "DataSource.py") in paths
        paths = set(finder.get_all_paths(".", True))
        # Check that test files are found (path format may vary)
        assert any("test_Constants.py" in p for p in paths)

    def test_get_signals_path(self) -> None:
        """Test getting signals CSV path."""
        assert finder.get_signals_path() == os.path.join(
            "models", "latest", "signals.csv"
        )

    def test_get_orders_path(self) -> None:
        """Test getting orders CSV path."""
        assert finder.get_orders_path() == os.path.join(
            "models", "latest", "orders.csv"
        )

    def test_get_order_record_path(self) -> None:
        """Test getting the path to the record of a signal's order."""
        assert finder.get_order_record_path("2026-12-25") == os.path.join(
            "models", "latest", "orders", "2026-12-25.json"
        )

    def test_get_new_orders_path(self) -> None:
        """Test getting new orders CSV path for a provider."""
        assert finder.get_new_orders_path("binance") == os.path.join(
            "data", "orders", "binance.csv"
        )
        assert finder.get_new_orders_path("kraken") == os.path.join(
            "data", "orders", "kraken.csv"
        )

    def test_get_api_path(self) -> None:
        """Test getting API JSON path for an endpoint."""
        assert finder.get_api_path("trades") == os.path.join(
            "data", "api", "trades.json"
        )
        assert finder.get_api_path("deposits") == os.path.join(
            "data", "api", "deposits.json"
        )

    def test_get_page_views_path(self) -> None:
        """Test an article's title becomes a file name on every system."""
        assert finder.get_page_views_path("S/4HANA Inc.") == os.path.join(
            "data", "sentiment", "wikimedia", "S%2F4HANA_Inc..csv"
        )

    def test_get_fear_greed_path(self) -> None:
        """Test path to the Crypto Fear and Greed index."""
        assert finder.get_fear_greed_path() == os.path.join(
            "data", "sentiment", "fear_greed.csv"
        )

    def test_get_headers_path(self) -> None:
        """Test path to the saved Bitcoin block headers."""
        assert finder.get_headers_path() == os.path.join(
            "data", "bitcoin", "headers.bin"
        )

    def test_get_bitcoin_days_path(self) -> None:
        """Test path to the table of days that ships with the package."""
        path = finder.get_bitcoin_days_path()
        assert os.path.relpath(path, os.path.dirname(C.__file__)) == "bitcoin_days.csv"
        assert os.path.exists(path)


class TestEnvHelpers:
    """Tests for environment variable helper functions."""

    def test_get_env_int_numeric(self, monkeypatch: "pytest.MonkeyPatch") -> None:
        """Test get_env_int with a numeric value."""
        monkeypatch.setenv("TEST_INT_VAR", "42")
        assert get_env_int("TEST_INT_VAR") == 42

    def test_get_env_int_non_numeric(self, monkeypatch: "pytest.MonkeyPatch") -> None:
        """Test get_env_int with a non-numeric value returns default."""
        monkeypatch.setenv("TEST_INT_VAR", "not_a_number")
        assert get_env_int("TEST_INT_VAR") is None
        assert get_env_int("TEST_INT_VAR", 10) == 10

    def test_get_env_int_missing(self) -> None:
        """Test get_env_int with missing variable returns default."""
        assert get_env_int("NONEXISTENT_VAR_12345") is None
        assert get_env_int("NONEXISTENT_VAR_12345", 99) == 99


def test_private_paths(tmp_path: Path) -> None:
    """Match the private code, script and log paths."""
    assert finder.get_private_root(tmp_path) == tmp_path / "private"
    assert finder.get_private_script(tmp_path, "job") == tmp_path / "runtime" / "job.py"
    assert finder.get_private_log_path("run") == os.path.join(
        "private", "logs", "run.log"
    )


def test_rebalance_paths(tmp_path: Path) -> None:
    """Match target, session and account-specific journal paths."""
    assert finder.get_target_file(tmp_path) == tmp_path / "target.json"
    assert finder.get_target_path() == os.path.join("private", "target.json")
    assert finder.get_decision_path("date") == os.path.join(
        "private", "decisions", "date.json"
    )
    assert finder.get_rebalance_path(True) == os.path.join(
        "private", "trades", "paper", "active.json"
    )
    digest = "ca978112ca1bbdcafac231b39a23dc4da786eff8147c4e72b9807785afee48bb"
    assert finder.get_rebalance_path(False, "a") == os.path.join(
        "private", "trades", "live", f"{digest}.json"
    )
