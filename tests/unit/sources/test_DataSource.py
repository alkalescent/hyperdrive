"""Tests for MarketData and Indices.

Every call to a provider is mocked.
"""

from collections.abc import Callable
from datetime import UTC, datetime, tzinfo
from pathlib import Path
from typing import Any, Self
from unittest.mock import MagicMock, call, patch

import boto3
import pandas as pd
import pytest
import responses
from market_samples import (
    SAMPLE_DIVIDENDS,
    SAMPLE_OHLC,
    SAMPLE_SOPR,
    SAMPLE_SPLITS,
    polygon_bar,
)
from moto import mock_aws

from hyperdrive import Constants as C
from hyperdrive.FileOps import FileReader, FileWriter

SAMPLE_SYMBOLS = pd.DataFrame(
    {
        C.SYMBOL: ["AAPL", "AMZN", "GOOGL", "META", "NFLX"],
        C.NAME: ["Apple", "Amazon", "Alphabet", "Meta", "Netflix"],
    }
)


SAMPLE_UNEMPLOYMENT = pd.DataFrame(
    {
        C.TIME: ["2024-01-01", "2024-02-01", "2024-03-01"],
        C.UN_RATE: [3.7, 3.8, 3.6],
    }
)


SAMPLE_NDX = pd.DataFrame(
    {
        C.TIME: ["2024-01-01", "2024-01-01", "2024-01-01"],
        C.SYMBOL: ["AAPL", "MSFT", "AMZN"],
        C.DELTA: ["+", "+", "+"],
    }
)


def ndx_symbols(count: int = 101) -> list[str]:
    """Build a realistic number of unique NDX security symbols."""
    return ["GOOG", "GOOGL"] + [f"T{index:03d}" for index in range(count - 2)]


def wikipedia_ndx_html(symbols: list[str]) -> str:
    """Build Wikipedia's constituent table shape."""
    rows = "".join(
        f"<tr><td>{symbol}</td><td>{symbol} Company</td></tr>" for symbol in symbols
    )
    return (
        '<table id="constituents"><thead><tr><th>Ticker</th><th>Company</th>'
        f"</tr></thead><tbody>{rows}</tbody></table>"
    )


def nasdaq_ndx_payload(
    symbols: list[str],
    updated: str | None = None,
    totalrecords: int | None = None,
) -> dict[str, Any]:
    """Build Nasdaq's live constituent API response shape."""
    return {
        "data": {
            "totalrecords": totalrecords
            if isinstance(totalrecords, int)
            else len(symbols),
            "date": updated or datetime.now(C.TZ).strftime("%b %d, %Y %I:%M %p"),
            "data": {
                "rows": [
                    {"symbol": symbol, "companyName": f"{symbol} Company"}
                    for symbol in symbols
                ]
            },
        },
        "status": {"rCode": 200},
    }


SAMPLE_S2F = pd.DataFrame(
    {
        C.TIME: pd.date_range("2020-01-01", periods=100, freq="D"),
        C.HALVING: [False] * 100,
        C.RATIO: [50.0] * 100,
    }
)


SAMPLE_DIFF_RIBBON = pd.DataFrame(
    {
        C.TIME: pd.date_range("2020-01-01", periods=100, freq="D"),
        **{ma: [100.0] * 100 for ma in C.MAs},
    }
)


@pytest.fixture
def market_data(
    mock_file_ops: dict[str, MagicMock], mock_polygon_client: MagicMock
) -> Any:
    """Create MarketData instance with mocked dependencies."""
    from hyperdrive.DataSource import MarketData

    md = MarketData()
    # Override reader/writer with mocks
    md.reader = mock_file_ops["reader"]
    md.writer = mock_file_ops["writer"]
    md.reader.load_csv.return_value = SAMPLE_SYMBOLS.copy()
    return md


@pytest.fixture
def indices(mock_file_ops: dict[str, MagicMock]) -> Any:
    """Create an Indices instance with fixed stored and live constituents."""
    from hyperdrive.DataSource import Indices

    mock_file_ops["reader"].load_csv.return_value = pd.DataFrame(
        {
            C.TIME: ["2024-01-01", "2024-01-01", "2024-02-01"],
            C.SYMBOL: ["AAPL", "MSFT", "MSFT"],
            C.DELTA: ["+", "+", "-"],
        }
    )
    today = datetime.now(C.TZ).strftime(C.DATE_FMT)
    live = pd.DataFrame(
        {C.TIME: [today] * 2, C.SYMBOL: ["AAPL", "NVDA"], C.DELTA: ["+"] * 2}
    )
    idc = Indices()
    with patch.object(idc, "get_latest_ndx", return_value=live):
        yield idc


class TestMarketData:
    """Unit tests for MarketData class."""

    def test_init(self, market_data: Any) -> None:
        """Test MarketData initialization."""
        assert type(market_data).__name__ == "MarketData"
        assert hasattr(market_data, "writer")
        assert hasattr(market_data, "reader")
        assert hasattr(market_data, "finder")
        assert hasattr(market_data, "provider")

    def test_try_again_success(
        self, market_data: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test a failed call runs again after the delay, with its own arguments."""
        waits: list[float] = []
        monkeypatch.setattr("hyperdrive.DataSource.sleep", waits.append)
        func = MagicMock(side_effect=[ConnectionError("reset"), 42])

        assert market_data.try_again(func, symbol="AAPL", retries=3, delay=5) == 42

        assert waits == [5]
        assert func.call_args_list == [call(symbol="AAPL")] * 2

    def test_try_again_failure(
        self, market_data: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test the last failure is raised once the retries run out."""
        waits: list[float] = []
        monkeypatch.setattr("hyperdrive.DataSource.sleep", waits.append)

        with pytest.raises(ZeroDivisionError):
            market_data.try_again(lambda: 1 / 0, retries=3, delay=5)

        assert waits == [5, 5]

    def test_get_symbols(
        self, market_data: Any, mock_file_ops: dict[str, MagicMock]
    ) -> None:
        """Test getting symbols list."""
        mock_file_ops["reader"].load_csv.return_value = SAMPLE_SYMBOLS.copy()
        symbols = market_data.get_symbols()
        assert "AAPL" in symbols
        assert "AMZN" in symbols
        assert "NFLX" in symbols

    def test_get_dividends(
        self, market_data: Any, mock_file_ops: dict[str, MagicMock]
    ) -> None:
        """Test getting dividend data."""
        mock_file_ops["reader"].load_csv.return_value = SAMPLE_DIVIDENDS.copy()
        df = market_data.get_dividends(symbol="AAPL")
        assert {C.EX, C.PAY, C.DEC, C.DIV}.issubset(df.columns)

    def test_standardize_dividends(self, market_data: Any) -> None:
        """Test dividend data standardization."""
        raw = pd.DataFrame(
            {
                "exDate": ["2024-01-15"],
                "paymentDate": ["2024-01-30"],
                "declaredDate": ["2024-01-01"],
                "amount": [0.25],
            }
        )
        result = market_data.standardize_dividends("AAPL", raw)
        assert C.EX in result.columns
        assert C.PAY in result.columns
        assert C.DEC in result.columns
        assert C.DIV in result.columns

    def test_standardize_dividends_partial_columns(self, market_data: Any) -> None:
        """Test dividend standardization with partial columns."""
        raw = pd.DataFrame({"exDate": ["2024-01-15"], "paymentDate": ["2024-01-30"]})
        result = market_data.standardize_dividends("AAPL", raw)
        assert C.EX in result.columns
        assert C.PAY in result.columns

    def test_get_splits(
        self, market_data: Any, mock_file_ops: dict[str, MagicMock]
    ) -> None:
        """Test getting splits data."""
        mock_file_ops["reader"].load_csv.return_value = SAMPLE_SPLITS.copy()
        df = market_data.get_splits("AAPL")
        assert {C.EX, C.RATIO}.issubset(df.columns)

    def test_standardize_splits(self, market_data: Any) -> None:
        """Test splits data standardization."""
        raw = pd.DataFrame(
            {
                "exDate": ["2022-07-18"],
                "paymentDate": ["2022-07-18"],
                "declaredDate": ["2022-07-01"],
                "ratio": [0.25],  # 4:1 split,
            }
        )
        result = market_data.standardize_splits("AAPL", raw)
        assert C.EX in result.columns
        assert C.RATIO in result.columns

    def test_standardize_ohlc(self, market_data: Any) -> None:
        """Test OHLC data standardization."""
        raw = pd.DataFrame(
            {
                "date": ["2024-01-01"],
                "open": [100.0],
                "high": [105.0],
                "low": [99.0],
                "close": [103.0],
                "volume": [1000000],
            }
        )
        result = market_data.standardize_ohlc("AAPL", raw)
        assert C.TIME in result.columns
        assert C.OPEN in result.columns
        assert C.CLOSE in result.columns
        assert C.VOL in result.columns

    def test_get_ohlc(
        self, market_data: Any, mock_file_ops: dict[str, MagicMock]
    ) -> None:
        """Test getting OHLC data."""
        mock_file_ops["reader"].load_csv.return_value = SAMPLE_OHLC.copy()
        df = market_data.get_ohlc("AAPL", "1y")
        assert {C.TIME, C.OPEN, C.HIGH, C.LOW, C.CLOSE, C.VOL}.issubset(df.columns)

    def test_get_unemployment_rate(
        self, market_data: Any, mock_file_ops: dict[str, MagicMock]
    ) -> None:
        """Test getting unemployment rate data."""
        mock_file_ops["reader"].load_csv.return_value = SAMPLE_UNEMPLOYMENT.copy()
        df = market_data.get_unemployment_rate()
        assert {C.TIME, C.UN_RATE}.issubset(df.columns)

    def test_standardize_unemployment(self, market_data: Any) -> None:
        """Test unemployment data standardization."""
        raw = pd.DataFrame({"time": ["2024-01-01"], "value": [3.7]})
        result = market_data.standardize_unemployment(raw)
        assert C.TIME in result.columns
        assert C.UN_RATE in result.columns

    def test_get_ndx(
        self, market_data: Any, mock_file_ops: dict[str, MagicMock]
    ) -> None:
        """Test getting NDX index data."""
        mock_file_ops["reader"].load_csv.return_value = SAMPLE_NDX.copy()
        df = market_data.get_ndx()
        assert {C.TIME, C.SYMBOL, C.DELTA}.issubset(df.columns)

    def test_standardize_ndx(self, market_data: Any) -> None:
        """Test NDX data standardization (removes duplicates, keeps latest)."""
        nonstd = pd.DataFrame(
            {
                C.TIME: ["2020-01-03", "2020-01-01", "2020-01-02"],
                C.SYMBOL: ["AAPL", "NFLX", "AAPL"],
                C.DELTA: ["-", "+", "+"],
            }
        )
        std = market_data.standardize_ndx(nonstd)
        # Should keep only symbols that end with '+' delta
        assert (std[C.DELTA] == "+").all()

    def test_log_api_call_time(self, market_data: Any) -> None:
        """Test API call time logging."""
        if hasattr(market_data, "last_api_call_time"):
            delattr(market_data, "last_api_call_time")
        market_data.log_api_call_time()
        assert hasattr(market_data, "last_api_call_time")


class TestIndices:
    """Unit tests for Indices class."""

    def test_init(self, mock_file_ops: dict[str, MagicMock]) -> None:
        """Test Indices initialization."""
        from hyperdrive.DataSource import Indices

        idc = Indices()
        assert isinstance(idc, Indices)

    def test_get_ndx(self, indices: Any) -> None:
        """Test today's constituents include the live ones."""
        ndx = indices.get_ndx()
        assert sorted(ndx[C.SYMBOL]) == ["AAPL", "NVDA"]

    @pytest.mark.parametrize("date", [datetime(2024, 1, 15), "2024-01-15"])
    def test_get_ndx_on_past_date(self, indices: Any, date: Any) -> None:
        """Test a past date ignores later changes and the live constituents."""
        ndx = indices.get_ndx(date=date)
        assert sorted(ndx[C.SYMBOL]) == ["AAPL", "MSFT"]


class TestLatestNdx:
    """Tests for primary Nasdaq and fallback Wikipedia retrieval."""

    wikipedia_url = "https://en.wikipedia.org/wiki/List_of_NASDAQ-100_companies"
    nasdaq_url = "https://api.nasdaq.com/api/quote/list-type/nasdaq100"

    @pytest.mark.parametrize("count", [101, 102])
    @responses.activate
    def test_nasdaq_is_primary_and_keeps_multiple_share_classes(
        self, market_data: Any, count: int
    ) -> None:
        """Accept expected security counts without requesting Wikipedia."""
        symbols = ndx_symbols(count)
        responses.add(
            responses.GET,
            self.nasdaq_url,
            json=nasdaq_ndx_payload(symbols),
            status=200,
        )

        result = market_data.get_latest_ndx(retries=1)

        assert len(result) == count
        assert set(result[C.SYMBOL]) == set(symbols)
        assert {"GOOG", "GOOGL"}.issubset(result[C.SYMBOL])
        assert len(responses.calls) == 1
        request = responses.calls[0].request
        assert request
        headers = request.headers
        assert headers
        assert headers["Accept"] == "application/json"

    @responses.activate
    def test_nasdaq_accepts_date_without_time(self, market_data: Any) -> None:
        """Accept the date-only timestamp shape returned by Nasdaq."""
        symbols = ndx_symbols()
        responses.add(
            responses.GET,
            self.nasdaq_url,
            json=nasdaq_ndx_payload(
                symbols, updated=datetime.now(C.TZ).strftime("%b %d, %Y")
            ),
            status=200,
        )

        result = market_data.get_latest_ndx(retries=1)

        assert set(result[C.SYMBOL]) == set(symbols)

    @pytest.mark.parametrize(
        "failure",
        ["http", "json", "status", "count", "stale", "duplicate", "partial"],
    )
    @responses.activate
    def test_nasdaq_failures_use_wikipedia(
        self,
        market_data: Any,
        caplog: pytest.LogCaptureFixture,
        failure: str,
    ) -> None:
        """Fall back for transport, schema, freshness, and coverage failures."""
        symbols = ndx_symbols()
        failed_symbols = symbols
        payload = nasdaq_ndx_payload(failed_symbols)
        if failure == "http":
            responses.add(responses.GET, self.nasdaq_url, status=500)
        elif failure == "json":
            responses.add(responses.GET, self.nasdaq_url, body="not json", status=200)
        else:
            if failure == "status":
                payload["status"] = {"rCode": 500}
            elif failure == "count":
                payload["data"]["totalrecords"] = len(symbols) - 1
            elif failure == "stale":
                payload["data"]["date"] = "Aug 01, 2025 01:00 PM"
            elif failure == "duplicate":
                failed_symbols = [*symbols[:-1], symbols[0]]
                payload = nasdaq_ndx_payload(failed_symbols)
            elif failure == "partial":
                payload = nasdaq_ndx_payload(ndx_symbols(99))
            responses.add(responses.GET, self.nasdaq_url, json=payload, status=200)
        responses.add(
            responses.GET,
            self.wikipedia_url,
            body=wikipedia_ndx_html(symbols),
            status=200,
        )

        with caplog.at_level("WARNING"):
            result = market_data.get_latest_ndx(retries=1)

        assert set(result[C.SYMBOL]) == set(symbols)
        assert len(responses.calls) == 2
        assert "Using Wikipedia NDX constituent fallback" in caplog.text

    @responses.activate
    def test_rejects_dual_source_failure(self, market_data: Any) -> None:
        """Do not turn a partial table into mass constituent removals."""
        partial = ndx_symbols(99)
        responses.add(responses.GET, self.nasdaq_url, status=500)
        responses.add(
            responses.GET,
            self.wikipedia_url,
            body=wikipedia_ndx_html(partial),
            status=200,
        )

        with pytest.raises(RuntimeError, match="No NDX constituent source succeeded"):
            market_data.get_latest_ndx(retries=1)


class NewYearInUTC(datetime):
    """A machine's clock on January 1 in UTC, and still the old year in New York."""

    @classmethod
    def now(cls, tz: tzinfo | None = None) -> Self:
        """Give the zone's time, or the machine's without a zone."""
        moment = cls(2027, 1, 1, 2, tzinfo=UTC)
        return moment.astimezone(tz) if tz else moment.replace(tzinfo=None)

    @classmethod
    def today(cls) -> Self:
        """Give the machine's time."""
        return cls.now()


class TestNdxDates:
    """Date the index by New York, whatever the zone of the machine."""

    @pytest.fixture(autouse=True)
    def clock(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Set the clock two hours into the new year in UTC."""
        monkeypatch.setattr("hyperdrive.DataSource.datetime", NewYearInUTC)

    @pytest.mark.parametrize("updated", ["Dec 31, 2026 04:00 PM", "Dec 24, 2026"])
    @responses.activate
    def test_latest_constituents(self, market_data: Any, updated: str) -> None:
        """Take a list that is a week old in New York, and none from Wikipedia."""
        responses.add(
            responses.GET,
            TestLatestNdx.nasdaq_url,
            json=nasdaq_ndx_payload(ndx_symbols(), updated=updated),
            status=200,
        )
        latest = market_data.get_latest_ndx(retries=1)
        assert set(latest[C.TIME]) == {"2026-12-31"}

    def test_saved_changes(
        self, market_data: Any, mock_file_ops: dict[str, MagicMock], tmp_path: Path
    ) -> None:
        """Date a change by the day it was seen in New York."""
        market_data.finder.get_ndx_path = lambda: str(tmp_path / "ndx.csv")
        mock_file_ops["reader"].load_csv.return_value = SAMPLE_NDX.copy()
        live = pd.DataFrame({C.SYMBOL: ["AAPL", "MSFT", "AMZN", "NVDA"]})
        with patch.object(market_data, "get_latest_ndx", return_value=live):
            market_data.save_ndx()

        (_, saved), _ = mock_file_ops["writer"].update_csv.call_args
        assert saved.iloc[-1].tolist() == ["2026-12-31", "NVDA", "+"]

    def test_saved_changes_stay_in_date_order(
        self, market_data: Any, tmp_path: Path
    ) -> None:
        """Append changes by day even when their symbols sort earlier."""
        market_data.finder.get_ndx_path = lambda: str(tmp_path / "ndx.csv")
        market_data.reader.load_csv.return_value = pd.DataFrame(
            {C.TIME: ["2026-12-30"], C.SYMBOL: ["MSFT"], C.DELTA: ["+"]}
        )
        market_data.get_latest_ndx = lambda: pd.DataFrame({C.SYMBOL: ["AAPL", "MSFT"]})

        market_data.save_ndx()

        (_, saved), _ = market_data.writer.update_csv.call_args
        assert saved[[C.TIME, C.SYMBOL]].values.tolist() == [
            ["2026-12-30", "MSFT"],
            ["2026-12-31", "AAPL"],
        ]

    def test_constituents_of_today(self, indices: Any, market_data: Any) -> None:
        """Leave out what is dated tomorrow in New York."""
        rows = {
            C.TIME: ["2026-12-31", "2027-01-01"],
            C.SYMBOL: ["AAPL", "MSFT"],
            C.DELTA: ["+", "+"],
        }
        market_data.reader.load_csv.return_value = pd.DataFrame(rows)
        assert market_data.get_ndx()[C.SYMBOL].tolist() == ["AAPL"]

        indices.get_latest_ndx.return_value = pd.DataFrame(rows)
        assert indices.get_ndx()[C.SYMBOL].tolist() == ["AAPL"]


class TestMarketDataSave:
    """Unit tests for MarketData save methods."""

    def test_save_dividends(
        self, market_data: Any, mock_file_ops: dict[str, MagicMock], tmp_path: Path
    ) -> None:
        """Test saving dividend data."""
        # Setup temp file path
        div_path = tmp_path / "dividends.csv"
        market_data.finder.get_dividends_path = lambda symbol, provider: str(div_path)
        mock_file_ops["reader"].load_csv.return_value = SAMPLE_DIVIDENDS.copy()
        mock_file_ops["reader"].update_df.return_value = SAMPLE_DIVIDENDS.copy()
        mock_file_ops["writer"].update_csv = lambda f, df: df.to_csv(f, index=False)

        result = market_data.save_dividends(symbol="AAPL")
        assert result == str(div_path)
        assert div_path.exists()

    def test_save_splits(
        self, market_data: Any, mock_file_ops: dict[str, MagicMock], tmp_path: Path
    ) -> None:
        """Test saving splits data."""
        splits_path = tmp_path / "splits.csv"
        market_data.finder.get_splits_path = lambda symbol, provider: str(splits_path)
        mock_file_ops["reader"].load_csv.return_value = SAMPLE_SPLITS.copy()
        mock_file_ops["reader"].update_df.return_value = SAMPLE_SPLITS.copy()
        mock_file_ops["writer"].update_csv = lambda f, df: df.to_csv(f, index=False)

        result = market_data.save_splits(symbol="AAPL")
        assert result == str(splits_path)
        assert splits_path.exists()

    def test_save_ohlc(
        self, market_data: Any, mock_file_ops: dict[str, MagicMock], tmp_path: Path
    ) -> None:
        """Test saving OHLC data."""
        ohlc_path = tmp_path / "ohlc.csv"
        market_data.finder.get_ohlc_path = lambda symbol, provider: str(ohlc_path)
        mock_file_ops["reader"].load_csv.return_value = SAMPLE_OHLC.copy()
        mock_file_ops["reader"].update_df.return_value = SAMPLE_OHLC.copy()
        mock_file_ops["writer"].save_csv = lambda f, df: df.to_csv(f, index=False)

        result = market_data.save_ohlc(symbol="AAPL")
        assert result == str(ohlc_path)
        assert ohlc_path.exists()

    def test_save_unemployment_rate(
        self, market_data: Any, mock_file_ops: dict[str, MagicMock], tmp_path: Path
    ) -> None:
        """Test saving unemployment rate data."""
        un_path = tmp_path / "unemployment.csv"
        market_data.finder.get_unemployment_path = lambda: str(un_path)
        mock_file_ops["reader"].load_csv.return_value = SAMPLE_UNEMPLOYMENT.copy()
        mock_file_ops["reader"].update_df.return_value = SAMPLE_UNEMPLOYMENT.copy()
        mock_file_ops["writer"].update_csv = lambda f, df: df.to_csv(f, index=False)

        result = market_data.save_unemployment_rate()
        assert result == str(un_path)
        assert un_path.exists()

    def test_save_s2f_ratio(
        self, market_data: Any, mock_file_ops: dict[str, MagicMock], tmp_path: Path
    ) -> None:
        """Test saving S2F ratio data."""
        s2f_path = tmp_path / "s2f.csv"
        market_data.finder.get_s2f_path = lambda: str(s2f_path)
        mock_file_ops["reader"].load_csv.return_value = SAMPLE_S2F.copy()
        mock_file_ops["reader"].update_df.return_value = SAMPLE_S2F.copy()
        mock_file_ops["writer"].update_csv = lambda f, df: df.to_csv(f, index=False)

        result = market_data.save_s2f_ratio()
        assert result == str(s2f_path)
        assert s2f_path.exists()

    def test_save_diff_ribbon(
        self, market_data: Any, mock_file_ops: dict[str, MagicMock], tmp_path: Path
    ) -> None:
        """Test saving difficulty ribbon data."""
        diff_path = tmp_path / "diff_ribbon.csv"
        market_data.finder.get_diff_ribbon_path = lambda: str(diff_path)
        mock_file_ops["reader"].load_csv.return_value = SAMPLE_DIFF_RIBBON.copy()
        mock_file_ops["reader"].update_df.return_value = SAMPLE_DIFF_RIBBON.copy()
        mock_file_ops["writer"].update_csv = lambda f, df: df.to_csv(f, index=False)

        result = market_data.save_diff_ribbon()
        assert result == str(diff_path)
        assert diff_path.exists()

    def test_save_sopr(
        self, market_data: Any, mock_file_ops: dict[str, MagicMock], tmp_path: Path
    ) -> None:
        """Test saving SOPR data."""
        sopr_path = tmp_path / "sopr.csv"
        market_data.finder.get_sopr_path = lambda: str(sopr_path)
        mock_file_ops["reader"].load_csv.return_value = SAMPLE_SOPR.copy()
        mock_file_ops["reader"].update_df.return_value = SAMPLE_SOPR.copy()
        mock_file_ops["writer"].update_csv = lambda f, df: df.to_csv(f, index=False)

        result = market_data.save_sopr()
        assert result == str(sopr_path)
        assert sopr_path.exists()

    def test_save_ndx(
        self, market_data: Any, mock_file_ops: dict[str, MagicMock], tmp_path: Path
    ) -> None:
        """Test saving NDX data."""
        ndx_path = tmp_path / "ndx.csv"
        market_data.finder.get_ndx_path = lambda: str(ndx_path)
        mock_file_ops["reader"].load_csv.return_value = SAMPLE_NDX.copy()
        mock_file_ops["writer"].update_csv = lambda f, df: df.to_csv(f, index=False)

        # Mock get_latest_ndx to return sample data
        with patch.object(
            market_data, "get_latest_ndx", return_value=SAMPLE_NDX.copy()
        ):
            result = market_data.save_ndx()
            assert result == str(ndx_path)
            assert ndx_path.exists()

    @pytest.mark.parametrize(
        ("save_name", "get_name", "path_name", "column", "kwargs"),
        [
            ("save_ohlc", "get_ohlc", "get_ohlc_path", C.TIME, {"symbol": "AAPL"}),
            (
                "save_unemployment_rate",
                "get_unemployment_rate",
                "get_unemployment_path",
                C.TIME,
                {},
            ),
            ("save_s2f_ratio", "get_s2f_ratio", "get_s2f_path", C.TIME, {}),
            ("save_diff_ribbon", "get_diff_ribbon", "get_diff_ribbon_path", C.TIME, {}),
            ("save_sopr", "get_sopr", "get_sopr_path", C.TIME, {}),
            ("save_fear_greed", "get_fear_greed", "get_fear_greed_path", C.TIME, {}),
            (
                "save_page_views",
                "get_page_views",
                "get_page_views_path",
                C.TIME,
                {"article": "Bitcoin"},
            ),
        ],
    )
    def test_save_fails_on_empty_fetch(
        self,
        market_data: Any,
        mock_file_ops: dict[str, MagicMock],
        tmp_path: Path,
        save_name: str,
        get_name: str,
        path_name: str,
        column: str,
        kwargs: dict[str, str],
    ) -> None:
        """Test an empty fetch raises before the save and counts as a failure."""
        stored_path = tmp_path / "stored.csv"
        stored_path.write_text("local,file\n1,2\n")

        def download(key: str) -> None:
            Path(key).write_text(f"{column},value\n2026-11-20,1.0\n")

        mock_file_ops["store"].download_file.side_effect = download
        setattr(market_data.finder, path_name, lambda *args: str(stored_path))
        # The real merge, reading the stored file through the mocked Store.
        market_data.reader = FileReader()

        with (
            patch.object(market_data, get_name, return_value=pd.DataFrame()),
            pytest.raises(KeyError, match=column),
        ):
            getattr(market_data, save_name)(**kwargs)

        mock_file_ops["store"].download_file.assert_called_once_with(str(stored_path))
        mock_file_ops["writer"].update_csv.assert_not_called()

    @pytest.mark.parametrize("kind", ["dividends", "splits"])
    def test_save_leaves_the_stored_file_on_empty_fetch(
        self, market_data: Any, mock_file_ops: dict[str, MagicMock], kind: str
    ) -> None:
        """Test a window without a dividend or a split is no failure and no save."""
        with patch.object(market_data, f"get_{kind}", return_value=pd.DataFrame()):
            assert getattr(market_data, f"save_{kind}")(symbol="AAPL") is None

        # A failed request is not an empty window. It counts as a failure.
        with (
            patch.object(market_data, f"get_{kind}", side_effect=ConnectionError),
            pytest.raises(ConnectionError),
        ):
            getattr(market_data, f"save_{kind}")(symbol="AAPL")

        mock_file_ops["writer"].update_csv.assert_not_called()

    def test_get_s2f_ratio(
        self, market_data: Any, mock_file_ops: dict[str, MagicMock]
    ) -> None:
        """Test getting S2F ratio data."""
        mock_file_ops["reader"].load_csv.return_value = SAMPLE_S2F.copy()
        df = market_data.get_s2f_ratio()
        assert {C.TIME, C.HALVING, C.RATIO}.issubset(df.columns)

    def test_get_diff_ribbon(
        self, market_data: Any, mock_file_ops: dict[str, MagicMock]
    ) -> None:
        """Test getting difficulty ribbon data."""
        mock_file_ops["reader"].load_csv.return_value = SAMPLE_DIFF_RIBBON.copy()
        df = market_data.get_diff_ribbon()
        assert C.TIME in df.columns

    def test_get_sopr(
        self, market_data: Any, mock_file_ops: dict[str, MagicMock]
    ) -> None:
        """Test getting SOPR data."""
        mock_file_ops["reader"].load_csv.return_value = SAMPLE_SOPR.copy()
        df = market_data.get_sopr()
        assert {C.TIME, C.SOPR}.issubset(df.columns)

    # These three belong to the Glassnode client that DataSource.py comments out.
    # def test_standardize_s2f_ratio(self, market_data: Any) -> None:
    #     """Test S2F ratio standardization."""
    #     raw = pd.DataFrame(
    #         {
    #             "t": pd.date_range("2020-01-01", periods=3, freq="D"),
    #             "o.daysTillHalving": [100, 99, 98],
    #             "o.ratio": [50.0, 51.0, 52.0],
    #         }
    #     )
    #     result = market_data.standardize_s2f_ratio(raw)
    #     assert C.TIME in result.columns
    #
    # def test_standardize_diff_ribbon(self, market_data: Any) -> None:
    #     """Test difficulty ribbon standardization."""
    #     raw = pd.DataFrame(
    #         {
    #             "t": pd.date_range("2020-01-01", periods=3, freq="D"),
    #             **{
    #                 f"o.{ma.lower()}": [100.0] * 3
    #                 for ma in [
    #                     "ma9",
    #                     "ma14",
    #                     "ma25",
    #                     "ma40",
    #                     "ma60",
    #                     "ma90",
    #                     "ma128",
    #                     "ma200",
    #                 ]
    #             },
    #         }
    #     )
    #     result = market_data.standardize_diff_ribbon(raw)
    #     assert C.TIME in result.columns

    def test_standardize_sopr(self, market_data: Any) -> None:
        """Test SOPR standardization."""
        raw = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=3, freq="D"),
                "sopr_24h": [1.0, 1.1, 0.9],
            }
        )
        result = market_data.standardize_sopr(raw)
        assert C.TIME in result.columns
        assert C.SOPR in result.columns

    def test_get_saved_ndx(
        self, market_data: Any, mock_file_ops: dict[str, MagicMock]
    ) -> None:
        """Test getting saved NDX data."""
        mock_file_ops["reader"].load_csv.return_value = SAMPLE_NDX.copy()
        df = market_data.get_saved_ndx()
        assert not df.empty


class TestMarketDataIntraday:
    """Unit tests for MarketData intraday methods."""

    def test_save_intraday(
        self, market_data: Any, mock_file_ops: dict[str, MagicMock], tmp_path: Path
    ) -> None:
        """Test saving intraday data."""
        # Create mock intraday data
        intraday_data = [
            pd.DataFrame(
                {
                    C.TIME: pd.date_range("2024-01-01 09:30", periods=5, freq="1min"),
                    "open": [100.0] * 5,
                    "close": [101.0] * 5,
                }
            )
        ]
        market_data.get_intraday = lambda **kw: intraday_data
        market_data.finder.get_intraday_path = lambda s, d, p: str(
            tmp_path / f"{s}_{d}.csv"
        )
        mock_file_ops["reader"].update_df.return_value = intraday_data[0]
        mock_file_ops["writer"].update_csv = lambda f, df: df.to_csv(f, index=False)

        result = market_data.save_intraday(symbol="AAPL")
        assert result == [str(tmp_path / "AAPL_2024-01-01.csv")]

    def test_save_intraday_skips_a_day_without_bars(
        self, market_data: Any, mock_file_ops: dict[str, MagicMock], tmp_path: Path
    ) -> None:
        """Test an empty day does not keep the next one from being saved."""
        market_data.get_intraday = lambda **kw: [
            pd.DataFrame({C.TIME: pd.date_range(start, periods=bars, freq="1min")})
            for start, bars in [
                ("2024-01-02 09:30", 5),
                ("2024-01-03 09:30", 0),
                ("2024-01-04 09:30", 5),
            ]
        ]
        market_data.finder.get_intraday_path = lambda s, d, p: str(tmp_path / d)
        mock_file_ops["reader"].update_df.side_effect = lambda f, df, *args: df
        mock_file_ops["writer"].update_csv = lambda f, df: df.to_csv(f, index=False)

        saved = market_data.save_intraday(symbol="AAPL")

        assert [Path(name).name for name in saved] == ["2024-01-02", "2024-01-04"]


class TestMarketDataStandardize:
    """Tests for MarketData standardization methods."""

    def test_standardize_ohlc_sorts_and_fills_volume(self, market_data: Any) -> None:
        """Test OHLC rows are sorted by time and volumes are whole numbers."""
        raw = pd.DataFrame(
            {
                "date": ["2020-01-02", "2020-01-01"],
                "open": [101.0, 100.0],
                "high": [106.0, 105.0],
                "low": [100.0, 99.0],
                "close": [104.0, 103.0],
                "volume": [2000.0, float("nan")],
            }
        )
        result = market_data.standardize_ohlc("AAPL", raw)
        columns = [C.TIME, C.OPEN, C.HIGH, C.LOW, C.CLOSE, C.VOL]
        assert result.to_dict("records") == [
            dict(zip(columns, row, strict=True))
            for row in (
                ("2020-01-01", 100.0, 105.0, 99.0, 103.0, 0),
                ("2020-01-02", 101.0, 106.0, 100.0, 104.0, 2000),
            )
        ]

    def test_standardize_ndx(
        self, market_data: Any, mock_file_ops: dict[str, MagicMock]
    ) -> None:
        """Test NDX standardization."""
        mock_file_ops["reader"].load_csv.return_value = SAMPLE_NDX.copy()
        result = market_data.standardize_ndx(SAMPLE_NDX.copy())
        assert C.TIME in result.columns


class TestMarketDataSaveWithExistingFiles:
    """A save merges over the copy in S3, whatever the local file holds."""

    @pytest.fixture
    def store_csv(
        self, market_data: Any, mock_file_ops: dict[str, MagicMock], tmp_path: Path
    ) -> Callable[[str, str], Path]:
        """Put a CSV in S3 for a PathFinder method, beside another local file."""

        def store(path_name: str, text: str) -> Path:
            path = tmp_path / "stored.csv"
            path.write_text("local,file\n1,2\n")
            setattr(market_data.finder, path_name, lambda *args: str(path))
            mock_file_ops["store"].download_file.side_effect = lambda key: Path(
                key
            ).write_text(text)
            market_data.reader = FileReader()
            market_data.writer = FileWriter()
            return path

        return store

    def test_save_ohlc_with_existing(
        self, market_data: Any, store_csv: Callable[[str, str], Path]
    ) -> None:
        """Test fetched bars replace the stored ones for their dates only."""
        path = store_csv(
            "get_ohlc_path", "Time,Close\n2024-01-02,10.0\n2024-01-03,11.0\n"
        )
        market_data.get_ohlc = lambda **kwargs: pd.DataFrame(
            {
                C.TIME: pd.to_datetime(["2024-01-03", "2024-01-04"]),
                C.CLOSE: [11.5, 12.0],
            }
        )

        assert market_data.save_ohlc(symbol="AAPL") == str(path)
        assert path.read_text() == (
            "Time,Close\n2024-01-02,10.0\n2024-01-03,11.5\n2024-01-04,12.0\n"
        )

    @pytest.mark.parametrize(
        ("symbol", "closes", "first_row"),
        [
            ("AAPL", [2.5, 5.0, 7.5], "2024-01-02,25.0,400,25.25"),
            ("AAPL", [10.0, 24.0, 36.0], "2024-01-02,100.0,100,101.0"),
            ("X%3ABTCUSD", [2.5, 5.0, 7.5], "2024-01-02,100.0,100,101.0"),
        ],
        ids=["split", "two corrected closes", "coin"],
    )
    def test_save_ohlc_rescales_older_rows_after_a_split(
        self,
        market_data: Any,
        store_csv: Callable[[str, str], Path],
        symbol: str,
        closes: list[float],
        first_row: str,
    ) -> None:
        """Rows from before the window follow a split, and nothing else."""
        rows = ["Time,Close,Vol,Avg", "2024-01-02,100.0,100,101.0"]
        days = ["2024-01-03", "2024-01-04", "2024-01-05"]
        rows += [
            f"{day},{close},100,{close}"
            for day, close in zip(days, [10.0, 20.0, 30.0], strict=True)
        ]
        path = store_csv("get_ohlc_path", "\n".join(rows))
        market_data.get_ohlc = lambda **kwargs: pd.DataFrame(
            {C.TIME: pd.to_datetime(days), C.CLOSE: closes, C.VOL: 400, C.AVG: closes}
        )

        market_data.save_ohlc(symbol=symbol)

        saved = path.read_text().splitlines()
        assert saved[1] == first_row
        assert [float(row.split(",")[1]) for row in saved[2:]] == closes

    @pytest.mark.parametrize(
        ("provider", "symbol", "days"),
        [
            ("alpaca_data", "AAPL", ["2024-01-02", "2024-01-04"]),
            ("polygon", "AAPL", ["2024-01-02", "2024-01-04"]),
            ("alpaca_data", "BTC/USD", ["2024-01-02", "2024-01-03", "2024-01-04"]),
            ("polygon", "X%3ABTCUSD", ["2024-01-02", "2024-01-03", "2024-01-04"]),
        ],
    )
    def test_save_ohlc_drops_a_stock_day_without_a_bar(
        self,
        request: pytest.FixtureRequest,
        store_csv: Callable[[str, str], Path],
        market_data: Any,
        provider: str,
        symbol: str,
        days: list[str],
    ) -> None:
        """A closed day leaves a stock's file, and a coin's file keeps every day."""
        source = request.getfixturevalue(provider)
        path = store_csv(
            "get_ohlc_path",
            "Time,Open,High,Low,Close,Vol\n"
            "2024-01-02,1.0,1.0,1.0,1.0,1\n"
            "2024-01-03,9.0,9.0,9.0,9.0,0\n"
            "2024-01-04,1.0,1.0,1.0,1.0,1\n",
        )
        source.finder = market_data.finder
        source.reader, source.writer = market_data.reader, market_data.writer
        bars = [
            {"t": f"{day}T05:00:00Z", "o": 1, "h": 1, "l": 1, "c": 1, "v": 1}
            for day in ("2024-01-02", "2024-01-04")
        ]
        response = MagicMock(ok=True)
        response.json.return_value = {"bars": {symbol: bars}}
        if provider == "polygon":
            source.client.get_aggs.return_value = [
                polygon_bar("2024-01-02 05:00"),
                polygon_bar("2024-01-04 05:00"),
            ]

        with (
            patch("hyperdrive.DataSource.requests.get", return_value=response),
            patch("hyperdrive.DataSource.sleep"),
        ):
            source.save_ohlc(symbol=symbol, retries=1)
            fetched = source.get_ohlc(symbol=symbol, retries=1)

        assert fetched[C.TIME].dt.strftime(C.DATE_FMT).tolist() == days
        assert pd.read_csv(path)[C.TIME].tolist() == days

    def test_save_intraday_with_existing_file(
        self, market_data: Any, store_csv: Callable[[str, str], Path]
    ) -> None:
        """Test fetched minutes replace the stored ones for their times only."""
        path = store_csv(
            "get_intraday_path",
            "Time,Close\n2024-01-02 09:30,10.0\n2024-01-02 09:31,11.0\n",
        )
        market_data.get_intraday = lambda **kwargs: [
            pd.DataFrame(
                {
                    C.TIME: pd.to_datetime(["2024-01-02 09:31", "2024-01-02 09:32"]),
                    C.CLOSE: [11.5, 12.0],
                }
            )
        ]

        assert market_data.save_intraday(symbol="AAPL") == [str(path)]
        assert path.read_text() == (
            "Time,Close\n2024-01-02 09:30,10.0\n"
            "2024-01-02 09:31,11.5\n2024-01-02 09:32,12.0\n"
        )

    def test_save_ndx_with_existing(
        self, market_data: Any, store_csv: Callable[[str, str], Path]
    ) -> None:
        """Test today's changes are added after the stored constituents."""
        path = store_csv(
            "get_ndx_path",
            "Time,Symbol,Delta\n2024-01-01,AAPL,+\n2024-01-01,MSFT,+\n",
        )
        market_data.get_latest_ndx = lambda **kwargs: pd.DataFrame(
            {C.SYMBOL: ["AAPL", "NVDA"]}
        )

        assert market_data.save_ndx() == str(path)
        today = datetime.now(C.TZ).strftime(C.DATE_FMT)
        assert path.read_text() == (
            "Time,Symbol,Delta\n2024-01-01,AAPL,+\n2024-01-01,MSFT,+\n"
            f"{today},MSFT,-\n{today},NVDA,+\n"
        )


class TestMarketDataGetMethods:
    """Tests for MarketData get methods."""

    def test_get_intraday(
        self, market_data: Any, mock_file_ops: dict[str, MagicMock], tmp_path: Path
    ) -> None:
        """Test get_intraday yields dataframes (lines 179-184)."""
        # Create mock intraday file
        intraday_df = pd.DataFrame(
            {
                C.TIME: pd.date_range("2024-01-01 09:30", periods=5, freq="1min"),
                "open": [100.0] * 5,
            }
        )
        mock_file_ops["reader"].load_csv.return_value = intraday_df
        mock_file_ops["reader"].data_in_timeframe.return_value = intraday_df
        market_data.traveller.dates_in_range = lambda tf: ["2024-01-01"]
        market_data.finder.get_intraday_path = lambda s, d, p: str(
            tmp_path / "intraday.csv"
        )

        # Should yield dataframes
        dfs = list(market_data.get_intraday("AAPL", timeframe="1d"))
        assert len(dfs) == 1


class TestMarketDataEmptyDataFrames:
    """Tests for DataSource methods with empty DataFrames."""

    def test_standardize_ndx_empty(self, market_data: Any) -> None:
        """Test standardize_ndx with empty DataFrame (line 353)."""
        empty_df = pd.DataFrame()
        result = market_data.standardize_ndx(empty_df)
        assert C.TIME in result.columns
        assert C.SYMBOL in result.columns
        assert C.DELTA in result.columns


class TestStandardizeSoprPath:
    """Tests to verify standardize_sopr uses correct file path."""

    def test_standardize_sopr_uses_sopr_path(self, market_data: Any) -> None:
        """Test that standardize_sopr uses get_sopr_path, not get_diff_ribbon_path."""
        sopr_path_calls: list[bool] = []
        diff_ribbon_path_calls: list[bool] = []

        original_sopr = market_data.finder.get_sopr_path
        original_ribbon = market_data.finder.get_diff_ribbon_path

        def tracking_sopr_path() -> str:
            sopr_path_calls.append(True)
            return original_sopr()

        def tracking_ribbon_path() -> str:
            diff_ribbon_path_calls.append(True)
            return original_ribbon()

        market_data.finder.get_sopr_path = tracking_sopr_path
        market_data.finder.get_diff_ribbon_path = tracking_ribbon_path

        raw = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=3, freq="D"),
                "sopr_24h": [1.0, 1.1, 0.9],
            }
        )
        market_data.standardize_sopr(raw)

        assert len(sopr_path_calls) > 0, "standardize_sopr should call get_sopr_path"
        assert len(diff_ribbon_path_calls) == 0, (
            "standardize_sopr should NOT call get_diff_ribbon_path"
        )


@pytest.mark.parametrize(
    ("kind", "value_col", "corrected"),
    [("dividends", C.DIV, 1.5), ("splits", C.RATIO, 0.25)],
)
def test_save_event_merges_correction(
    market_data: Any,
    mock_file_ops: dict[str, MagicMock],
    tmp_path: Path,
    kind: str,
    value_col: str,
    corrected: float,
) -> None:
    """A corrected event replaces its old row while other dates survive."""
    path = tmp_path / f"{kind}.csv"
    history = f"{C.EX},{value_col}\n2024-01-02,0.5\n2024-04-02,1.0\n"
    mock_file_ops["store"].download_file.side_effect = lambda key: Path(key).write_text(
        history
    )
    setattr(market_data.finder, f"get_{kind}_path", lambda *args: str(path))
    market_data.reader = FileReader()
    market_data.writer = FileWriter()
    events = pd.DataFrame({C.EX: ["2024-04-02"], value_col: [corrected]})
    with patch.object(market_data, f"get_{kind}", return_value=events):
        assert getattr(market_data, f"save_{kind}")(symbol="AAPL") == str(path)

    assert path.read_text() == (
        f"{C.EX},{value_col}\n2024-01-02,0.5\n2024-04-02,{corrected}\n"
    )


@pytest.mark.parametrize("bad_reply", ["short", "future", "invalid"])
@responses.activate
def test_nasdaq_rejects_incomplete_or_invalid_list(
    market_data: Any, bad_reply: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fall back before an implausible list writes false constituent changes."""
    monkeypatch.setattr("hyperdrive.DataSource.datetime", NewYearInUTC)
    payload = nasdaq_ndx_payload(ndx_symbols(), updated="Dec 31, 2026")
    if bad_reply == "short":
        payload["data"]["totalrecords"] += 1
    elif bad_reply == "future":
        payload["data"]["date"] = "Jan 01, 2027"
    else:
        payload["data"]["data"]["rows"][-1]["symbol"] = "error: unavailable"
    responses.add(responses.GET, TestLatestNdx.nasdaq_url, json=payload)
    responses.add(
        responses.GET,
        TestLatestNdx.wikipedia_url,
        body=wikipedia_ndx_html(ndx_symbols()),
    )

    assert market_data.get_latest_ndx(retries=1)[C.SYMBOL].tolist() == ndx_symbols()
    assert [request.request.url for request in responses.calls] == [
        TestLatestNdx.nasdaq_url,
        TestLatestNdx.wikipedia_url,
    ]


class TestMarketNews:
    """Tests for the stored news articles of a day."""

    DAY = "2026-12-30"

    @staticmethod
    def get_article(**changes: Any) -> dict[str, Any]:
        """Build a row of news."""
        return {
            C.SYMBOL: "ACME",
            C.TIME: pd.Timestamp("2026-12-30 15:00"),
            C.ARTICLE: "1",
            C.TITLE: 'Acme, "the best",\nwins',
            C.SENTIMENT: None,
        } | changes

    @pytest.fixture
    def source(
        self, mock_env_vars: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> Any:
        """Create a provider whose replies a test sets, over a made-up bucket."""
        from hyperdrive.DataSource import MarketData

        class Source(MarketData):
            """Provider with a list of replies."""

            replies: list[list[dict[str, Any]]] = []

            def get_market_news(self, date: str, **kwargs: Any) -> pd.DataFrame:
                """Return the next reply."""
                return pd.DataFrame(self.replies.pop(0))

        monkeypatch.chdir(tmp_path)
        with mock_aws():
            source = Source()
            s3 = boto3.resource("s3", region_name="us-east-1")
            s3.create_bucket(Bucket=source.writer.store.bucket_name)
            source.replies = []
            yield source

    def get_stored(self, source: Any) -> pd.DataFrame:
        """Read a day from the bucket, as research code does."""
        from hyperdrive.DataSource import MarketData

        path = Path(source.finder.get_news_path(self.DAY))
        assert path.parts == ("data", "news", "polygon", f"{self.DAY}.csv")
        path.unlink(missing_ok=True)
        return MarketData().get_market_news(self.DAY)

    def test_a_second_run_changes_nothing(self, source: Any) -> None:
        """Test articles are stored once, with their text, time, and ID as given."""
        rows = [
            self.get_article(),
            self.get_article(**{C.SYMBOL: None, C.ARTICLE: "2"}),
        ]
        source.replies = [rows, rows]
        path = source.save_market_news(self.DAY)
        first = source.writer.store.read_object(path)

        assert source.save_market_news(self.DAY) == path

        assert source.writer.store.read_object(path) == first
        stored = self.get_stored(source)
        assert stored[C.TITLE].tolist() == [rows[0][C.TITLE]] * 2
        assert stored[C.TIME].tolist() == [rows[0][C.TIME]] * 2
        assert stored[C.ARTICLE].tolist() == ["1", "2"]
        assert stored[C.SYMBOL].isna().tolist() == [False, True]

    def test_first_text_stays_and_gaps_are_filled(self, source: Any) -> None:
        """Test a late sentiment is added, and a changed title is not."""
        late = self.get_article(
            **{C.ARTICLE: "0", C.TIME: pd.Timestamp("2026-12-30 09:00")}
        )
        again = {C.TITLE: "Acme loses", C.SENTIMENT: "positive"}
        source.replies = [
            [self.get_article(), self.get_article(**{C.ARTICLE: "9"})],
            [self.get_article(**again), late],
        ]
        for _ in range(2):
            source.save_market_news(self.DAY)

        stored = self.get_stored(source)

        # Article 9 is missing from the second reply, and is kept
        assert stored[C.ARTICLE].tolist() == ["0", "1", "9"]
        assert stored[C.TITLE].tolist() == [self.get_article()[C.TITLE]] * 3
        assert stored[C.SENTIMENT].fillna("").tolist() == ["", "positive", ""]

    def test_a_later_version_is_a_row_of_its_own(self, source: Any) -> None:
        """Test both texts are kept with the time from which each was known."""
        times = pd.to_datetime(["2026-12-30 15:00:01", "2026-12-30 18:00:00"])
        source.replies = [
            [self.get_article(**{C.UPDATED: times[0]})],
            [self.get_article(**{C.UPDATED: times[1], C.TITLE: "New title"})],
        ]
        for _ in range(2):
            source.save_market_news(self.DAY)

        stored = self.get_stored(source)

        assert stored[C.TITLE].tolist() == [self.get_article()[C.TITLE], "New title"]
        assert stored[C.UPDATED].tolist() == times.tolist()
        assert stored[C.TIME].nunique() == 1

    def test_a_day_without_articles_has_no_file(self, source: Any) -> None:
        """Test nothing is stored for an empty reply, so the day is asked again."""
        empty = pd.DataFrame([self.get_article()]).iloc[:0]
        source.get_market_news = MagicMock(return_value=empty)
        assert source.save_market_news(self.DAY) is None
        assert self.get_stored(source).empty

    @pytest.mark.parametrize(
        ("since", "expected"),
        [
            ("", [f"2026-12-{day}" for day in range(25, 32)]),
            ("2026-12-30", ["2026-12-30", "2026-12-31"]),
            ("2027-01-01", []),
        ],
    )
    def test_days_end_yesterday(
        self, source: Any, since: str, expected: list[str]
    ) -> None:
        """Test only finished days in UTC are listed, a week of them by default."""
        with patch("hyperdrive.DataSource.datetime") as clock:
            clock.now.return_value = datetime(2027, 1, 1, 0, 45, tzinfo=UTC)
            assert source.get_news_days(since) == expected
