"""Unit tests for DataSource module with mocked APIs.

This test file mocks all external API calls to Polygon, Alpaca,
LaborStats, Bitview, and the Bitcoin network for fast, deterministic, offline
testing.
"""

from collections.abc import Callable, Generator
from datetime import UTC, datetime, timedelta, tzinfo
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self
from unittest.mock import MagicMock, call, patch
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pandas as pd
import pytest
import responses

from hyperdrive import Constants as C
from hyperdrive.Bitcoin import HeaderClient, HeaderError
from hyperdrive.FileOps import FileReader, FileWriter

# ============================================================
# Sample Test Data
# ============================================================

SAMPLE_SYMBOLS = pd.DataFrame(
    {
        C.SYMBOL: ["AAPL", "AMZN", "GOOGL", "META", "NFLX"],
        C.NAME: ["Apple", "Amazon", "Alphabet", "Meta", "Netflix"],
    }
)

# Bitview's reply at 09:00 UTC on 2026-12-22, a day that is still going on, and
# the chain's length at the end of the last finished days.
BITVIEW_NOW = datetime(2026, 12, 22, 9, tzinfo=UTC).timestamp()
SAMPLE_BITVIEW_SOPR = """date,sopr_24h,block_count_cumulative
2009-01-03,,1
2026-12-20,1.0240377,980995
2026-12-21,0.93882245,981113
2026-12-22,0.94315594,981150
"""
SAMPLE_LAST_DAYS = pd.DataFrame(
    {
        C.TIME: pd.to_datetime(["2026-12-20", "2026-12-21"]),
        C.BLOCKS: [980_995, 981_113],
    }
)

# Timestamps in milliseconds for Polygon API mock
SAMPLE_OHLC_TIMESTAMPS = [
    1704067200000,  # 2024-01-01 00:00:00 UTC
    1704153600000,  # 2024-01-02 00:00:00 UTC
    1704240000000,  # 2024-01-03 00:00:00 UTC
]

SAMPLE_OHLC = pd.DataFrame(
    {
        C.TIME: ["2024-01-01", "2024-01-02", "2024-01-03"],
        C.OPEN: [100.0, 102.0, 101.0],
        C.HIGH: [105.0, 106.0, 104.0],
        C.LOW: [99.0, 101.0, 100.0],
        C.CLOSE: [103.0, 104.0, 102.0],
        C.VOL: [1000000, 1100000, 900000],
        C.AVG: [102.0, 103.5, 102.0],
    }
)

SAMPLE_DIVIDENDS = pd.DataFrame(
    {
        C.EX: ["2024-01-15", "2024-04-15", "2024-07-15"],
        C.PAY: ["2024-01-30", "2024-04-30", "2024-07-30"],
        C.DEC: ["2024-01-01", "2024-04-01", "2024-07-01"],
        C.DIV: [0.25, 0.25, 0.26],
    }
)

SAMPLE_SPLITS = pd.DataFrame(
    {
        C.EX: ["2022-07-18", "2020-08-31"],
        C.DEC: ["2022-07-01", "2020-08-01"],
        C.RATIO: [0.25, 0.2],  # 4:1 split = 0.25, 5:1 split = 0.2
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


# 144 blocks a day. Block 840,000, which halves the reward, is the last of the
# 500th day, and the difficulty doubles for the last ten.
SAMPLE_BITCOIN_DAYS = pd.DataFrame(
    {
        C.TIME: pd.date_range("2022-12-08", periods=600, freq="D"),
        C.BLOCKS: [840_001 + 144 * day for day in range(-499, 101)],
        C.BITS: [0x1800FFFF] * 590 + [0x177FFF80] * 10,
    }
)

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

SAMPLE_SOPR = pd.DataFrame(
    {
        C.TIME: pd.date_range("2020-01-01", periods=100, freq="D"),
        C.SOPR: [1.0] * 100,
    }
)


def polygon_bar(utc_time: str) -> SimpleNamespace:
    """Build one bar as the Polygon client returns it."""
    start = datetime.fromisoformat(utc_time).replace(tzinfo=UTC)
    return SimpleNamespace(
        timestamp=int(start.timestamp() * 1000),
        open=100.0,
        high=105.0,
        low=99.0,
        close=103.0,
        volume=1000000.0,
        vwap=102.0,
        transactions=500,
    )


# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def mock_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set up mock environment variables."""
    monkeypatch.setenv("POLYGON", "test_polygon_key")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test_aws_key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test_aws_secret")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_DEV_BUCKET", "test-dev-bucket")
    monkeypatch.setenv("ALPACA_PAPER", "test_alpaca_key")
    monkeypatch.setenv("ALPACA_PAPER_SECRET", "test_alpaca_secret")
    monkeypatch.setenv("BLS", "test_bls_key")
    monkeypatch.setenv("GLASSNODE", "test_glassnode_key")
    monkeypatch.setenv("DEV", "true")
    monkeypatch.setenv("TEST", "true")


@pytest.fixture
def mock_file_ops(mock_env_vars: None) -> Generator[dict[str, MagicMock], None, None]:
    """Mock file operations (FileReader, FileWriter, Store)."""
    with (
        patch("hyperdrive.DataSource.FileWriter") as MockWriter,
        patch("hyperdrive.DataSource.FileReader") as MockReader,
        patch("hyperdrive.FileOps.Store") as MockStore,
    ):
        reader = MagicMock()
        writer = MagicMock()
        store = MagicMock()

        # Configure reader
        reader.load_csv.return_value = SAMPLE_OHLC.copy()
        reader.check_file_exists.return_value = True
        reader.store = store
        reader.data_in_timeframe.side_effect = lambda df, col, tf: df
        # Return the input df unchanged for update_df
        reader.update_df.side_effect = lambda f, df, *args, **kwargs: df

        # Configure store
        store.modified_delta.return_value = timedelta(seconds=30)
        store.key_exists.return_value = True

        # Configure writer
        writer.save_csv.return_value = True

        MockReader.return_value = reader
        MockWriter.return_value = writer
        MockStore.return_value = store

        yield {"reader": reader, "writer": writer, "store": store}


@pytest.fixture
def mock_polygon_client(mock_env_vars: None) -> Generator[MagicMock, None, None]:
    """Mock Polygon RESTClient."""
    with patch("hyperdrive.DataSource.RESTClient") as MockClient:
        client = MagicMock()

        # Mock list_dividends
        div_results = []
        for _, row in SAMPLE_DIVIDENDS.iterrows():
            div = MagicMock()
            div.ex_dividend_date = row[C.EX]
            div.pay_date = row[C.PAY]
            div.declaration_date = row[C.DEC]
            div.cash_amount = row[C.DIV]
            div_results.append(div)
        client.list_dividends.return_value = div_results

        # Mock list_splits
        split_results = []
        for _, row in SAMPLE_SPLITS.iterrows():
            split = MagicMock()
            split.execution_date = row[C.EX]
            split.split_from = 1
            split.split_to = int(1 / row[C.RATIO])  # ratio 0.25 -> 4:1 split
            split_results.append(split)
        client.list_splits.return_value = split_results

        # Mock get_aggs (OHLC) - use millisecond timestamps like real Polygon API
        agg_results = []
        for i, (_, row) in enumerate(SAMPLE_OHLC.iterrows()):
            agg = MagicMock()
            agg.timestamp = SAMPLE_OHLC_TIMESTAMPS[i]
            agg.open = row[C.OPEN]
            agg.high = row[C.HIGH]
            agg.low = row[C.LOW]
            agg.close = row[C.CLOSE]
            agg.volume = row[C.VOL]
            agg.vwap = row.get(C.AVG, (row[C.HIGH] + row[C.LOW]) / 2)
            agg_results.append(agg)
        client.get_aggs.return_value = agg_results

        MockClient.return_value = client
        yield client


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
def polygon(mock_file_ops: dict[str, MagicMock], mock_polygon_client: MagicMock) -> Any:
    """Create Polygon instance with mocked dependencies."""
    from hyperdrive.DataSource import Polygon

    poly = Polygon()
    poly.reader = mock_file_ops["reader"]
    poly.writer = mock_file_ops["writer"]
    return poly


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


@pytest.fixture
def mock_alpaca_api(
    mock_env_vars: None,
) -> Generator[responses.RequestsMock, None, None]:
    """Mock Alpaca data API."""
    with responses.RequestsMock(assert_all_requests_are_fired=False) as rsps:
        base = "https://data.alpaca.markets/v2"

        # Mock bars endpoint
        rsps.add(
            responses.GET,
            f"{base}/stocks/AAPL/bars",
            json={
                "bars": [
                    {
                        "t": "2024-01-01T00:00:00Z",
                        "o": 100.0,
                        "h": 105.0,
                        "l": 99.0,
                        "c": 103.0,
                        "v": 1000000,
                        "vw": 102.0,
                    }
                ]
            },
        )

        yield rsps


@pytest.fixture
def alpaca_data(
    mock_file_ops: dict[str, MagicMock], mock_alpaca_api: responses.RequestsMock
) -> Any:
    """Create AlpacaData instance with mocked dependencies."""
    from hyperdrive.DataSource import AlpacaData

    alpc = AlpacaData(paper=True)
    alpc.reader = mock_file_ops["reader"]
    alpc.writer = mock_file_ops["writer"]
    return alpc


@pytest.fixture
def mock_bls_api(mock_env_vars: None) -> Generator[responses.RequestsMock, None, None]:
    """Mock Bureau of Labor Statistics API."""
    with responses.RequestsMock(assert_all_requests_are_fired=False) as rsps:
        rsps.add(
            responses.POST,
            "https://api.bls.gov/publicAPI/v2/timeseries/data",
            json={
                "status": "REQUEST_SUCCEEDED",
                "Results": {
                    "series": [
                        {
                            "data": [
                                {"year": "2024", "period": "M01", "value": "3.7"},
                                {"year": "2024", "period": "M02", "value": "3.8"},
                                {"year": "2024", "period": "M03", "value": "3.6"},
                            ]
                        }
                    ]
                },
            },
        )
        yield rsps


@pytest.fixture
def labor_stats(
    mock_file_ops: dict[str, MagicMock], mock_bls_api: responses.RequestsMock
) -> Any:
    """Create LaborStats instance with mocked dependencies."""
    from hyperdrive.DataSource import LaborStats

    bls = LaborStats()
    bls.reader = mock_file_ops["reader"]
    bls.writer = mock_file_ops["writer"]
    return bls


@pytest.fixture
def bitcoin(mock_file_ops: dict[str, MagicMock]) -> Any:
    """Create BitcoinData instance with made-up days and no network."""
    from hyperdrive.DataSource import BitcoinData

    source = BitcoinData()
    source.reader = mock_file_ops["reader"]
    source.reader.data_in_timeframe.side_effect = lambda df, col, tf: df
    source.writer = mock_file_ops["writer"]
    source.client = MagicMock()
    source.client.get_days.side_effect = SAMPLE_BITCOIN_DAYS.copy
    return source


@pytest.fixture
def bitview(mock_file_ops: dict[str, MagicMock]) -> Generator[Any, None, None]:
    """Create Bitview instance with nothing stored and the clock stopped."""
    from hyperdrive.DataSource import Bitview

    source = Bitview()
    source.reader = mock_file_ops["reader"]
    source.reader.load_csv.side_effect = lambda path: pd.DataFrame()
    source.writer = mock_file_ops["writer"]
    source.client = MagicMock()
    source.client.get_days.side_effect = SAMPLE_LAST_DAYS.copy
    with (
        patch("hyperdrive.DataSource.time", return_value=BITVIEW_NOW),
        patch("hyperdrive.DataSource.sleep"),
    ):
        yield source


# These two belong to the Glassnode client that DataSource.py comments out.
# @pytest.fixture
# def mock_glassnode_api(
#     mock_env_vars: None,
# ) -> Generator[responses.RequestsMock, None, None]:
#     """Mock Glassnode API."""
#     with responses.RequestsMock(assert_all_requests_are_fired=False) as rsps:
#         base = "https://api.glassnode.com/v1"
#
#         # Mock S2F endpoint
#         rsps.add(
#             responses.GET,
#             f"{base}/metrics/indicators/stock_to_flow_ratio",
#             json=[{"t": 1609459200, "v": 50.0}] * 100,
#         )
#
#         # Mock difficulty ribbon
#         rsps.add(
#             responses.GET,
#             f"{base}/metrics/indicators/difficulty_ribbon",
#             json=[{"t": 1609459200, "o": dict.fromkeys(C.MAs, 100.0)}] * 100,
#         )
#
#         # Mock SOPR
#         rsps.add(
#             responses.GET,
#             f"{base}/metrics/indicators/sopr",
#             json=[{"t": 1609459200, "v": 1.0}] * 100,
#         )
#
#         yield rsps
#
#
# @pytest.fixture
# def glassnode(
#     mock_file_ops: dict[str, MagicMock], mock_glassnode_api: responses.RequestsMock
# ) -> Any:
#     """Create Glassnode instance with mocked dependencies."""
#     from hyperdrive.DataSource import Glassnode
#
#     glass = Glassnode()
#     glass.reader = mock_file_ops["reader"]
#     glass.writer = mock_file_ops["writer"]
#     return glass


# ============================================================
# Test Classes
# ============================================================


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


class TestAlpacaData:
    """Unit tests for AlpacaData class."""

    def test_init(self, alpaca_data: Any) -> None:
        """Test AlpacaData initialization."""
        assert hasattr(alpaca_data, "base")
        assert hasattr(alpaca_data, "token")
        assert hasattr(alpaca_data, "secret")
        assert hasattr(alpaca_data, "provider")


class TestLaborStats:
    """Unit tests for LaborStats class."""

    def test_init(self, labor_stats: Any) -> None:
        """Test LaborStats initialization."""
        assert hasattr(labor_stats, "base")
        assert hasattr(labor_stats, "version")
        assert hasattr(labor_stats, "token")
        assert hasattr(labor_stats, "provider")

    def test_get_unemployment_rate(
        self, labor_stats: Any, mock_bls_api: responses.RequestsMock
    ) -> None:
        """Test getting unemployment rate from BLS API."""
        df = labor_stats.get_unemployment_rate(timeframe="2y")
        assert {C.TIME, C.UN_RATE}.issubset(df.columns)

    def test_get_unemployment_rate_errors_never_show_the_key(
        self, labor_stats: Any, mock_bls_api: responses.RequestsMock
    ) -> None:
        """Test the key BLS repeats in its refusal stays out of the error."""
        mock_bls_api.replace(
            responses.POST,
            "https://api.bls.gov/publicAPI/v2/timeseries/data",
            json={
                "status": "REQUEST_NOT_PROCESSED",
                "message": [
                    f"The key:{labor_stats.token} provided by the User is invalid."
                ],
                "Results": {},
            },
        )

        with pytest.raises(Exception, match="provided by the User is invalid") as error:
            labor_stats.get_unemployment_rate(timeframe="2y", retries=1)

        assert labor_stats.token not in str(error.value)

    def test_get_unemployment_rate_skips_a_month_without_a_rate(
        self, labor_stats: Any, mock_bls_api: responses.RequestsMock
    ) -> None:
        """Test the dash BLS gives for a month it did not survey is left out."""
        months = [("M11", "4.5"), ("M10", "-"), ("M09", "4.4")]
        data = [{"year": "2025", "period": m, "value": value} for m, value in months]
        mock_bls_api.replace(
            responses.POST,
            "https://api.bls.gov/publicAPI/v2/timeseries/data",
            json={
                "status": "REQUEST_SUCCEEDED",
                "Results": {"series": [{"data": data}]},
            },
        )

        df = labor_stats.get_unemployment_rate(timeframe="max", retries=1)

        assert df.to_dict("list") == {
            C.TIME: ["2025-09", "2025-11"],
            C.UN_RATE: [4.4, 4.5],
        }

    def test_get_unemployment_rate_uses_request_timeout(self, labor_stats: Any) -> None:
        """Bound BLS requests so a stalled connection cannot hang the job."""
        data = [{"year": "2024", "period": "M01", "value": "3.7"}]
        response = MagicMock(ok=True)
        response.json.return_value = {
            "status": "REQUEST_SUCCEEDED",
            "Results": {"series": [{"data": data}]},
        }

        with patch(
            "hyperdrive.DataSource.requests.post", return_value=response
        ) as post:
            labor_stats.get_unemployment_rate(timeframe="2y", retries=1)

        assert post.call_args.kwargs["timeout"] == C.API_TIMEOUT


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


class TestBitcoinData:
    """Unit tests for BitcoinData class."""

    def test_init(self) -> None:
        """Test BitcoinData initialization, which contacts nobody."""
        from hyperdrive.DataSource import BitcoinData

        source = BitcoinData()
        assert source.provider == "bitcoin"
        assert source.client.chain is None

    def test_get_s2f_ratio(self, bitcoin: Any) -> None:
        """Raise the stock over the flow of 365 days to the model's power."""
        df = bitcoin.get_s2f_ratio()
        assert list(df.columns) == [C.TIME, C.HALVING, C.RATIO]
        # The first day has no year behind it before the 366th.
        assert len(df) == len(SAMPLE_BITCOIN_DAYS) - 365
        assert df[C.TIME].iloc[0] == SAMPLE_BITCOIN_DAYS[C.TIME].iloc[365]

        # 100 days before the halving, every block of the year paid 6.25.
        stock = 19_687_500 - 14_399 * 6.25 - 1_000_000
        price = np.exp(-1.84) * (stock / (365 * 144 * 6.25)) ** 3.36
        assert df[C.RATIO].iloc[-201] == pytest.approx(price)

        # 100 days after it, 14,401 blocks of the year paid half of that.
        stock = 19_687_500 + 14_401 * 3.125 - 1_000_000
        flow = (365 * 144 - 14_401) * 6.25 + 14_401 * 3.125
        price = np.exp(-1.84) * (stock / flow) ** 3.36
        assert df[C.RATIO].iloc[-1] == pytest.approx(price)

    def test_get_halving(self, bitcoin: Any) -> None:
        """Count the days from the end of each day to the next halving's day."""
        df = bitcoin.get_s2f_ratio()
        waits = df.set_index(C.TIME)[C.HALVING]
        assert waits["2024-01-11"] == 99
        assert waits["2024-04-18"] == 1
        assert waits["2024-04-19"] == 0
        # The 195,600 blocks after the last day take 1,358.3 days at 144 a day.
        assert waits["2024-07-29"] == 1358
        assert waits["2024-04-20"] == 1458
        assert (waits["2024-04-20":].diff().dropna() == -1).all()

    def test_halving_pace(self, bitcoin: Any) -> None:
        """Expect the next halving at the pace of the last 365 days."""
        days = SAMPLE_BITCOIN_DAYS.copy()
        days.loc[days.index[-1], C.BLOCKS] += 2 * 365
        bitcoin.client.get_days.side_effect = days.copy
        # The 194,870 blocks left take 1,334.7 days at 146 a day.
        assert bitcoin.get_s2f_ratio()[C.HALVING].iloc[-1] == 1334

    def test_halving_eve(self, bitcoin: Any) -> None:
        """Count a day that ends one block short of the halving as the eve."""
        days = SAMPLE_BITCOIN_DAYS.copy()
        days[C.BLOCKS] -= 1
        bitcoin.client.get_days.side_effect = days.copy
        waits = bitcoin.get_s2f_ratio().set_index(C.TIME)[C.HALVING]
        assert waits["2024-04-20"] == 0
        assert waits["2024-04-21"] == 1457

    def test_get_diff_ribbon(self, bitcoin: Any) -> None:
        """Average the difficulty of the days up to each one."""
        df = bitcoin.get_diff_ribbon()
        assert list(df.columns) == [C.TIME, *C.MAs]
        # The longest average has no value before the 200th day.
        assert len(df) == len(SAMPLE_BITCOIN_DAYS) - 199
        assert df[C.TIME].iloc[0] == SAMPLE_BITCOIN_DAYS[C.TIME].iloc[199]

        # The difficulty doubles for the last ten days. A block takes 2 ** 32
        # hashes for each unit of it.
        difficulty = 2.0**40 * 2**32
        last = df.iloc[-1]
        assert last["MA9"] == 2 * difficulty
        assert last["MA14"] == pytest.approx(difficulty * (4 + 10 * 2) / 14)
        assert last["MA200"] == pytest.approx(difficulty * (190 + 10 * 2) / 200)
        assert (df[C.MAs].iloc[0] == difficulty).all()

    def test_timeframe(self, bitcoin: Any, mock_file_ops: dict[str, MagicMock]) -> None:
        """Leave the choice of rows to the reader."""
        for get_metric in (bitcoin.get_s2f_ratio, bitcoin.get_diff_ribbon):
            get_metric(timeframe="1m")
            args = mock_file_ops["reader"].data_in_timeframe.call_args.args
            assert args[1:] == (C.TIME, "1m")

    def test_retry(self, bitcoin: Any) -> None:
        """Ask the network again after a failure, then give up."""
        with patch("hyperdrive.DataSource.sleep"):
            bitcoin.client.get_days.side_effect = [
                HeaderError("too old"),
                SAMPLE_BITCOIN_DAYS.copy(),
            ]
            assert not bitcoin.get_s2f_ratio().empty
            bitcoin.client.get_days.side_effect = HeaderError("too old")
            with pytest.raises(HeaderError, match="too old"):
                bitcoin.get_diff_ribbon(retries=1)

    def test_earlier_name(self) -> None:
        """Answer the scripts that ask for Glassnode, without a login."""
        from hyperdrive.DataSource import BitcoinData, Bitview, Glassnode

        with patch("hyperdrive.Bitcoin.socket.create_connection") as connect:
            glass = Glassnode(use_cookies=True)
        connect.assert_not_called()
        assert isinstance(glass, BitcoinData)
        assert type(glass).get_s2f_ratio is BitcoinData.get_s2f_ratio
        assert type(glass).get_diff_ribbon is BitcoinData.get_diff_ribbon
        assert glass.bitview.client is glass.client
        with patch.object(Bitview, "get_sopr", return_value=SAMPLE_SOPR) as get_sopr:
            assert glass.get_sopr(timeframe="1m", retries=1) is SAMPLE_SOPR
        get_sopr.assert_called_once_with(timeframe="1m", retries=1)


class TestBitview:
    """Unit tests for Bitview class."""

    url = "https://bitview.space/api/series/bulk"

    def test_init(self) -> None:
        """Share the headers of another source, or bring its own."""
        from hyperdrive.DataSource import Bitview

        client = HeaderClient()
        assert Bitview(client).client is client
        assert isinstance(Bitview().client, HeaderClient)

    @responses.activate
    def test_get_sopr(self, bitview: Any) -> None:
        """Keep the finished days that have a value."""
        series = "date,sopr_24h,block_count_cumulative"
        query = {"series": series, "index": "day1", "format": "csv"}
        match = [responses.matchers.query_param_matcher(query)]
        responses.get(self.url, SAMPLE_BITVIEW_SOPR, match=match)
        df = bitview.get_sopr(timeframe="1m")
        assert df.set_index(C.TIME)[C.SOPR].to_dict() == {
            pd.Timestamp("2026-12-20"): 1.0240377,
            pd.Timestamp("2026-12-21"): 0.93882245,
        }
        assert bitview.reader.data_in_timeframe.call_args.args[1:] == (C.TIME, "1m")

    def test_get_sopr_uses_request_timeout(self, bitview: Any) -> None:
        """Bound the request so a stalled connection cannot hang the job."""
        with patch("hyperdrive.DataSource.requests.get") as get:
            get.return_value = MagicMock(ok=True, text=SAMPLE_BITVIEW_SOPR)
            bitview.get_sopr()
        assert get.call_args.kwargs["timeout"] == C.API_TIMEOUT

    @responses.activate
    @pytest.mark.parametrize("blocks", [981_107, 981_114])
    def test_midnight(self, bitview: Any, blocks: int) -> None:
        """Take a day whose last blocks the two sides still count apart."""
        last_day = f"2026-12-21,0.94,{blocks}\n"
        responses.get(self.url, f"date,sopr_24h,block_count_cumulative\n{last_day}")
        assert bitview.get_sopr()[C.SOPR].tolist() == [0.94]

    @responses.activate
    @pytest.mark.parametrize(
        ("last_day", "counted"),
        [
            ("2026-12-21,0.95,981106\n", 981_106),
            ("2026-12-21,,981113\n", 0),
            ("", 0),
        ],
    )
    def test_behind(self, bitview: Any, last_day: str, counted: int) -> None:
        """Refuse a last finished day that lacks blocks, its value, or its row."""
        row = "2026-12-21,0.93882245,981113\n"
        responses.get(self.url, SAMPLE_BITVIEW_SOPR.replace(row, last_day))
        message = f"Bitview has {counted} of the 981113 blocks up to 2026-12-21"
        with pytest.raises(Exception, match=message):
            bitview.get_sopr()

    @responses.activate
    def test_retry(self, bitview: Any) -> None:
        """Ask ten times in nine minutes, also for a caller that wants one try."""
        for _ in range(9):
            responses.get(self.url, status=503)
        responses.get(self.url, SAMPLE_BITVIEW_SOPR)
        with patch("hyperdrive.DataSource.sleep") as sleep:
            assert len(bitview.get_sopr(retries=1)) == 2
        assert [call.args for call in sleep.call_args_list] == [(60,)] * 9

    @responses.activate
    def test_stored_rows_stand_in(
        self, bitview: Any, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Use the rows of an earlier run today when the site is down."""
        responses.get(self.url, status=503)
        stored = pd.DataFrame(
            {C.TIME: ["2026-12-20", "2026-12-21"], C.SOPR: [1.02, 0.94]}
        )
        bitview.reader.load_csv.side_effect = lambda path: stored.copy()
        df = bitview.get_sopr(timeframe="1m", retries=1)
        pd.testing.assert_frame_equal(df, stored)
        assert bitview.reader.data_in_timeframe.call_args.args[1:] == (C.TIME, "1m")
        assert "503" in caplog.text

    @responses.activate
    @pytest.mark.parametrize(
        "stored",
        [
            pd.DataFrame(),
            pd.DataFrame({C.TIME: ["2026-12-19", "2026-12-20"], C.SOPR: [1.0, 1.02]}),
        ],
    )
    def test_no_old_rows(self, bitview: Any, stored: pd.DataFrame) -> None:
        """Fail rather than pass rows from before yesterday off as current."""
        responses.get(self.url, status=503)
        bitview.reader.load_csv.side_effect = lambda path: stored.copy()
        with pytest.raises(Exception, match="Invalid response from Bitview"):
            bitview.get_sopr(retries=1)
        assert len(responses.calls) == 10


# These belong to the Glassnode client that DataSource.py comments out.
# class TestGlassnode:
#     """Unit tests for Glassnode class."""
#
#     def test_init(self, glassnode: Any) -> None:
#         """Test Glassnode initialization."""
#         assert hasattr(glassnode, "base")
#         assert hasattr(glassnode, "version")
#         assert hasattr(glassnode, "token")
#         assert hasattr(glassnode, "provider")
#
#     def test_make_request(
#         self, glassnode: Any, mock_glassnode_api: responses.RequestsMock
#     ) -> None:
#         """Test making API request."""
#         url = "https://api.glassnode.com/v1/metrics/indicators/stock_to_flow_ratio"
#         response = glassnode.make_request(url)
#         assert response.ok
#
#     def test_make_request_uses_request_timeout(self, glassnode: Any) -> None:
#         """Bound Glassnode requests so a stalled connection cannot hang the job."""
#         url = "https://api.glassnode.com/v1/metrics/indicators/stock_to_flow_ratio"
#         with (
#             patch("hyperdrive.DataSource.requests.get") as get,
#             patch("hyperdrive.DataSource.sleep"),
#         ):
#             glassnode.make_request(url)
#
#         assert get.call_args.kwargs["timeout"] == C.API_TIMEOUT
#
#     def test_get_s2f_ratio(
#         self,
#         glassnode: Any,
#         mock_glassnode_api: responses.RequestsMock,
#         mock_file_ops: dict[str, MagicMock],
#     ) -> None:
#         """Test getting S2F ratio from Glassnode API."""
#         mock_file_ops["reader"].data_in_timeframe.side_effect = lambda df, col, tf: df
#         df = glassnode.get_s2f_ratio(timeframe="1y")
#         # Returns data from the mock
#         assert isinstance(df, pd.DataFrame)
#
#     def test_get_diff_ribbon(
#         self,
#         glassnode: Any,
#         mock_glassnode_api: responses.RequestsMock,
#         mock_file_ops: dict[str, MagicMock],
#     ) -> None:
#         """Test getting difficulty ribbon from Glassnode API."""
#         mock_file_ops["reader"].data_in_timeframe.side_effect = lambda df, col, tf: df
#         df = glassnode.get_diff_ribbon(timeframe="1y")
#         assert isinstance(df, pd.DataFrame)
#
#     def test_get_sopr(
#         self,
#         glassnode: Any,
#         mock_glassnode_api: responses.RequestsMock,
#         mock_file_ops: dict[str, MagicMock],
#     ) -> None:
#         """Test getting SOPR from Glassnode API."""
#         mock_file_ops["reader"].data_in_timeframe.side_effect = lambda df, col, tf: df
#         df = glassnode.get_sopr(timeframe="1y")
#         assert isinstance(df, pd.DataFrame)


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
        """Test a day without bars is skipped and later days are still requested."""

        class Bar:
            def __init__(self, timestamp: int) -> None:
                self.open = self.high = self.low = self.close = 1.0
                self.volume = 10.0
                self.vwap = 1.0
                self.timestamp = timestamp
                self.transactions = 1

        dates = polygon.traveller.dates_in_range("3d")
        requested: list[str] = []

        def get_aggs(*args: Any, from_: str, **kwargs: Any) -> list[Bar]:
            requested.append(from_)
            if from_ == dates[1]:
                return []  # what massive returns for a day without bars
            # 17:00 UTC falls on the same date in New York
            bar_time = datetime.strptime(from_, C.DATE_FMT).replace(hour=17, tzinfo=UTC)
            return [Bar(int(bar_time.timestamp() * 1000))]

        polygon.client.get_aggs = get_aggs
        polygon.obey_free_limit = MagicMock()

        dfs = list(polygon.get_intraday(symbol="AAPL", timeframe="3d"))

        assert requested == dates
        assert [df[C.TIME].dt.strftime(C.DATE_FMT).tolist() for df in dfs] == [
            [dates[0]],
            [dates[2]],
        ]

    def test_get_intraday_retries_a_failed_request(
        self, polygon: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test a date is requested again, within the rate limit, when it fails."""
        monkeypatch.setattr("hyperdrive.DataSource.sleep", lambda delay: None)
        polygon.obey_free_limit = MagicMock()
        polygon.traveller.dates_in_range = lambda timeframe: [
            "2024-03-11",
            "2024-03-12",
        ]
        get_aggs = polygon.client.get_aggs
        get_aggs.side_effect = [ConnectionError("reset"), [], []]

        assert list(polygon.get_intraday(symbol="AAPL")) == []

        requested = [request.kwargs["from_"] for request in get_aggs.call_args_list]
        assert requested == ["2024-03-11", "2024-03-11", "2024-03-12"]
        assert polygon.obey_free_limit.call_count == 3

    def test_get_intraday_raises_when_a_date_keeps_failing(
        self, polygon: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test an outage is not taken for a run of holidays."""
        monkeypatch.setattr("hyperdrive.DataSource.sleep", lambda delay: None)
        polygon.obey_free_limit = MagicMock()
        polygon.client.get_aggs.side_effect = ConnectionError("reset")

        with pytest.raises(ConnectionError):
            list(polygon.get_intraday(symbol="AAPL", timeframe="2d"))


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

        with patch("hyperdrive.DataSource.requests.get", return_value=response) as get:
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
                "hyperdrive.DataSource.requests.get", side_effect=[first, second]
            ) as get,
            pytest.raises(ValueError, match="repeated page token"),
        ):
            alpaca_data.get_ohlc(symbol="AAPL", timeframe="1m", retries=1)

        assert get.call_count == 2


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


class TestLaborStatsExtended:
    """Extended tests for LaborStats class."""

    def test_get_unemployment_rate(
        self,
        labor_stats: Any,
        mock_bls_api: responses.RequestsMock,
        mock_file_ops: dict[str, MagicMock],
    ) -> None:
        """Test getting unemployment rate."""
        mock_file_ops["reader"].data_in_timeframe.side_effect = lambda df, col, tf: df
        df = labor_stats.get_unemployment_rate(timeframe="1y")
        assert C.TIME in df.columns
        assert C.UN_RATE in df.columns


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
    monkeypatch.setattr("hyperdrive.DataSource.sleep", steps.append)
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


def test_bls_requests_both_years(
    labor_stats: Any, mock_bls_api: responses.RequestsMock
) -> None:
    """Request both years and save distinct unemployment months across New Year."""
    january = datetime(2027, 1, 15, tzinfo=UTC)
    with patch("hyperdrive.TimeMachine.datetime") as clock:
        clock.now.side_effect = january.astimezone
        mock_bls_api.replace(
            responses.POST,
            "https://api.bls.gov/publicAPI/v2/timeseries/data",
            json={
                "status": "REQUEST_SUCCEEDED",
                "Results": {
                    "series": [
                        {
                            "data": [
                                {"year": "2026", "period": "M12", "value": "4.5"},
                                {"year": "2027", "period": "M01", "value": "4.6"},
                            ]
                        }
                    ]
                },
            },
        )
        labor_stats.reader = FileReader()
        labor_stats.reader.load_csv = MagicMock(return_value=pd.DataFrame())
        labor_stats.save_unemployment_rate(timeframe="2m", retries=1)

    body = mock_bls_api.calls[0].request.body
    params = parse_qs(body.decode() if isinstance(body, bytes) else str(body))
    assert params["startyear"] == ["2026"]
    assert params["endyear"] == ["2027"]
    _, saved = labor_stats.writer.update_csv.call_args.args
    assert saved.to_dict("list") == {
        C.TIME: ["2026-12", "2027-01"],
        C.UN_RATE: [4.5, 4.6],
    }
