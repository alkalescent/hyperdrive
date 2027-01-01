"""Fixtures for MarketData and its providers, which reach no network."""

from collections.abc import Generator
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import responses
from market_samples import (
    SAMPLE_DIVIDENDS,
    SAMPLE_OHLC,
    SAMPLE_OHLC_TIMESTAMPS,
    SAMPLE_SPLITS,
)

from hyperdrive import Constants as C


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
        reader.store = store
        reader.data_in_timeframe.side_effect = lambda df, col, tf: df
        # Return the input df unchanged for update_df
        reader.update_df.side_effect = lambda f, df, *args, **kwargs: df

        # Configure store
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
    with patch("hyperdrive.sources.Polygon.RESTClient") as MockClient:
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
def polygon(mock_file_ops: dict[str, MagicMock], mock_polygon_client: MagicMock) -> Any:
    """Create Polygon instance with mocked dependencies."""
    from hyperdrive.DataSource import Polygon

    poly = Polygon()
    poly.reader = mock_file_ops["reader"]
    poly.writer = mock_file_ops["writer"]
    return poly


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
