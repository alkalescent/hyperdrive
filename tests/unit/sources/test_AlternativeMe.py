"""Tests for the Crypto Fear and Greed index from alternative.me."""

from typing import Any
from unittest.mock import MagicMock

import pandas as pd
import pytest
import responses

from hyperdrive import Constants as C

URL = "https://api.alternative.me/fng/"


@pytest.fixture
def alternative_me(mock_file_ops: dict[str, MagicMock]) -> Any:
    """Create AlternativeMe instance with mocked dependencies."""
    from hyperdrive.DataSource import AlternativeMe

    return AlternativeMe()


@responses.activate
def test_get_fear_greed(alternative_me: Any) -> None:
    """Test every day is requested, and comes back from old to new."""
    newest = {
        "value": "19",
        "value_classification": "Extreme Fear",
        "timestamp": "1798761600",
        "time_until_update": "49794",
    }
    oldest = {
        "value": "30",
        "value_classification": "Fear",
        "timestamp": "1517443200",
    }
    reply = {"name": "Fear and Greed Index", "data": [newest, oldest]}
    responses.get(URL, json={**reply, "metadata": {"error": None}})

    df = alternative_me.get_fear_greed(timeframe="10y")

    assert responses.calls[0].request.url == f"{URL}?limit=0"
    assert df.to_dict("list") == {
        C.TIME: [pd.Timestamp("2018-02-01"), pd.Timestamp("2027-01-01")],
        C.FEAR_GREED: [30, 19],
    }
    args = alternative_me.reader.data_in_timeframe.call_args.args
    assert args[1:] == (C.TIME, "10y")


@responses.activate
def test_get_fear_greed_without_an_answer(alternative_me: Any) -> None:
    """Test a failed request raises with the reason."""
    responses.get(URL, status=503, body="closed for a day")
    with pytest.raises(Exception, match="503.*closed for a day"):
        alternative_me.get_fear_greed(retries=1)


def test_get_cached_fear_greed(mock_file_ops: dict[str, MagicMock]) -> None:
    """Test MarketData reads the stored index."""
    from hyperdrive.DataSource import MarketData

    stored = pd.DataFrame({C.TIME: ["2026-12-31"], C.FEAR_GREED: [19]})
    mock_file_ops["reader"].load_csv.return_value = stored

    assert MarketData().get_fear_greed().equals(stored)
    path = C.PathFinder().get_fear_greed_path()
    mock_file_ops["reader"].load_csv.assert_called_once_with(path)
