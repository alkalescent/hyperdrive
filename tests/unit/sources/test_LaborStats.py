"""Tests for the unemployment rate from the Bureau of Labor Statistics."""

from collections.abc import Generator
from datetime import UTC, datetime
from typing import Any
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs

import pandas as pd
import pytest
import responses

from hyperdrive import Constants as C
from hyperdrive.FileOps import FileReader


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
            "hyperdrive.sources.LaborStats.requests.post", return_value=response
        ) as post:
            labor_stats.get_unemployment_rate(timeframe="2y", retries=1)

        assert post.call_args.kwargs["timeout"] == C.API_TIMEOUT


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
