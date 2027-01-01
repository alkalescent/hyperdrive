"""Tests for the on-chain metrics from Bitview."""

from collections.abc import Generator
from datetime import UTC, datetime
from typing import Any
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import responses

from hyperdrive import Constants as C
from hyperdrive.Bitcoin import HeaderClient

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
        patch("hyperdrive.sources.Bitview.time", return_value=BITVIEW_NOW),
        patch("hyperdrive.DataSource.sleep"),
    ):
        yield source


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
        with patch("hyperdrive.sources.Bitview.requests.get") as get:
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
