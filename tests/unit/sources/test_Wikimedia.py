"""Tests for the page views of Wikipedia articles from Wikimedia."""

import re
from collections.abc import Generator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import responses

from hyperdrive import Constants as C
from hyperdrive.FileOps import FileReader

ANY_ARTICLE = re.compile("https://wikimedia.org/.*")


def get_reply(views: dict[str, int]) -> dict[str, list[dict[str, Any]]]:
    """Build Wikimedia's reply for the views of each day."""
    return {
        "items": [
            {
                "project": "en.wikipedia",
                "article": "AT&T",
                "granularity": "daily",
                "timestamp": f"{day}00",
                "access": "all-access",
                "agent": "user",
                "views": count,
            }
            for day, count in views.items()
        ]
    }


@pytest.fixture
def mock_wikimedia_api(
    mock_env_vars: None,
) -> Generator[responses.RequestsMock, None, None]:
    """Mock Wikimedia's page views API."""
    with responses.RequestsMock() as rsps:
        rsps.add(
            responses.GET,
            ANY_ARTICLE,
            json=get_reply({"20261229": 3548, "20261231": 3699}),
        )
        yield rsps


@pytest.fixture
def wikimedia(mock_file_ops: dict[str, MagicMock]) -> Any:
    """Create Wikimedia instance with mocked dependencies."""
    from hyperdrive.DataSource import Wikimedia

    return Wikimedia()


class TestWikimedia:
    """Unit tests for Wikimedia class."""

    def test_get_page_views(
        self, wikimedia: Any, mock_wikimedia_api: responses.RequestsMock
    ) -> None:
        """Test the days and views come back in the columns of this library."""
        df = wikimedia.get_page_views("AT&T", start="2026-12-29", end="2026-12-31")

        expected = pd.DataFrame(
            {
                C.TIME: pd.to_datetime(["2026-12-29", "2026-12-31"]),
                C.VIEWS: [3548, 3699],
            }
        )
        pd.testing.assert_frame_equal(df, expected, check_dtype=False)

    def test_get_page_views_request(
        self, wikimedia: Any, mock_wikimedia_api: responses.RequestsMock
    ) -> None:
        """Test a title is escaped, and the program named without a contact."""
        wikimedia.get_page_views("AT&T Inc.", start="2026-12-29", end="2026-12-31")

        request = mock_wikimedia_api.calls[0].request
        assert request.url == (
            "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
            "en.wikipedia/all-access/user/AT%26T_Inc./daily/20261229/20261231"
        )
        assert re.fullmatch(r"hyperdrive/[\w.+]+", str(request.headers["User-Agent"]))

    def test_get_page_views_timeframe(
        self, wikimedia: Any, mock_wikimedia_api: responses.RequestsMock
    ) -> None:
        """Test a timeframe ends with the last day that is over."""
        with patch("hyperdrive.TimeMachine.datetime") as clock:
            clock.now.side_effect = datetime(2027, 1, 1, 15, tzinfo=UTC).astimezone
            wikimedia.get_page_views("Bitcoin", timeframe="3d")

        url = str(mock_wikimedia_api.calls[0].request.url)
        assert url.endswith("/Bitcoin/daily/20261229/20261231")

    def test_get_page_views_of_an_unknown_article(
        self, wikimedia: Any, mock_wikimedia_api: responses.RequestsMock
    ) -> None:
        """Test a title without views raises with Wikimedia's reason."""
        mock_wikimedia_api.replace(
            responses.GET,
            ANY_ARTICLE,
            status=404,
            json={"detail": "we either do not have data for those date(s)"},
        )

        with pytest.raises(Exception, match="Aple Inc.*404.*do not have data"):
            wikimedia.get_page_views("Aple Inc.", retries=1)

    def test_get_page_views_keeps_the_rate_limit(
        self, wikimedia: Any, mock_wikimedia_api: responses.RequestsMock
    ) -> None:
        """Test a second request waits for its turn."""
        with (
            patch("hyperdrive.DataSource.time", return_value=100.0),
            patch("hyperdrive.DataSource.sleep") as sleep,
        ):
            wikimedia.get_page_views("Bitcoin")
            sleep.assert_not_called()
            wikimedia.get_page_views("Ethereum")

        sleep.assert_called_once_with(C.WIKI_FREE_DELAY)

    def test_save_page_views(
        self,
        wikimedia: Any,
        mock_wikimedia_api: responses.RequestsMock,
        tmp_path: Path,
    ) -> None:
        """Test new days join the stored ones, and a changed day is replaced."""
        path = tmp_path / "views.csv"
        wikimedia.finder.get_page_views_path = lambda article: str(path)
        wikimedia.reader = FileReader()
        wikimedia.reader.load_csv = MagicMock(
            return_value=pd.DataFrame(
                {C.TIME: ["2026-12-28", "2026-12-29"], C.VIEWS: [3332, 1]}
            )
        )
        wikimedia.writer.update_csv.side_effect = lambda name, df: df.to_csv(name)

        assert wikimedia.save_page_views(article="AT&T", timeframe="3d") == str(path)

        _, saved = wikimedia.writer.update_csv.call_args.args
        assert saved.to_dict("list") == {
            C.TIME: ["2026-12-28", "2026-12-29", "2026-12-31"],
            C.VIEWS: [3332, 3548, 3699],
        }


def test_get_cached_page_views(mock_file_ops: dict[str, MagicMock]) -> None:
    """Test MarketData reads the stored views of an article."""
    from hyperdrive.DataSource import MarketData

    stored = pd.DataFrame({C.TIME: ["2026-12-31"], C.VIEWS: [3699]})
    mock_file_ops["reader"].load_csv.return_value = stored

    df = MarketData().get_page_views("AT&T")

    path = C.PathFinder().get_page_views_path("AT&T")
    mock_file_ops["reader"].load_csv.assert_called_once_with(path)
    assert df.equals(stored)
