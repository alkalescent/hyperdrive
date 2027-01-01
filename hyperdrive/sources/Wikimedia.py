"""Daily page views of Wikipedia articles from Wikimedia."""

from typing import Any
from urllib.parse import quote

import pandas as pd
import requests

from .. import Constants as C
from .. import __version__
from ..DataSource import MarketData
from ..TimeMachine import FlexibleDate


class Wikimedia(MarketData):
    """Market data provider for Wikimedia's page views of the English Wikipedia.

    It needs no account or key, and its data is in the public domain (CC0 1.0):
    https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/
    """

    def __init__(self) -> None:
        """Initialize the Wikimedia data provider."""
        super().__init__()
        self.base = "https://wikimedia.org/api/rest_v1"
        self.free = True
        self.provider = "wikimedia"

    def get_page_views(
        self,
        article: str,
        timeframe: str = "max",
        start: FlexibleDate | None = None,
        end: FlexibleDate | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        """Fetch how often people opened an article, per UTC day since July 2015.

        Views by known bots are left out, and so are views through a redirect, such
        as an article's former title. A day that Wikimedia has no number for has no
        row. The number of a day is complete only after that day has ended.

        Args:
            article: Title of the article, as in "Apple Inc.".
            timeframe: Time range for data (default: "max").
            start: First day, in place of the start of the timeframe.
            end: Last day, in place of yesterday.
            **kwargs: Additional arguments.

        Returns:
            DataFrame with [TIME, VIEWS] columns.

        Raises:
            Exception: If the request fails, or the article has no views in the
                range, as with a misspelled title.
        """

        def _get_page_views(
            article: str,
            timeframe: str,
            start: FlexibleDate | None,
            end: FlexibleDate | None,
        ) -> pd.DataFrame:
            first, last = self.traveller.convert_dates(timeframe)
            days = [
                self.traveller.convert_date(day).replace("-", "")
                for day in (start or first, end or last)
            ]
            title = quote(article.replace(" ", "_"), safe="")
            parts = [self.base, "metrics", "pageviews", "per-article", "en.wikipedia"]
            url = "/".join([*parts, "all-access", "user", title, "daily", *days])

            self.obey_free_limit(C.WIKI_FREE_DELAY)
            response = requests.get(
                url,
                headers={"User-Agent": f"hyperdrive/{__version__}"},
                timeout=C.API_TIMEOUT,
            )
            self.log_api_call_time()
            if not response.ok:
                raise Exception(
                    f"Invalid response from Wikimedia for {article}",
                    response.status_code,
                    response.text[:200],
                )

            mapping = {"timestamp": C.TIME, "views": C.VIEWS}
            df = pd.DataFrame(response.json()["items"])[list(mapping)]
            df = df.rename(columns=mapping)
            df[C.TIME] = pd.to_datetime(df[C.TIME], format="%Y%m%d00")
            return df

        return self.try_again(
            func=_get_page_views,
            article=article,
            timeframe=timeframe,
            start=start,
            end=end,
            **kwargs,
        )
