"""On-chain metrics from Bitview."""

import logging
from io import StringIO
from time import time
from typing import Any

import pandas as pd
import requests

from .. import Constants as C
from ..Bitcoin import DAY, HeaderClient
from ..DataSource import MarketData

LOGGER = logging.getLogger(__name__)
# Bitview promises no uptime and the scripts ask once or twice, so a call keeps
# trying for nine minutes.
BITVIEW_TRIES = 10
BITVIEW_DELAY = 60
BITVIEW_MAX_LAG = 6  # blocks, about an hour


class Bitview(MarketData):
    """Market data provider for Bitview, a free server of on-chain metrics.

    It needs no account or key. Its data is under CC BY 4.0, which allows
    commercial use and asks for credit where the data is published again:
    https://bitview.space/terms/
    """

    def __init__(self, client: HeaderClient | None = None) -> None:
        """Initialize the Bitview data provider.

        Args:
            client: Source of the chain's length (default: a new one).
        """
        super().__init__()
        self.base = "https://bitview.space/api"
        self.client = client or HeaderClient()
        self.provider = "bitview"

    def get_sopr(self, timeframe: str = "max", **kwargs: Any) -> pd.DataFrame:
        """Get the daily Spent Output Profit Ratio.

        The site promises no uptime, so when it is down or behind the chain the
        stored rows stand in, as long as an earlier run today brought them up to
        yesterday.

        Args:
            timeframe: Time range for data (default: "max").
            **kwargs: Additional arguments.

        Returns:
            DataFrame with SOPR history, one row per finished UTC day.

        Raises:
            Exception: If neither Bitview nor the stored file covers yesterday.
        """

        def _get_sopr(timeframe: str) -> pd.DataFrame:
            day, blocks = self.client.get_days()[[C.TIME, C.BLOCKS]].iloc[-1]
            response = requests.get(
                f"{self.base}/series/bulk",
                params={
                    "series": "date,sopr_24h,block_count_cumulative",
                    "index": "day1",
                    "format": "csv",
                },
                timeout=C.API_TIMEOUT,
            )
            if not response.ok:
                raise Exception(
                    "Invalid response from Bitview for SOPR",
                    response.status_code,
                    response.text[:200],
                )

            # Each value covers the 24 hours before the last block counted, so a
            # server that is hours behind gives another value for the same day.
            df = pd.read_csv(StringIO(response.text), parse_dates=["date"]).dropna()
            counted = df.loc[df["date"] == day, "block_count_cumulative"].sum()
            if counted < blocks - BITVIEW_MAX_LAG:
                raise Exception(
                    f"Bitview has {counted:.0f} of the {blocks} blocks up to "
                    f"{day.date()}."
                )

            df = self.standardize_sopr(df[df["date"] <= day])
            return self.reader.data_in_timeframe(df, C.TIME, timeframe)

        kwargs["retries"] = max(kwargs.get("retries", 0), BITVIEW_TRIES)
        kwargs["delay"] = max(kwargs.get("delay", 0), BITVIEW_DELAY)
        try:
            return self.try_again(func=_get_sopr, timeframe=timeframe, **kwargs)
        except Exception as e:
            stored = self.reader.load_csv(self.finder.get_sopr_path())
            yesterday = pd.Timestamp((time() // DAY - 1) * DAY, unit="s")
            if stored.empty or pd.to_datetime(stored[C.TIME]).max() < yesterday:
                raise
            LOGGER.warning("Bitview has no current SOPR, so stored rows stand: %s", e)
            return self.reader.data_in_timeframe(stored, C.TIME, timeframe)
