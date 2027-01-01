"""The unemployment rate from the Bureau of Labor Statistics."""

import os
from typing import Any

import pandas as pd
import requests

from .. import Constants as C
from ..DataSource import MarketData


class LaborStats(MarketData):
    """Market data provider for Bureau of Labor Statistics API."""

    def __init__(self) -> None:
        """Initialize the BLS data provider."""
        super().__init__()
        self.base = "https://api.bls.gov"
        self.version = "v2"
        self.token = os.environ.get("BLS")
        self.provider = "bls"

    def get_unemployment_rate(
        self, timeframe: str = "max", **kwargs: Any
    ) -> pd.DataFrame:
        """Fetch unemployment rate from BLS API.

        Args:
            timeframe: Time range for data (default: "max").
            **kwargs: Additional arguments.

        Returns:
            DataFrame with unemployment rate history.

        Raises:
            Exception: If API request fails.
        """

        def _get_unemployment_rate(timeframe: str) -> pd.DataFrame:
            start, end = self.traveller.convert_dates(timeframe, "%Y")

            parts = [self.base, "publicAPI", self.version, "timeseries", "data"]
            url = "/".join(parts)
            params = {
                "registrationkey": self.token,
                "startyear": start,
                "endyear": end,
                "seriesid": "LNS14000000",
            }

            response = requests.post(url, data=params, timeout=C.API_TIMEOUT)

            if not response.ok or response.json()["status"] != "REQUEST_SUCCEEDED":
                text = response.text
                if self.token:
                    # BLS repeats a key it refuses, and jobs print this error
                    text = text.replace(self.token, "***")
                raise Exception(
                    "Invalid response from BLS for unemployment rate",
                    response.status_code,
                    text,
                )

            data = response.json()["Results"]["series"][0]["data"]
            # A month that BLS did not survey has the value "-"
            df = pd.DataFrame([month for month in data if month["value"] != "-"])
            df["time"] = df["year"] + "-" + df["period"].str.slice(start=1)

            df = self.standardize_unemployment(df)
            return self.reader.data_in_timeframe(df, C.TIME, timeframe)

        return self.try_again(
            func=_get_unemployment_rate, timeframe=timeframe, **kwargs
        )
