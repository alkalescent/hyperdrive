"""The Crypto Fear and Greed index from alternative.me."""

from typing import Any

import pandas as pd
import requests

from .. import Constants as C
from .. import __version__
from ..DataSource import MarketData


class AlternativeMe(MarketData):
    """Market data provider for alternative.me's Crypto Fear and Greed index.

    It needs no account or key. Commercial use is allowed with the source named right
    next to any display of the data: https://alternative.me/crypto/fear-and-greed-index/
    """

    def __init__(self) -> None:
        """Initialize the alternative.me data provider."""
        super().__init__()
        self.base = "https://api.alternative.me"
        self.provider = "alternative.me"

    def get_fear_greed(self, timeframe: str = "max", **kwargs: Any) -> pd.DataFrame:
        """Fetch the daily index of Bitcoin's market mood since February 2018.

        Half of its weight comes from Bitcoin's own volatility, momentum, and volume.
        A few days are missing at the source.

        Args:
            timeframe: Time range for data (default: "max").
            **kwargs: Additional arguments.

        Returns:
            DataFrame with [TIME, FEAR_GREED] columns from old to new. TIME is the
            midnight in UTC at the start of the day.

        Raises:
            Exception: If the request fails.
        """

        def _get_fear_greed(timeframe: str) -> pd.DataFrame:
            response = requests.get(
                f"{self.base}/fng/",
                params={"limit": 0},  # every day
                headers={"User-Agent": f"hyperdrive/{__version__}"},
                timeout=C.API_TIMEOUT,
            )
            if not response.ok:
                raise Exception(
                    "Invalid response from alternative.me for the index",
                    response.status_code,
                    response.text[:200],
                )

            mapping = {"timestamp": C.TIME, "value": C.FEAR_GREED}
            df = pd.DataFrame(response.json()["data"])[list(mapping)].astype(int)
            df = df.rename(columns=mapping)
            df[C.TIME] = pd.to_datetime(df[C.TIME], unit="s")
            df = df.sort_values(C.TIME, ignore_index=True)
            return self.reader.data_in_timeframe(df, C.TIME, timeframe)

        return self.try_again(func=_get_fear_greed, timeframe=timeframe, **kwargs)
