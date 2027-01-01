"""Metrics worked out from Bitcoin's block headers."""

from typing import Any

import numpy as np
import pandas as pd

from .. import Constants as C
from ..Bitcoin import (
    HALVING_BLOCKS,
    HASHES_PER_DIFFICULTY,
    HeaderClient,
    get_difficulty,
    get_supply,
)
from ..DataSource import MarketData

# The stock-to-flow price model: exp(-1.84) * (stock / flow) ** 3.36, where the
# stock leaves out a million lost coins and the flow is the last 365 days' issue.
S2F_LOST_COINS = 1_000_000
S2F_INTERCEPT = -1.84
S2F_EXPONENT = 3.36


class BitcoinData(MarketData):
    """Market data provider for metrics that follow from Bitcoin's block headers."""

    def __init__(self) -> None:
        """Initialize the provider without contacting the network."""
        super().__init__()
        self.client = HeaderClient()
        self.provider = "bitcoin"

    def get_s2f_ratio(self, timeframe: str = "max", **kwargs: Any) -> pd.DataFrame:
        """Compute the stock-to-flow model price and the wait for the next halving.

        Args:
            timeframe: Time range for data (default: "max").
            **kwargs: Additional arguments.

        Returns:
            DataFrame with S2F ratio history, one row per finished UTC day. RATIO
            holds the model's price in dollars, and HALVING the days from the end
            of the row's day to the day of the halving.

        Raises:
            HeaderError: If no source has current block headers.
        """

        def _get_s2f_ratio(timeframe: str) -> pd.DataFrame:
            df = self.client.get_days()
            days, blocks = df[C.TIME], df[C.BLOCKS]

            supply = get_supply(blocks)
            stock_to_flow = (supply - S2F_LOST_COINS) / supply.diff(365)
            df[C.RATIO] = np.exp(S2F_INTERCEPT) * stock_to_flow**S2F_EXPONENT

            # The next halving's day is an estimate, at the pace of the last 365
            # days. The days of the earlier ones are known.
            height = blocks - 1
            blocks_left = HALVING_BLOCKS - height.iloc[-1] % HALVING_BLOCKS
            pace = blocks.diff(365).iloc[-1] / 365
            days_left = pd.Timedelta(days=np.ceil(blocks_left / pace))
            halvings = days.where((height // HALVING_BLOCKS).diff() > 0)
            next_halving = halvings.shift(-1).bfill().fillna(days.iloc[-1] + days_left)
            df[C.HALVING] = (next_halving - days).dt.days - 1

            df = df[[C.TIME, C.HALVING, C.RATIO]].dropna()
            return self.reader.data_in_timeframe(df, C.TIME, timeframe)

        return self.try_again(func=_get_s2f_ratio, timeframe=timeframe, **kwargs)

    def get_diff_ribbon(self, timeframe: str = "max", **kwargs: Any) -> pd.DataFrame:
        """Compute the moving averages of mining difficulty.

        Args:
            timeframe: Time range for data (default: "max").
            **kwargs: Additional arguments.

        Returns:
            DataFrame with difficulty moving averages, one row per finished UTC day,
            in the hashes a block takes on average.

        Raises:
            HeaderError: If no source has current block headers.
        """

        def _get_diff_ribbon(timeframe: str) -> pd.DataFrame:
            df = self.client.get_days()
            difficulty = df[C.BITS].map(get_difficulty) * HASHES_PER_DIFFICULTY
            for column in C.MAs:
                window = int(column.removeprefix("MA"))
                df[column] = self.calculator.roll(difficulty, window)
            df = df[[C.TIME, *C.MAs]].dropna()
            return self.reader.data_in_timeframe(df, C.TIME, timeframe)

        return self.try_again(func=_get_diff_ribbon, timeframe=timeframe, **kwargs)
