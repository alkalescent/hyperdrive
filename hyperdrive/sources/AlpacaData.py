"""Stock and coin prices from Alpaca."""

import os
from typing import Any

import pandas as pd
import requests

from .. import Constants as C
from ..DataSource import MarketData


class AlpacaData(MarketData):
    """Market data provider for Alpaca API."""

    def __init__(
        self,
        token: str | None = None,
        secret: str | None = None,
        free: bool = True,
        paper: bool = False,
    ) -> None:
        """Initialize the Alpaca data provider.

        Args:
            token: API key (default: from ALPACA env var).
            secret: API secret (default: from ALPACA_SECRET env var).
            free: Use free tier rate limits (default: True).
            paper: Use paper trading credentials (default: False).

        Raises:
            Exception: If credentials are missing.
        """
        super().__init__()
        token = token or os.environ.get("ALPACA")
        secret = secret or os.environ.get("ALPACA_SECRET")
        self.base = "https://data.alpaca.markets"
        if paper or C.TEST:
            token = os.environ.get("ALPACA_PAPER")
            secret = os.environ.get("ALPACA_PAPER_SECRET")
        if not (token and secret):
            raise Exception("missing Alpaca credentials")
        self.token = token
        self.secret = secret
        self.provider = "alpaca"
        self.free = free

    def get_ohlc(
        self, symbol: str = "", timeframe: str = "max", **kwargs: Any
    ) -> pd.DataFrame:
        """Fetch OHLC data from Alpaca API.

        Args:
            symbol: The stock/crypto symbol.
            timeframe: Time range for data (default: "max").
            **kwargs: Additional arguments.

        Returns:
            DataFrame with OHLC price history.

        Raises:
            Exception: If API request fails.
        """

        def _get_ohlc(symbol: str, timeframe: str = "max") -> pd.DataFrame:
            is_crypto = symbol in C.ALPC_CRYPTO_SYMBOLS
            version = "v1beta3" if is_crypto else "v2"
            page_token = None
            start, _ = self.traveller.convert_dates(timeframe)
            parts = [
                self.base,
                version,
                "crypto/us" if is_crypto else "stocks",
                "bars",
            ]
            url = "/".join(parts)
            pre_params: dict[str, Any] = {
                "symbols": symbol,
                "timeframe": "1D",
                "start": start,
                # An explicit end is omitted deliberately. Alpaca requires it to be
                # at least 15 minutes behind current UTC, formatted 2025-01-01T00:00:00Z.
                "limit": 10000,
            } | ({} if is_crypto else {"adjustment": "all"})
            headers = {
                "APCA-API-KEY-ID": self.token,
                "APCA-API-SECRET-KEY": self.secret,
            }
            results: list[dict[str, Any]] = []
            seen_page_tokens: set[str] = set()
            while True:
                self.obey_free_limit(C.ALPACA_FREE_DELAY)
                try:
                    post_params = {"page_token": page_token} if page_token else {}
                    params = pre_params | post_params
                    response = requests.get(
                        url, params, headers=headers, timeout=C.API_TIMEOUT
                    )
                    if not response.ok:
                        raise Exception(
                            "Invalid response from Alpaca for OHLC",
                            response.status_code,
                            response.text,
                        )
                    data = response.json()
                    if data.get("bars") and data["bars"].get(symbol):
                        results += data["bars"][symbol]
                finally:
                    self.log_api_call_time()
                next_page_token = data.get("next_page_token")
                if next_page_token:
                    if next_page_token in seen_page_tokens:
                        raise ValueError(
                            f"Alpaca repeated page token for {symbol}: "
                            f"{next_page_token}"
                        )
                    seen_page_tokens.add(next_page_token)
                    page_token = next_page_token
                else:
                    break
            df = pd.DataFrame(results)
            columns = {
                "t": "date",
                "o": "open",
                "h": "high",
                "l": "low",
                "c": "close",
                "v": "volume",
                "vw": "average",
                "n": "trades",
            }
            df = df.rename(columns=columns)
            # The day of a coin starts at midnight UTC, that of a stock in New York.
            zone = "UTC" if is_crypto else C.TZ
            days = (
                pd.to_datetime(df["date"])
                .dt.tz_convert(zone)
                .dt.tz_localize(None)
                .dt.normalize()
            )
            df["date"] = days
            storage_symbol = C.ALPC_TO_POLY_CRYPTO.get(symbol, symbol)
            df = self.standardize_ohlc(storage_symbol, df)
            if not is_crypto:
                df = self._drop_unreturned(df, days)
            return self.reader.data_in_timeframe(df, C.TIME, timeframe)

        return self.try_again(
            func=_get_ohlc, symbol=symbol, timeframe=timeframe, **kwargs
        )

    def save_ohlc(self, **kwargs: Any) -> str | None:
        """Save OHLC data, converting Alpaca crypto symbols to Polygon format.

        Overrides base save_ohlc to convert Alpaca crypto symbols
        (e.g., 'BTC/USD') to Polygon format (e.g., 'X%3ABTCUSD')
        for S3-safe file paths.

        Args:
            **kwargs: Must include 'symbol'. Other args passed to parent.

        Returns:
            Path to saved file, or None if save failed.
        """
        storage_symbol = C.ALPC_TO_POLY_CRYPTO.get(kwargs["symbol"], kwargs["symbol"])
        return self._save_ohlc(storage_symbol, **kwargs)
