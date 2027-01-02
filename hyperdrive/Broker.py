"""Robinhood brokerage integration for portfolio management."""

import os
from typing import Any

import pandas as pd
from dotenv import find_dotenv, load_dotenv

from . import Constants as C
from .Constants import PathFinder
from .DataSource import MarketData
from .FileOps import FileReader, FileWriter
from .Utils import extra

with extra("trade"):
    import pyotp
    import robin_stocks.robinhood as rh
    from robin_stocks.robinhood import urls

_market: MarketData | None = None


def market() -> MarketData:
    """Return the shared market-data helper used for retries."""
    global _market
    if _market:
        return _market
    _market = MarketData()
    return _market


class Robinhood:
    """Robinhood brokerage client for portfolio operations.

    Handles authentication and provides methods for retrieving
    historical data, holdings, and portfolio symbols.

    Attributes:
        api: The robin_stocks Robinhood API module.
        writer: FileWriter instance for saving data.
        reader: FileReader instance for loading data.
        finder: PathFinder instance for path resolution.
    """

    def __init__(
        self,
        usr: str | None = None,
        pwd: str | None = None,
        mfa: str | None = None,
    ) -> None:
        """Initialize and authenticate with Robinhood.

        Args:
            usr: Robinhood username. Defaults to RH_USERNAME env var.
            pwd: Robinhood password. Defaults to RH_PASSWORD env var.
            mfa: MFA code. Defaults to generated code from RH_2FA env var.
        """
        # Authentication
        load_dotenv(find_dotenv("config.env"))

        username = usr or os.environ["RH_USERNAME"]
        password = pwd or os.environ["RH_PASSWORD"]
        mfa_code = mfa or pyotp.TOTP(os.environ["RH_2FA"]).now()

        rh.login(username, password, mfa_code=mfa_code)
        self.api = rh
        self.writer = FileWriter()
        self.reader = FileReader()
        self.finder = PathFinder()

    def flatten(self, xxs: list[list[Any]]) -> list[Any]:
        """Flatten a 2D list into a 1D list.

        Args:
            xxs: A list of lists to flatten.

        Returns:
            A single flattened list.
        """
        return [x for xs in xxs for x in xs]

    def get_hists(
        self,
        symbols: list[str],
        span: str = "year",
        interval: str = "day",
        save: bool = False,
    ) -> pd.DataFrame:
        """Get historical price data for multiple symbols.

        Args:
            symbols: List of stock symbols.
            span: Time span for historical data.
            interval: Data interval (e.g., 'day', 'hour').
            save: Whether to save the data to CSV.

        Returns:
            DataFrame with historical OHLC data.
        """
        hists = [
            self.api.get_stock_historicals(symbol, interval, span) for symbol in symbols
        ]
        clean = [hist for hist in hists if hist != [None]]
        df = pd.DataFrame.from_records(self.flatten(clean))
        # look into diff b/w tz_localize and tz_convert w param 'US/Eastern'
        # ideally store utc time
        df["begins_at"] = pd.to_datetime(df["begins_at"]).apply(
            lambda x: x.tz_localize(None)
        )
        # df = df.sort_values('begins_at')
        if save:
            self.writer.save_csv("data/data.csv", df)
        return df

    def get_names(self, symbols: list[str]) -> list[str]:
        """Get company names for a list of stock symbols.

        Args:
            symbols: List of stock symbols.

        Returns:
            List of company names.
        """
        names = []
        for symbol in symbols:
            if hasattr(self, "holdings") and symbol in self.holdings:
                names.append(self.holdings[symbol]["name"])
            else:
                names.append(self.api.get_name_by_symbol(symbol))
        return names

    def save_symbols(self) -> None:
        """Save portfolio symbols and names to CSV."""
        symbols = self.get_symbols()
        names = self.get_names(symbols)
        df = pd.DataFrame({C.SYMBOL: symbols, C.NAME: names})
        self.writer.save_csv(self.finder.get_symbols_path(), df)

    def get_holdings(self) -> dict[str, Any]:
        """Get current portfolio holdings.

        Returns:
            Dictionary of holdings keyed by symbol.
        """
        if not hasattr(self, "holdings"):
            self.holdings = self.api.build_holdings()
        return self.holdings

    def get_symbols(self) -> list[str]:
        """Get list of symbols in portfolio.

        Returns:
            List of stock symbols in holdings.
        """
        if not hasattr(self, "holdings"):
            self.get_holdings()

        return list(self.holdings)

    def paginate(self, url: str) -> list[dict[str, Any]]:
        """Walk every page of a paginated endpoint or raise.

        The library's own paginating helper prints a warning and returns the
        pages it already had when one fails, which is indistinguishable from a
        short answer. Callers write those results into records that are never
        revisited, so an incomplete walk has to fail instead.

        Args:
            url: First page of the endpoint.

        Returns:
            Every record across all pages.

        Raises:
            RuntimeError: If any page could not be read.
        """

        def _get_page(target: str) -> dict[str, Any]:
            """Read one page, treating a swallowed HTTP error as failure."""
            page = self.api.request_get(target, "regular")
            # request_get catches HTTPError and returns None rather than
            # raising, so an unreadable page arrives as a quiet None.
            if not isinstance(page, dict):
                raise RuntimeError(f"Robinhood page failed: {target}")
            return page

        results: list[dict[str, Any]] = []
        page_url: str | None = url
        while page_url:
            page = market().try_again(_get_page, target=page_url)
            results.extend(page["results"])
            page_url = page["next"]
        return results

    def get_dividends(self) -> list[dict[str, Any]]:
        """Get dividends for all stocks in portfolio.

        Returns:
            List of dividends.

        Raises:
            RuntimeError: If any page of dividends could not be read.
        """
        if not hasattr(self, "dividends"):
            # Assigned only after a complete walk, so a failure caches nothing
            # and the next call retries rather than replaying partial data.
            self.dividends = self.paginate(urls.dividends_url())
        return self.dividends

    def get_options(self) -> list[dict[str, Any]]:
        """Get options for all stocks in portfolio.

        Returns:
            List of options.

        Raises:
            RuntimeError: If any page of option orders could not be read.
        """
        if not hasattr(self, "options"):
            self.options = self.paginate(urls.option_orders_url())
        return self.options

    def get_events(self, symbol: str) -> list[dict[str, Any]]:
        """Get events for all stocks in portfolio.

        Args:
            symbol: Stock symbol to get events for.

        Returns:
            List of events.
        """
        if not hasattr(self, "events"):
            self.events = self.api.get_events(symbol)
        return self.events
