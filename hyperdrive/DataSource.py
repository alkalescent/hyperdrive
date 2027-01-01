"""Market data: the class that every provider extends, and the providers.

MarketData reads the stored files, and turns what a provider returns into them.
Indices holds the constituents of the Nasdaq-100. Each of the other providers has
a module of its own in sources/, and is imported from here.
"""

import logging
import os
from collections.abc import Callable, Generator, Iterable
from datetime import UTC, datetime, timedelta
from io import StringIO
from time import sleep, time
from typing import Any

import pandas as pd
import requests
from dotenv import find_dotenv, load_dotenv

from . import Constants as C
from .Calculus import Calculator
from .Constants import PathFinder
from .FileOps import FileReader, FileWriter
from .TimeMachine import TimeTraveller

LOGGER = logging.getLogger(__name__)
WIKIPEDIA_NDX_URL = "https://en.wikipedia.org/wiki/List_of_NASDAQ-100_companies"
NASDAQ_NDX_API_URL = "https://api.nasdaq.com/api/quote/list-type/nasdaq100"
# Unused alternative sources, kept for when both of the above break:
# https://www.cnbc.com/nasdaq-100/
# https://indexes.nasdaqomx.com/Index/Weighting/NDX (authenticated)
NDX_MIN_SECURITIES = 100
NDX_MAX_SECURITIES = 110
NDX_MAX_API_AGE_DAYS = 7


class MarketData:
    """Base class for market data providers.

    Provides common functionality for fetching and storing market data including
    OHLC prices, dividends, splits, and other financial indicators.
    """

    def __init__(self) -> None:
        """Initialize the MarketData instance with default components."""
        load_dotenv(find_dotenv("config.env"))
        self.writer = FileWriter()
        self.reader = FileReader()
        self.finder = PathFinder()
        self.traveller = TimeTraveller()
        self.calculator = Calculator()
        self.provider = "polygon"

    def get_indexer(self, s1: set[str], s2: Iterable[str]) -> list[str]:
        """Get intersection of two sets as a list.

        Args:
            s1: First set of strings.
            s2: Second iterable of strings.

        Returns:
            List of strings that appear in both s1 and s2.
        """
        return list(s1.intersection(s2))

    def try_again(self, func: Callable[..., Any], **kwargs: Any) -> Any:
        """Retry a function with exponential backoff on failure.

        Args:
            func: The function to retry.
            **kwargs: Arguments passed to the function. Special keys:
                - retries: Number of retry attempts (default: C.DEFAULT_RETRIES)
                - delay: Seconds to wait between retries (default: C.DEFAULT_DELAY)

        Returns:
            The result of the function call.

        Raises:
            Exception: If all retries are exhausted.
        """
        retries = kwargs.get("retries", C.DEFAULT_RETRIES)
        delay = kwargs.get("delay", C.DEFAULT_DELAY)
        func_args = {k: v for k, v in kwargs.items() if k not in {"retries", "delay"}}
        for retry in range(retries):
            try:
                return func(**func_args)
            except Exception as e:
                if retry == retries - 1:
                    raise e
                else:
                    sleep(delay)

    def get_symbols(self) -> list[str]:
        """Get cached list of tradable symbols.

        Returns:
            List of stock/crypto symbols.
        """
        symbols_path = self.finder.get_symbols_path()
        return list(self.reader.load_csv(symbols_path)[C.SYMBOL])

    def get_dividends(
        self, symbol: str = "", timeframe: str = "max", **kwargs: Any
    ) -> pd.DataFrame:
        """Get cached dividend data for a symbol.

        Args:
            symbol: The stock symbol.
            timeframe: Time range for data (default: "max").
            **kwargs: Additional arguments for subclass implementations.

        Returns:
            DataFrame with dividend history.
        """
        df = self.reader.load_csv(self.finder.get_dividends_path(symbol, self.provider))
        filtered = self.reader.data_in_timeframe(df, C.EX, timeframe)
        return filtered

    def standardize(
        self,
        df: pd.DataFrame,
        full_mapping: dict[str, str],
        filename: str,
        columns: list[str],
        default: float | int,
    ) -> pd.DataFrame:
        """Standardize a DataFrame to a common column format.

        Args:
            df: Input DataFrame to standardize.
            full_mapping: Column name mapping (old -> new).
            filename: Path to save/load cached data.
            columns: List of column names [time_col, *value_cols].
            default: Default value for missing data.

        Returns:
            Standardized DataFrame.
        """
        mapping = {k: v for k, v in full_mapping.items() if k in df}

        df = df[list(mapping)].rename(columns=mapping)
        time_col, val_cols = columns[0], columns[1:]

        if time_col in df and set(val_cols).issubset(df.columns):
            # TODO: the time column is a pd.Timestamp here. Consider normalizing it
            # to a YYYY-MM-DD string so stored CSVs round-trip without reparsing.
            df = self.reader.update_df(filename, df, time_col).sort_values(
                by=[time_col]
            )
            for val_col in val_cols:
                df[val_col] = df[val_col].apply(
                    lambda val: float(val) if val else default
                )

        return df

    def standardize_dividends(self, symbol: str, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize dividend data to common format.

        Args:
            symbol: The stock symbol.
            df: Raw dividend DataFrame.

        Returns:
            Standardized DataFrame with columns [EX, PAY, DEC, DIV].
        """
        full_mapping = dict(
            zip(
                ["exDate", "paymentDate", "declaredDate", "amount"],
                [C.EX, C.PAY, C.DEC, C.DIV],
                strict=True,
            )
        )
        filename = self.finder.get_dividends_path(symbol, self.provider)
        return self.standardize(df, full_mapping, filename, [C.EX, C.DIV], 0)

    def save_dividends(self, **kwargs: Any) -> str | None:
        """Save dividend history for a symbol.

        Args:
            **kwargs: Must include 'symbol'. Other args passed to get_dividends.

        Returns:
            Path to saved file, or None if nothing was saved.
        """
        filename = self.finder.get_dividends_path(kwargs["symbol"], self.provider)
        return self._save_events(filename, self.get_dividends, **kwargs)

    def _save_events(
        self, filename: str, fetch: Callable[..., pd.DataFrame], **kwargs: Any
    ) -> str | None:
        """Merge fetched dividends or splits into the stored file of a symbol."""
        if os.path.exists(filename):
            os.remove(filename)
        fetched = fetch(**kwargs)
        # Most symbols have none in a short window, so their file is up to date.
        if fetched.empty:
            return None
        df = self.reader.update_df(filename, fetched, C.EX, C.DATE_FMT)
        self.writer.update_csv(filename, df)
        if os.path.exists(filename):
            return filename
        return None

    def get_splits(
        self, symbol: str = "", timeframe: str = "max", **kwargs: Any
    ) -> pd.DataFrame:
        """Get cached split data for a symbol.

        Args:
            symbol: The stock symbol.
            timeframe: Time range for data (default: "max").
            **kwargs: Additional arguments for subclass implementations.

        Returns:
            DataFrame with split history.
        """
        df = self.reader.load_csv(self.finder.get_splits_path(symbol, self.provider))
        filtered = self.reader.data_in_timeframe(df, C.EX, timeframe)
        return filtered

    def standardize_splits(self, symbol: str, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize split data to common format.

        Args:
            symbol: The stock symbol.
            df: Raw split DataFrame.

        Returns:
            Standardized DataFrame with columns [EX, PAY, DEC, RATIO].
        """
        full_mapping = dict(
            zip(
                ["exDate", "paymentDate", "declaredDate", "ratio"],
                [C.EX, C.PAY, C.DEC, C.RATIO],
                strict=True,
            )
        )
        filename = self.finder.get_splits_path(symbol, self.provider)
        return self.standardize(df, full_mapping, filename, [C.EX, C.RATIO], 1)

    def save_splits(self, **kwargs: Any) -> str | None:
        """Save split history for a symbol.

        Args:
            **kwargs: Must include 'symbol'. Other args passed to get_splits.

        Returns:
            Path to saved file, or None if nothing was saved.
        """
        filename = self.finder.get_splits_path(kwargs["symbol"], self.provider)
        return self._save_events(filename, self.get_splits, **kwargs)

    def standardize_ohlc(
        self, symbol: str, df: pd.DataFrame, filename: str | None = None
    ) -> pd.DataFrame:
        """Standardize OHLC data to common format.

        Args:
            symbol: The stock/crypto symbol.
            df: Raw OHLC DataFrame.
            filename: Optional custom filename for caching.

        Returns:
            Standardized DataFrame with OHLC columns.
        """
        full_mapping = dict(
            zip(
                ["date", "open", "high", "low", "close", "volume", "average", "trades"],
                [C.TIME, C.OPEN, C.HIGH, C.LOW, C.CLOSE, C.VOL, C.AVG, C.TRADES],
                strict=True,
            )
        )

        filename = filename or self.finder.get_ohlc_path(symbol, self.provider)

        df = self.standardize(
            df, full_mapping, filename, [C.TIME, C.OPEN, C.HIGH, C.LOW, C.CLOSE], 0
        )

        for col in [C.VOL, C.TRADES]:
            if col in df:
                df[col] = df[col].apply(lambda val: 0 if pd.isnull(val) else int(val))

        return df

    def get_ohlc(
        self, symbol: str = "", timeframe: str = "max", **kwargs: Any
    ) -> pd.DataFrame:
        """Get cached OHLC data for a symbol.

        Args:
            symbol: The stock/crypto symbol.
            timeframe: Time range for data (default: "max").
            **kwargs: Additional arguments for subclass implementations.

        Returns:
            DataFrame with OHLC price history.
        """
        df = self.reader.load_csv(self.finder.get_ohlc_path(symbol, self.provider))
        filtered = self.reader.data_in_timeframe(df, C.TIME, timeframe)
        return filtered

    def save_ohlc(self, **kwargs: Any) -> str | None:
        """Save OHLC data for a symbol.

        Args:
            **kwargs: Must include 'symbol'. Other args passed to get_ohlc.

        Returns:
            Path to saved file, or None if save failed.
        """
        return self._save_ohlc(kwargs["symbol"], **kwargs)

    def _save_ohlc(self, storage_symbol: str, **kwargs: Any) -> str | None:
        """Save fetched OHLC data under a possibly different storage symbol."""
        filename = self.finder.get_ohlc_path(storage_symbol, self.provider)
        if os.path.exists(filename):
            os.remove(filename)
        fetched = self.get_ohlc(**kwargs)
        stored = self.reader.load_csv(filename)
        df = self.reader.update_df(
            filename, fetched, C.TIME, C.DATE_FMT, missing_ok=False
        )
        if not storage_symbol.startswith("X%3A"):
            df = self._repair_stock(df, fetched, stored)
        # update_csv would refuse a repaired file, which can have fewer rows.
        self.writer.save_csv(filename, df)
        if os.path.exists(filename):
            return filename
        return None

    @staticmethod
    def _drop_unreturned(df: pd.DataFrame, days: pd.Series) -> pd.DataFrame:
        """Drop stored rows of days that the source left out of its answer.

        Args:
            df: Fetched rows merged with the stored ones.
            days: The days that the source returned.

        Returns:
            The rows without those between the first and last returned day that
            the source did not return, since a stock had no trading on such a day.
        """
        inside = df[C.TIME].between(days.min(), days.max())
        return df[~inside | df[C.TIME].isin(days)]

    @staticmethod
    def _repair_stock(
        df: pd.DataFrame, fetched: pd.DataFrame, stored: pd.DataFrame
    ) -> pd.DataFrame:
        """Make the stored rows of a stock agree with the fetched ones.

        Args:
            df: The stored rows with the fetched ones in place of their days.
            fetched: The rows from get_ohlc, with the stored rows it kept.
            stored: The rows of the file before this update.

        Returns:
            The rows without those that get_ohlc dropped. The rows from before the
            fetched ones have the scale of the source, which changes with a split.
        """
        days = pd.DatetimeIndex(pd.to_datetime(fetched[C.TIME]))
        times = pd.to_datetime(df[C.TIME])
        df = df[(times < days.min()) | times.isin(days)].copy()
        older = times[df.index] < days.min()
        if not older.any():
            return df

        after = pd.Series(fetched[C.CLOSE].to_numpy(), index=days)
        before = pd.Series(
            stored[C.CLOSE].to_numpy(), index=pd.to_datetime(stored[C.TIME])
        )
        after, before = (s[~s.index.duplicated()] for s in (after, before))
        ratios = (after / before).dropna().iloc[:5]
        scale = ratios.median()
        # A split moves all of them alike, and a corrected close moves alone.
        alike = len(ratios) > 2 and ((ratios / scale - 1).abs() < 0.01).all()
        if alike and abs(scale - 1) > 0.005:
            prices = [
                col for col in [C.OPEN, C.HIGH, C.LOW, C.CLOSE, C.AVG] if col in df
            ]
            df.loc[older, prices] = (df.loc[older, prices] * scale).round(6)
            if C.VOL in df:
                df.loc[older, C.VOL] = (df.loc[older, C.VOL] / scale).round()
        return df

    def get_intraday(
        self,
        symbol: str = "",
        min: int = 1,  # noqa: A002
        timeframe: str = "max",
        extra_hrs: bool = False,
        **kwargs: Any,
    ) -> Generator[pd.DataFrame, None, None]:
        """Get cached intraday data for a symbol.

        Args:
            symbol: The stock/crypto symbol.
            min: Minute interval for data (default: 1).
            timeframe: Time range for data (default: "max").
            extra_hrs: Include extended hours data (default: False).
            **kwargs: Additional arguments for subclass implementations.

        Yields:
            DataFrames with intraday OHLC data for each date.
        """
        # TODO: resample the 1 minute dataset to 5, 30, or 60 minute bars rather
        # than refetching, and add an option to return market hours only.
        dates = self.traveller.dates_in_range(timeframe)
        for date in dates:
            date_str = date if isinstance(date, str) else date.strftime("%Y-%m-%d")
            df = self.reader.load_csv(
                self.finder.get_intraday_path(symbol, date_str, self.provider)
            )
            yield self.reader.data_in_timeframe(df, C.TIME, timeframe)

    def save_intraday(self, **kwargs: Any) -> list[str]:
        """Save intraday data for a symbol.

        Args:
            **kwargs: Must include 'symbol'. Other args passed to get_intraday.

        Returns:
            List of paths to saved files.
        """
        symbol = kwargs["symbol"]
        filenames = []

        for df in self.get_intraday(**kwargs):
            if df.empty:
                # Without a bar there is no date to name the file after.
                continue
            date = df[C.TIME].iloc[0].strftime(C.DATE_FMT)
            filename = self.finder.get_intraday_path(symbol, date, self.provider)
            if os.path.exists(filename):
                os.remove(filename)
            save_fmt = f"{C.DATE_FMT} {C.TIME_FMT}"
            df = self.reader.update_df(filename, df, C.TIME, save_fmt)
            self.writer.update_csv(filename, df)
            if os.path.exists(filename):
                filenames.append(filename)
        return filenames

    def _save_series(
        self,
        filename: str,
        fetch: Callable[..., pd.DataFrame],
        date_format: str,
        **kwargs: Any,
    ) -> str | None:
        """Merge fetched rows into the stored file of a series without symbols."""
        if os.path.exists(filename):
            os.remove(filename)
        df = self.reader.update_df(
            filename, fetch(**kwargs), C.TIME, date_format, missing_ok=False
        )
        self.writer.update_csv(filename, df)
        if os.path.exists(filename):
            return filename
        return None

    def get_market_news(self, date: str, **kwargs: Any) -> pd.DataFrame:
        """Get the stored news articles of a day, on every stock and coin.

        Args:
            date: Day in UTC (YYYY-MM-DD).
            **kwargs: Additional arguments for subclass implementations.

        Returns:
            DataFrame with the columns of the provider's get_news. An article has one
            row for each symbol that it names.
        """
        df = self.reader.load_csv(self.finder.get_news_path(date, self.provider))
        for column in self.get_indexer({C.TIME, C.UPDATED}, df.columns):
            df[column] = pd.to_datetime(df[column])
        if C.ARTICLE in df:
            # The IDs of some providers are numbers
            df[C.ARTICLE] = df[C.ARTICLE].astype(str)
        return df

    def get_news_days(self, since: str = "") -> list[str]:
        """List the days whose news can be collected, up to yesterday in UTC.

        Args:
            since: First day (default: a week ago, since providers list some
                articles late and change others).

        Returns:
            Days from old to new (YYYY-MM-DD).
        """
        last = datetime.now(UTC).date() - timedelta(days=1)
        first = since or last - timedelta(days=C.NEWS_DAYS - 1)
        return pd.date_range(first, last).strftime(C.DATE_FMT).tolist()

    def save_market_news(self, date: str, **kwargs: Any) -> str | None:
        """Add the news articles of a day to those already stored.

        A stored article keeps its text and time. A new request fills its empty
        columns, such as a sentiment that came later, and adds later versions as rows
        of their own if the provider gives their time.

        Args:
            date: Day in UTC (YYYY-MM-DD).
            **kwargs: Arguments passed to get_market_news.

        Returns:
            Path to the saved file, or None if the day has no articles.
        """
        filename = self.finder.get_news_path(date, self.provider)
        if os.path.exists(filename):
            os.remove(filename)
        old = MarketData.get_market_news(self, date)
        new = self.get_market_news(date=date, **kwargs)
        df = new if old.empty else pd.concat([old, new], ignore_index=True)
        keys = [key for key in (C.SYMBOL, C.ARTICLE, C.UPDATED) if key in new]
        df = df.groupby(keys, sort=False, dropna=False, as_index=False).first()
        df = df[new.columns].sort_values(C.TIME, kind="stable", ignore_index=True)
        for column in self.get_indexer({C.TIME, C.UPDATED}, df.columns):
            df[column] = df[column].dt.strftime("%Y-%m-%d %H:%M:%S")
        return filename if self.writer.save_csv(filename, df) else None

    def get_unemployment_rate(
        self, timeframe: str = "max", **kwargs: Any
    ) -> pd.DataFrame:
        """Get cached unemployment rate data.

        Args:
            timeframe: Time range for data (default: "max").
            **kwargs: Additional arguments for subclass implementations.

        Returns:
            DataFrame with unemployment rate history.
        """
        df = self.reader.load_csv(self.finder.get_unemployment_path())
        filtered = self.reader.data_in_timeframe(df, C.TIME, timeframe)
        return filtered

    def standardize_unemployment(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize unemployment data to common format.

        Args:
            df: Raw unemployment DataFrame.

        Returns:
            Standardized DataFrame with [TIME, UN_RATE] columns.
        """
        full_mapping = dict(
            zip(
                ["time", "value"],
                [C.TIME, C.UN_RATE],
                strict=True,
            )
        )
        filename = self.finder.get_unemployment_path()
        return self.standardize(df, full_mapping, filename, [C.TIME, C.UN_RATE], 0)

    def save_unemployment_rate(self, **kwargs: Any) -> str | None:
        """Save unemployment rate data.

        Args:
            **kwargs: Arguments passed to get_unemployment_rate.

        Returns:
            Path to saved file, or None if save failed.
        """
        filename = self.finder.get_unemployment_path()
        return self._save_series(
            filename, self.get_unemployment_rate, "%Y-%m", **kwargs
        )

    # Field names of the vendor client commented out in sources/Glassnode.py.
    # def standardize_s2f_ratio(self, df: pd.DataFrame) -> pd.DataFrame:
    #     """Standardize stock-to-flow ratio data.
    #
    #     Args:
    #         df: Raw S2F DataFrame.
    #
    #     Returns:
    #         Standardized DataFrame with [TIME, HALVING, RATIO] columns.
    #     """
    #     full_mapping = dict(
    #         zip(
    #             ["t", "o.daysTillHalving", "o.ratio"],
    #             [C.TIME, C.HALVING, C.RATIO],
    #             strict=True,
    #         )
    #     )
    #     filename = self.finder.get_s2f_path()
    #     df = self.standardize(
    #         df, full_mapping, filename, [C.TIME, C.HALVING, C.RATIO], 0
    #     )
    #     return df[self.get_indexer({C.TIME, C.HALVING, C.RATIO}, df.columns)]

    def get_s2f_ratio(self, timeframe: str = "max", **kwargs: Any) -> pd.DataFrame:
        """Get cached stock-to-flow ratio data.

        Args:
            timeframe: Time range for data (default: "max").
            **kwargs: Additional arguments for subclass implementations.

        Returns:
            DataFrame with S2F ratio history.
        """
        df = self.reader.load_csv(self.finder.get_s2f_path())
        filtered = self.reader.data_in_timeframe(df, C.TIME, timeframe)[
            [C.TIME, C.HALVING, C.RATIO]
        ]
        return filtered

    def save_s2f_ratio(self, **kwargs: Any) -> str | None:
        """Save stock-to-flow ratio data.

        Args:
            **kwargs: Arguments passed to get_s2f_ratio.

        Returns:
            Path to saved file, or None if save failed.
        """
        filename = self.finder.get_s2f_path()
        return self._save_series(filename, self.get_s2f_ratio, C.DATE_FMT, **kwargs)

    # Field names of the vendor client commented out in sources/Glassnode.py.
    # def standardize_diff_ribbon(self, df: pd.DataFrame) -> pd.DataFrame:
    #     """Standardize difficulty ribbon data.
    #
    #     Args:
    #         df: Raw difficulty ribbon DataFrame.
    #
    #     Returns:
    #         Standardized DataFrame with moving average columns.
    #     """
    #     full_mapping = dict(
    #         zip(
    #             [
    #                 "t",
    #                 "o.ma9",
    #                 "o.ma14",
    #                 "o.ma25",
    #                 "o.ma40",
    #                 "o.ma60",
    #                 "o.ma90",
    #                 "o.ma128",
    #                 "o.ma200",
    #             ],
    #             [C.TIME] + C.MAs,
    #             strict=True,
    #         )
    #     )
    #     filename = self.finder.get_diff_ribbon_path()
    #     df = self.standardize(df, full_mapping, filename, [C.TIME] + C.MAs, 0)
    #     return df[self.get_indexer(set([C.TIME] + C.MAs), df.columns)]

    def get_diff_ribbon(self, timeframe: str = "max", **kwargs: Any) -> pd.DataFrame:
        """Get cached difficulty ribbon data.

        Args:
            timeframe: Time range for data (default: "max").
            **kwargs: Additional arguments for subclass implementations.

        Returns:
            DataFrame with difficulty ribbon moving averages.
        """
        df = self.reader.load_csv(self.finder.get_diff_ribbon_path())
        filtered = self.reader.data_in_timeframe(df, C.TIME, timeframe)[
            [C.TIME] + C.MAs
        ]
        return filtered

    def save_diff_ribbon(self, **kwargs: Any) -> str | None:
        """Save difficulty ribbon data.

        Args:
            **kwargs: Arguments passed to get_diff_ribbon.

        Returns:
            Path to saved file, or None if save failed.
        """
        filename = self.finder.get_diff_ribbon_path()
        return self._save_series(filename, self.get_diff_ribbon, C.DATE_FMT, **kwargs)

    def standardize_sopr(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize SOPR (Spent Output Profit Ratio) data.

        Args:
            df: Raw SOPR DataFrame.

        Returns:
            Standardized DataFrame with [TIME, SOPR] columns.
        """
        full_mapping = dict(
            zip(
                ["date", "sopr_24h"],
                [C.TIME, C.SOPR],
                strict=True,
            )
        )
        filename = self.finder.get_sopr_path()
        df = self.standardize(df, full_mapping, filename, [C.TIME, C.SOPR], 1)
        return df[self.get_indexer({C.TIME, C.SOPR}, df.columns)]

    def get_sopr(self, timeframe: str = "max", **kwargs: Any) -> pd.DataFrame:
        """Get cached SOPR data.

        Args:
            timeframe: Time range for data (default: "max").
            **kwargs: Additional arguments for subclass implementations.

        Returns:
            DataFrame with SOPR history.
        """
        df = self.reader.load_csv(self.finder.get_sopr_path())
        filtered = self.reader.data_in_timeframe(df, C.TIME, timeframe)[
            [C.TIME, C.SOPR]
        ]
        return filtered

    def save_sopr(self, **kwargs: Any) -> str | None:
        """Save SOPR data.

        Args:
            **kwargs: Arguments passed to get_sopr.

        Returns:
            Path to saved file, or None if save failed.
        """
        filename = self.finder.get_sopr_path()
        return self._save_series(filename, self.get_sopr, C.DATE_FMT, **kwargs)

    def get_page_views(
        self, article: str, timeframe: str = "max", **kwargs: Any
    ) -> pd.DataFrame:
        """Get cached daily page views of a Wikipedia article.

        Args:
            article: Title of the article, as in "Apple Inc.".
            timeframe: Time range for data (default: "max").
            **kwargs: Additional arguments for subclass implementations.

        Returns:
            DataFrame with [TIME, VIEWS] columns.
        """
        df = self.reader.load_csv(self.finder.get_page_views_path(article))
        return self.reader.data_in_timeframe(df, C.TIME, timeframe)

    def save_page_views(self, **kwargs: Any) -> str | None:
        """Save daily page views of a Wikipedia article.

        Args:
            **kwargs: Arguments passed to get_page_views, including article.

        Returns:
            Path to saved file, or None if save failed.
        """
        filename = self.finder.get_page_views_path(kwargs["article"])
        return self._save_series(filename, self.get_page_views, C.DATE_FMT, **kwargs)

    def get_fear_greed(self, timeframe: str = "max", **kwargs: Any) -> pd.DataFrame:
        """Get cached values of the Crypto Fear and Greed index.

        Args:
            timeframe: Time range for data (default: "max").
            **kwargs: Additional arguments for subclass implementations.

        Returns:
            DataFrame with [TIME, FEAR_GREED] columns.
        """
        df = self.reader.load_csv(self.finder.get_fear_greed_path())
        return self.reader.data_in_timeframe(df, C.TIME, timeframe)

    def save_fear_greed(self, **kwargs: Any) -> str | None:
        """Save the Crypto Fear and Greed index.

        Args:
            **kwargs: Arguments passed to get_fear_greed.

        Returns:
            Path to saved file, or None if save failed.
        """
        filename = self.finder.get_fear_greed_path()
        return self._save_series(filename, self.get_fear_greed, C.DATE_FMT, **kwargs)

    def standardize_ndx(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize NDX (Nasdaq-100) constituency data.

        Args:
            df: Raw NDX DataFrame.

        Returns:
            Standardized DataFrame with current NDX constituents.
        """
        if df.empty:
            df = pd.DataFrame(columns=pd.Index([C.TIME, C.SYMBOL, C.DELTA]))
        df = df.sort_values(by=[C.TIME, C.SYMBOL]).drop_duplicates(
            C.SYMBOL, keep="last"
        )
        df = df[df[C.DELTA] == "+"].reset_index(drop=True)
        return df

    def get_saved_ndx(self) -> pd.DataFrame:
        """Get cached NDX constituency data.

        Returns:
            DataFrame with NDX constituency history.
        """
        df = self.reader.load_csv(self.finder.get_ndx_path())
        return df

    def get_ndx(self, date: datetime | None = None) -> pd.DataFrame:
        """Get NDX constituents as of a specific date.

        Args:
            date: Date to get constituents for (default: now).

        Returns:
            DataFrame with NDX constituents.
        """
        date = date or datetime.now(C.TZ)
        date_str = self.traveller.convert_date(date)
        df = self.get_saved_ndx()
        return self.standardize_ndx(df[df[C.TIME] <= date_str] if C.TIME in df else df)

    def get_latest_ndx(self, **kwargs: Any) -> pd.DataFrame:
        """Fetch latest NDX securities from Nasdaq, falling back to Wikipedia.

        Args:
            **kwargs: Arguments for retry logic (retries, delay).

        Returns:
            DataFrame with current NDX constituents.
        """
        try:
            symbols = self.try_again(func=self._get_nasdaq_ndx_symbols, **kwargs)
        except Exception as nasdaq_error:
            LOGGER.warning("Nasdaq NDX constituents unavailable: %s", nasdaq_error)
            try:
                symbols = self.try_again(func=self._get_wikipedia_ndx_symbols, **kwargs)
            except Exception as wikipedia_error:
                raise RuntimeError(
                    "No NDX constituent source succeeded "
                    f"(Nasdaq: {nasdaq_error}; Wikipedia: {wikipedia_error})"
                ) from wikipedia_error
            LOGGER.warning("Using Wikipedia NDX constituent fallback")
        today = datetime.now(C.TZ).strftime(C.DATE_FMT)
        return pd.DataFrame(
            {
                C.TIME: len(symbols) * [today],
                C.SYMBOL: symbols,
                C.DELTA: len(symbols) * ["+"],
            }
        )

    def _get_wikipedia_ndx_symbols(self) -> list[str]:
        """Fetch NDX security symbols from Wikipedia's dedicated list page."""
        response = requests.get(
            WIKIPEDIA_NDX_URL,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=C.API_TIMEOUT,
        )
        response.raise_for_status()
        tables = pd.read_html(StringIO(response.text), attrs={"id": "constituents"})
        if not tables:
            raise ValueError("Wikipedia constituent table is missing")
        return self._validate_ndx_symbols(tables[0], "Ticker", "Wikipedia")

    def _get_nasdaq_ndx_symbols(self) -> list[str]:
        """Fetch NDX security symbols from Nasdaq's live JSON endpoint."""
        response = requests.get(
            NASDAQ_NDX_API_URL,
            headers={"Accept": "application/json", "User-Agent": "Mozilla/5.0"},
            timeout=C.API_TIMEOUT,
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("Nasdaq returned a non-object response")
        status = payload.get("status")
        if not isinstance(status, dict) or status.get("rCode") != 200:
            raise ValueError("Nasdaq returned an unsuccessful status")
        data = payload.get("data")
        if not isinstance(data, dict):
            raise ValueError("Nasdaq response has no data")
        reported = data.get("totalrecords")
        rows_container = data.get("data")
        if not isinstance(rows_container, dict):
            raise ValueError("Nasdaq response has no row container")
        rows = rows_container.get("rows")
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise ValueError("Nasdaq constituent rows are malformed")
        if isinstance(reported, bool) or not isinstance(reported, int):
            raise ValueError("Nasdaq record count is malformed")
        if reported != len(rows):
            raise ValueError(
                f"Nasdaq reported {reported} records but returned {len(rows)}"
            )
        timestamp = data.get("date")
        if not isinstance(timestamp, str):
            raise ValueError("Nasdaq response has no timestamp")
        try:
            updated = datetime.strptime(timestamp, "%b %d, %Y %I:%M %p")
        except ValueError:
            updated = datetime.strptime(timestamp, "%b %d, %Y")
        age = (datetime.now(C.TZ).date() - updated.date()).days
        if age < 0 or age > NDX_MAX_API_AGE_DAYS:
            raise ValueError(f"Nasdaq response is {age} days old")
        return self._validate_ndx_symbols(pd.DataFrame(rows), "symbol", "Nasdaq")

    @staticmethod
    def _validate_ndx_symbols(
        table: pd.DataFrame, column: str, source: str
    ) -> list[str]:
        """Normalize and validate a complete list of NDX security symbols."""
        if column not in table:
            raise ValueError(f"{source} constituent table has no {column} column")
        symbols = table[column].dropna().astype(str).str.strip().str.upper()
        invalid = symbols[~symbols.str.fullmatch(r"[A-Z][A-Z0-9.-]*")]
        if not invalid.empty:
            raise ValueError(f"{source} returned invalid symbols: {invalid.tolist()}")
        duplicates = symbols[symbols.duplicated()].tolist()
        if duplicates:
            raise ValueError(f"{source} returned duplicate symbols: {duplicates}")
        if not NDX_MIN_SECURITIES <= len(symbols) <= NDX_MAX_SECURITIES:
            raise ValueError(
                f"{source} returned {len(symbols)} securities; expected "
                f"{NDX_MIN_SECURITIES}-{NDX_MAX_SECURITIES}"
            )
        return symbols.tolist()

    def save_ndx(self, **kwargs: Any) -> str | None:
        """Save NDX constituency data with changes.

        Args:
            **kwargs: Arguments for get_latest_ndx.

        Returns:
            Path to saved file, or None if save failed.
        """
        filename = self.finder.get_ndx_path()

        if os.path.exists(filename):
            os.remove(filename)

        saved = self.get_saved_ndx()
        before = set(self.standardize_ndx(saved)[C.SYMBOL])
        after = set(self.get_latest_ndx(**kwargs)[C.SYMBOL])
        today = datetime.now(C.TZ).strftime(C.DATE_FMT)
        minus, plus = self.calculator.get_difference(before, after)
        union = list(minus.union(plus))
        to_append = pd.DataFrame(
            {
                C.TIME: [today] * len(union),
                C.SYMBOL: union,
                C.DELTA: ["+" if u in plus else "-" for u in union],
            }
        )
        df = (
            pd.concat([saved, to_append], ignore_index=True)
            .sort_values(by=[C.TIME, C.SYMBOL])
            .reset_index(drop=True)
        )
        self.writer.update_csv(filename, df)

        if os.path.exists(filename):
            return filename
        return None

    def log_api_call_time(self) -> None:
        """Record the timestamp of the last API call."""
        self.last_api_call_time = time()

    def obey_free_limit(self, free_delay: float) -> None:
        """Wait if needed to respect free tier rate limits.

        Args:
            free_delay: Minimum seconds between API calls.
        """
        if hasattr(self, "free") and self.free and hasattr(self, "last_api_call_time"):
            time_since_last_call = time() - self.last_api_call_time
            delay = free_delay - time_since_last_call
            if delay > 0:
                sleep(delay)


class Indices(MarketData):
    """Market data provider for index constituency data."""

    def __init__(self) -> None:
        """Initialize the Indices provider."""
        super().__init__()

    def get_ndx(self, date: datetime | None = None) -> pd.DataFrame:
        """Get NDX constituents combining cached and live data.

        Args:
            date: Date to get constituents for (default: now).

        Returns:
            DataFrame with NDX constituents.
        """
        date = date or datetime.now(C.TZ)
        old = super().get_ndx(date)
        date_str = self.traveller.convert_date(date)
        new = self.get_latest_ndx()
        new = new[new[C.TIME] <= date_str]
        df = pd.concat([old, new])
        return self.standardize_ndx(df)


# These modules import MarketData from this one, so they load after it.
from .sources.AlpacaData import AlpacaData  # noqa: E402, F401
from .sources.AlternativeMe import AlternativeMe  # noqa: E402, F401
from .sources.BitcoinData import (  # noqa: E402, F401
    S2F_EXPONENT,
    S2F_INTERCEPT,
    S2F_LOST_COINS,
    BitcoinData,
)
from .sources.Bitview import (  # noqa: E402, F401
    BITVIEW_DELAY,
    BITVIEW_MAX_LAG,
    BITVIEW_TRIES,
    Bitview,
)
from .sources.Edgar import Edgar  # noqa: E402, F401
from .sources.Glassnode import Glassnode  # noqa: E402, F401
from .sources.LaborStats import LaborStats  # noqa: E402, F401
from .sources.Polygon import Polygon  # noqa: E402, F401
from .sources.Wikimedia import Wikimedia  # noqa: E402, F401
