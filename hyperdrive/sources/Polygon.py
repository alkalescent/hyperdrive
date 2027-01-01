"""Prices, dividends, and splits from Polygon."""

import os
from collections.abc import Callable, Generator, Iterator
from datetime import date as Date
from datetime import timedelta
from time import sleep
from typing import Any

import pandas as pd
from massive import RESTClient

from .. import Constants as C
from ..DataSource import MarketData


class Polygon(MarketData):
    """Market data provider for Polygon.io API."""

    def __init__(self, token: str | None = None, free: bool = True) -> None:
        """Initialize the Polygon data provider.

        Args:
            token: API key (default: from POLYGON env var).
            free: Use free tier rate limits (default: True).
        """
        super().__init__()
        token = token or os.environ.get("POLYGON")
        self.client = RESTClient(token)
        self.provider = "polygon"
        self.free = free

    def paginate(
        self,
        gen: Generator[Any, None, None] | Iterator[Any],
        apply: Callable[[Any], dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Paginate through API results with rate limiting.

        Args:
            gen: Generator or iterator yielding API response items.
            apply: Function to transform each item.

        Returns:
            List of transformed results.
        """
        results: list[dict[str, Any]] = []
        for idx, item in enumerate(gen):
            if idx % C.POLY_MAX_LIMIT == 0:
                self.log_api_call_time()
            if self.free and idx % C.POLY_MAX_LIMIT == C.POLY_MAX_LIMIT - 1:
                sleep(C.POLY_FREE_DELAY)
            results.append(apply(item))
        return results

    def get_dividends(
        self, symbol: str = "", timeframe: str = "max", **kwargs: Any
    ) -> pd.DataFrame:
        """Fetch dividend data from Polygon API.

        Args:
            symbol: The stock symbol.
            timeframe: Time range for data (default: "max").
            **kwargs: Additional arguments.

        Returns:
            DataFrame with dividend history.
        """

        def _get_dividends(symbol: str, timeframe: str = "max") -> pd.DataFrame:
            self.obey_free_limit(C.POLY_FREE_DELAY)
            try:
                start, _ = self.traveller.convert_dates(timeframe)
                response = self.paginate(
                    self.client.list_dividends(
                        symbol,
                        ex_dividend_date_gte=start,
                        order="desc",
                        sort="ex_dividend_date",
                        limit=C.POLY_MAX_LIMIT,
                    ),
                    lambda div: {
                        "exDate": div.ex_dividend_date,
                        "paymentDate": div.pay_date,
                        "declaredDate": div.declaration_date,
                        "amount": div.cash_amount,
                    },
                )
            finally:
                self.log_api_call_time()
            raw = pd.DataFrame(response)
            df = self.standardize_dividends(symbol, raw)
            return self.reader.data_in_timeframe(df, C.EX, timeframe)

        return self.try_again(
            func=_get_dividends, symbol=symbol, timeframe=timeframe, **kwargs
        )

    def get_splits(
        self, symbol: str = "", timeframe: str = "max", **kwargs: Any
    ) -> pd.DataFrame:
        """Fetch split data from Polygon API.

        Args:
            symbol: The stock symbol.
            timeframe: Time range for data (default: "max").
            **kwargs: Additional arguments.

        Returns:
            DataFrame with split history.
        """

        def _get_splits(symbol: str, timeframe: str = "max") -> pd.DataFrame:
            self.obey_free_limit(C.POLY_FREE_DELAY)
            try:
                start, _ = self.traveller.convert_dates(timeframe)
                response = self.paginate(
                    self.client.list_splits(
                        symbol,
                        execution_date_gte=start,
                        order="desc",
                        sort="execution_date",
                        limit=C.POLY_MAX_LIMIT,
                    ),
                    lambda split: {
                        "exDate": split.execution_date,
                        "ratio": split.split_from / split.split_to,
                    },
                )
            finally:
                self.log_api_call_time()
            raw = pd.DataFrame(response)
            df = self.standardize_splits(symbol, raw)
            return self.reader.data_in_timeframe(df, C.EX, timeframe)

        return self.try_again(
            func=_get_splits, symbol=symbol, timeframe=timeframe, **kwargs
        )

    def get_news(
        self, symbol: str = "", timeframe: str = "max", **kwargs: Any
    ) -> pd.DataFrame:
        """Fetch news articles about a US stock, with their sentiment toward it.

        The free plan goes back two years. Articles from before 2024-07-02 17:46 UTC
        have no sentiment, and neither has one that Polygon judged for other stocks only.

        Args:
            symbol: The stock symbol.
            timeframe: Time range for data (default: "max").
            **kwargs: Additional arguments.

        Returns:
            DataFrame from old to new with [SYMBOL, TIME, ARTICLE, PUBLISHER, TITLE,
            SUMMARY, LINK, SENTIMENT, REASON] columns. TIME is the publication in
            UTC. SENTIMENT is positive, neutral, negative, or empty.
        """

        def _get_news(symbol: str, timeframe: str = "max") -> pd.DataFrame:
            start, _ = self.traveller.convert_dates(timeframe)
            articles = self._list_news(str(start), symbol=symbol)
            return self._standardize_news([(news, symbol) for news in articles])

        return self.try_again(
            func=_get_news, symbol=symbol, timeframe=timeframe, **kwargs
        )

    def get_market_news(self, date: str, **kwargs: Any) -> pd.DataFrame:
        """Fetch a day's news articles about every stock and coin in one pass.

        Args:
            date: Day in UTC (YYYY-MM-DD).
            **kwargs: Additional arguments.

        Returns:
            DataFrame as from get_news. An article has one row for each symbol that
            it names, and one row with an empty symbol if it names none.
        """

        def _get_market_news(date: str) -> pd.DataFrame:
            after = Date.fromisoformat(date) + timedelta(days=1)
            pairs = []
            for news in self._list_news(date, before=str(after)):
                judged = [insight.ticker for insight in news.insights or []]
                symbols = dict.fromkeys([*(news.tickers or []), *judged])
                pairs += [(news, symbol) for symbol in symbols or [None]]
            return self._standardize_news(pairs)

        return self.try_again(func=_get_market_news, date=date, **kwargs)

    def get_news_days(self, since: str = "") -> list[str]:
        """List the days whose news can be collected, up to yesterday in UTC.

        Args:
            since: First day (default: a week ago). The free plan starts two years
                ago, whatever the day given here.

        Returns:
            Days from old to new (YYYY-MM-DD).
        """
        first = str(self.traveller.convert_dates(C.POLY_FREE_HISTORY)[0])
        days = super().get_news_days(since)
        return [day for day in days if day >= first or not self.free]

    def _list_news(
        self, start: str, before: str | None = None, symbol: str | None = None
    ) -> list[Any]:
        """List articles from old to new, within the limit of the plan."""
        self.obey_free_limit(C.POLY_FREE_DELAY)
        try:
            response = self.paginate(
                self.client.list_ticker_news(
                    symbol,
                    published_utc_gte=start,
                    published_utc_lt=before,
                    order="asc",
                    sort="published_utc",
                    limit=C.POLY_MAX_LIMIT,
                ),
                lambda news: {C.ARTICLE: news},
            )
        finally:
            self.log_api_call_time()
        return [item[C.ARTICLE] for item in response]

    def _standardize_news(self, pairs: list[tuple[Any, str | None]]) -> pd.DataFrame:
        """Build a row for each pair of an article and a symbol."""
        rows = []
        for news, symbol in pairs:
            # An article has one insight for each stock that it is about
            insights = {item.ticker: item for item in news.insights or []}
            insight = insights.get(symbol)
            rows.append(
                {
                    C.SYMBOL: symbol,
                    C.TIME: news.published_utc,
                    C.ARTICLE: news.id,
                    C.PUBLISHER: news.publisher.name if news.publisher else None,
                    C.TITLE: news.title,
                    C.SUMMARY: news.description,
                    C.LINK: news.article_url,
                    C.SENTIMENT: insight.sentiment if insight else None,
                    C.REASON: insight.sentiment_reasoning if insight else None,
                }
            )
        columns = [C.SYMBOL, C.TIME, C.ARTICLE, C.PUBLISHER, C.TITLE, C.SUMMARY]
        columns = pd.Index([*columns, C.LINK, C.SENTIMENT, C.REASON])
        df = pd.DataFrame(rows, columns=columns)
        df[C.TIME] = pd.to_datetime(df[C.TIME], utc=True).dt.tz_localize(None)
        return df

    def get_ohlc(
        self, symbol: str = "", timeframe: str = "max", **kwargs: Any
    ) -> pd.DataFrame:
        """Fetch OHLC data from Polygon API.

        Args:
            symbol: The stock/crypto symbol.
            timeframe: Time range for data (default: "max").
            **kwargs: Additional arguments.

        Returns:
            DataFrame with OHLC price history.
        """

        def _get_ohlc(symbol: str, timeframe: str = "max") -> pd.DataFrame:
            is_crypto = symbol.find("X%3A") == 0
            formatted_start, formatted_end = self.traveller.convert_dates(timeframe)
            self.obey_free_limit(C.POLY_FREE_DELAY)
            try:
                response = self.client.get_aggs(
                    symbol,
                    1,
                    "day",
                    from_=formatted_start,
                    to=formatted_end,
                    adjusted=True,
                    limit=C.POLY_MAX_AGGS_LIMIT,
                )
            finally:
                self.log_api_call_time()

            raw = [vars(item) for item in response]
            columns = {"timestamp": "date", "vwap": "average", "transactions": "trades"}
            df = pd.DataFrame(raw).rename(columns=columns)
            days = pd.to_datetime(df["date"], unit="ms")
            if not is_crypto:
                # A trading day ends at 20:00 in New York. Since 2026-12-07 its bar
                # starts at 21:00 the evening before, and at midnight until then.
                days = days.dt.tz_localize("UTC").dt.tz_convert(C.TZ)
                days = days.dt.tz_localize(None) + pd.Timedelta(hours=4)
            # A stored day has no time, so a bar with one would not replace it.
            days = days.dt.normalize()
            if not is_crypto:
                # The window's last evening starts the next bar, which is unfinished.
                done = (days <= pd.Timestamp(formatted_end)).to_numpy()
                df, days = df[done], days[done]
            df["date"] = days
            df = self.standardize_ohlc(symbol, df)
            if not is_crypto:
                df = self._drop_unreturned(df, days)
            return self.reader.data_in_timeframe(df, C.TIME, timeframe)

        return self.try_again(
            func=_get_ohlc, symbol=symbol, timeframe=timeframe, **kwargs
        )

    def get_intraday(
        self,
        symbol: str = "",
        min: int = 1,  # noqa: A002
        timeframe: str = "max",
        extra_hrs: bool = False,
        **kwargs: Any,
    ) -> Generator[pd.DataFrame, None, None]:
        """Fetch intraday data from Polygon API.

        Args:
            symbol: The stock/crypto symbol.
            min: Minute interval for data (default: 1).
            timeframe: Time range for data (default: "max").
            extra_hrs: Include extended hours data (default: False).
            **kwargs: Options for try_again, which requests up to
                C.POLY_MAX_AGGS_DAYS dates at once.

        Returns:
            Generator yielding a DataFrame with intraday OHLC data for each
            date. It raises when a request still fails after its retries.
        """

        def _get_aggs(start: str, end: str) -> Any:
            self.obey_free_limit(C.POLY_FREE_DELAY)
            try:
                return self.client.get_aggs(
                    symbol,
                    min,
                    "minute",
                    from_=start,
                    to=end,
                    adjusted=True,
                    limit=C.POLY_MAX_AGGS_LIMIT,
                )
            finally:
                self.log_api_call_time()

        def _get_intraday() -> Generator[pd.DataFrame, None, None]:
            is_crypto = symbol.find("X%3A") == 0
            dates = self.traveller.dates_in_range(timeframe)
            if dates == []:
                raise Exception(f"No dates in timeframe: {timeframe}.")

            for i in range(0, len(dates), C.POLY_MAX_AGGS_DAYS):
                days = dates[i : i + C.POLY_MAX_AGGS_DAYS]
                # Retry here. Calling _get_intraday only builds the generator,
                # so a retry around it would never see a failed request.
                response = self.try_again(
                    func=_get_aggs, start=days[0], end=days[-1], **kwargs
                )
                # get_aggs returns [] for days without bars, such as a holiday
                if not response:
                    continue

                raw = [vars(item) for item in response]
                columns = {
                    "timestamp": "date",
                    "vwap": "average",
                    "transactions": "trades",
                }
                df = pd.DataFrame(raw).rename(columns=columns)
                if is_crypto:
                    df["date"] = pd.to_datetime(df["date"], unit="ms")
                else:
                    df["date"] = (
                        pd.to_datetime(df["date"], unit="ms")
                        .dt.tz_localize("UTC")
                        .dt.tz_convert(C.TZ)
                        .dt.tz_localize(None)
                    )
                bar_dates = df["date"].dt.strftime(C.DATE_FMT)
                for date in days:
                    bars = df[bar_dates == date]
                    if bars.empty:
                        continue
                    filename = self.finder.get_intraday_path(
                        symbol, date, self.provider
                    )
                    bars = self.standardize_ohlc(symbol, bars, filename)
                    yield bars[bars[C.TIME].dt.strftime(C.DATE_FMT) == date]

        return _get_intraday()
