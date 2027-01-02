"""Cryptocurrency exchange integrations for trading operations."""

import base64
import hashlib
import hmac
import os
import time
import urllib.parse
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date, datetime
from datetime import time as clock_time
from decimal import ROUND_DOWN, Decimal
from time import monotonic, sleep
from typing import Any

import requests
from dotenv import find_dotenv, load_dotenv

from . import Constants as C
from .Utils import extra

with extra("trade"):
    from binance import Client
    from binance.exceptions import BinanceAPIException

load_dotenv(find_dotenv("config.env"))


class UnfilledOrderError(TimeoutError):
    """Raised when an order does not fill in full or cannot be placed after others.

    Attributes:
        orders: Orders that did fill, in full or in part. The broker holds these
            positions, so the caller has to record them.
    """

    def __init__(self, message: str, orders: list[dict[str, Any]]) -> None:
        """Keep the orders that filled with the message.

        Args:
            message: What happened to the other orders, by ID.
            orders: Orders that filled in full or in part.
        """
        super().__init__(message)
        self.orders = orders


class CEX:
    """Base class for centralized exchange clients.

    Provides common functionality shared by exchange implementations.
    """

    def create_pair(self, base: str, quote: str) -> str:
        """Create a trading pair symbol from base and quote currencies.

        Args:
            base: Base currency symbol (e.g., 'BTC').
            quote: Quote currency symbol (e.g., 'USD').

        Returns:
            Combined trading pair (e.g., 'BTCUSD').
        """
        return f"{base}{quote}"

    def round_down(self, amount: float, places: int) -> str:
        """Write an amount with a number of decimal places.

        Rounded to the nearest, it could be more than the balance it comes from.

        Args:
            amount: Amount to write.
            places: Decimal places to keep.

        Returns:
            The amount as text, never above what was given.
        """
        step = Decimal(1).scaleb(-places)
        return f"{Decimal(str(amount)).quantize(step, ROUND_DOWN):f}"

    def check_size(self, pair: str, size: str | float, minimum: str | float) -> None:
        """Refuse an order that is empty or below the exchange's minimum.

        Args:
            pair: Trading pair symbol.
            size: Size of the order.
            minimum: Smallest size that the exchange takes, in the same currency.

        Raises:
            ValueError: If the order is too small.
        """
        if float(size) <= 0 or float(size) < float(minimum):
            raise ValueError(f"The balance is too small for an order on {pair}")


@dataclass(frozen=True)
class TradeAsset:
    """Order sizing constraints for a USD-traded asset."""

    fractional: bool
    crypto: bool
    quantity_step: Decimal = Decimal("0.000000001")
    minimum_quantity: Decimal = Decimal(0)


@dataclass(frozen=True)
class TradeBalance:
    """Equity and cash available without using margin."""

    equity: Decimal
    cash: Decimal


@dataclass(frozen=True)
class TradeHolding:
    """The quantity, available quantity, and value of a position."""

    quantity: Decimal
    available: Decimal
    value: Decimal


@dataclass(frozen=True)
class TradeOrder:
    """The broker's current report on one order."""

    id: str
    client_id: str
    status: str
    filled_quantity: Decimal
    filled_price: Decimal | None

    @property
    def ended(self) -> bool:
        """Return whether the order can no longer fill."""
        return self.status == "filled" or self.status in C.DEAD_ORDER_STATES


class AlpacaRequestError(RuntimeError):
    """An Alpaca API error with its HTTP status."""

    def __init__(self, status: int, message: str) -> None:
        """Keep the HTTP status for lookup requests."""
        super().__init__(message)
        self.status = status


class AlpacaEx(CEX):
    """Alpaca exchange client for stock and crypto trading.

    Attributes:
        paper: True when trading against the paper account.
        base: Base API URL.
        version: API version string.
        token: API key.
        secret: API secret.
    """

    def __init__(
        self,
        token: str | None = os.environ.get("ALPACA"),
        secret: str | None = os.environ.get("ALPACA_SECRET"),
        paper: bool = False,
    ) -> None:
        """Initialize the Alpaca client.

        Args:
            token: API key. Defaults to ALPACA env var.
            secret: API secret. Defaults to ALPACA_SECRET env var.
            paper: Use paper trading account if True.

        Raises:
            Exception: If credentials are missing.
        """
        super().__init__()
        self.paper = paper or C.TEST
        self.base = f"https://{'paper-' if self.paper else ''}api.alpaca.markets"
        self.version = "v2"
        if self.paper:
            token = os.environ.get("ALPACA_PAPER")
            secret = os.environ.get("ALPACA_PAPER_SECRET")
        if not (token and secret):
            raise Exception("missing Alpaca credentials")
        self.token = token
        self.secret = secret

    def fill_orders(
        self,
        symbols: Iterable[str],
        func: Callable[..., dict[str, Any]],
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Execute orders for multiple symbols and wait for fills.

        Waiting is bounded, and any order still open at the deadline is
        cancelled on either account, since a resting order reserves buying
        power until it is withdrawn. The live account then fails the call, and
        the error carries the orders that did fill, so the caller can record
        them. The paper account reports the cancellations and returns whatever
        filled, since orders not filling outside market hours is expected there.

        When an order cannot be placed, no further one is. The orders before it
        are awaited in the same way, and then the call fails on either account.
        The error names the symbol, since Alpaca can take an order although the
        request for it fails. Such an order has no ID here and is not awaited.

        Args:
            symbols: Symbols to trade.
            func: Order function to call for each symbol.
            **kwargs: Additional arguments for the order function.

        Returns:
            Orders that filled in full. One that ended without any fill, such as
            a rejected order, is left out.

        Raises:
            UnfilledOrderError: If a live order filled only in part, or was still
                open at the deadline and did not fill before its cancellation. On
                either account, if an order could not be placed after others were.
        """
        ended: list[dict[str, Any]] = []
        pending: dict[str, dict[str, Any]] = {}
        failure: Exception | None = None
        unplaced = ""
        for symbol in symbols:
            try:
                order = func(symbol, **kwargs)
                # Logged at once, so the order can be found if the run stops here.
                print(f"Order {order['id']} placed", flush=True)
            except Exception as error:
                error.add_note(
                    f"The order for {symbol} may still fill, unless Alpaca refused it."
                )
                if not (ended or pending):
                    raise
                # The orders before this one stand at the broker, so they are seen
                # through before the call fails.
                failure, unplaced = error, symbol
                break
            if order["status"] == "filled":
                ended.append(order)
            else:
                pending[order["id"]] = order

        timeout = C.ORDER_FILL_TEST_TIMEOUT if self.paper else C.ORDER_FILL_TIMEOUT
        ended += self.await_orders(pending, timeout)

        late = set(pending)
        to_cancel = set(pending)
        deadline = monotonic() + C.ORDER_CANCEL_TIMEOUT
        time_is_up = False
        while pending and not time_is_up:
            # A round lasts longer the more orders are open. The last one starts when
            # the time is up, so it comes after a minute of refused requests.
            time_is_up = monotonic() >= deadline
            for id in to_cancel & set(pending):
                try:
                    self.cancel_order(id)
                    to_cancel.remove(id)
                except (RuntimeError, requests.RequestException) as error:
                    # Alpaca refuses once the order has filled, and the read below
                    # then finds the fill. A request that was lost is sent again.
                    print(f"Order {id} was not cancelled: {error}")
            ended += self.await_orders(pending, C.ORDER_POLL_DELAY)

        orders = [*ended, *pending.values()]
        filled = [order for order in orders if order["status"] == "filled"]
        partial = [
            order
            for order in orders
            if order["status"] != "filled" and float(order.get("filled_qty") or 0) > 0
        ]
        problems = {
            f"Placing {unplaced} failed after": {
                order["id"] for order in orders if failure
            },
            f"Cancelled orders unfilled after {timeout}s": late
            - {order["id"] for order in filled},
            "cancellation not confirmed": set(pending),
            "filled in part": {order["id"] for order in partial},
        }
        message = "; ".join(
            f"{problem}: {', '.join(sorted(ids))}"
            for problem, ids in problems.items()
            if ids
        )
        if failure or (message and not self.paper):
            raise UnfilledOrderError(message, filled + partial) from failure
        if message:
            print(message)
        return filled

    def await_orders(
        self, pending: dict[str, dict[str, Any]], timeout: float
    ) -> list[dict[str, Any]]:
        """Poll open orders until all of them ended or the time is up.

        Args:
            pending: The last read of each open order by its ID. Each one that
                ends is removed.
            timeout: Seconds to wait.

        Returns:
            Orders that ended, whether or not they filled.
        """
        ended: list[dict[str, Any]] = []
        deadline = monotonic() + timeout
        while pending and monotonic() < deadline:
            pause = C.ORDER_POLL_DELAY * len(pending)
            for id in list(pending):
                try:
                    order = self.get_order(id)
                except (RuntimeError, requests.RequestException) as error:
                    # The order stands at the broker, so keep polling it.
                    print(f"Order {id} could not be read: {error}")
                    continue
                if order["status"] in C.DEAD_ORDER_STATES:
                    # Finished at the broker and will not fill any further.
                    print(f"Order {id} ended as {order['status']}")
                elif order["status"] != "filled":
                    pending[id] = order
                    continue
                ended.append(order)
                del pending[id]
            if pending:
                sleep(pause)
        return ended

    def make_request(
        self,
        method: str,
        route: str,
        payload: dict[str, Any] | None = None,
    ) -> Any:
        """Make an authenticated API request.

        Args:
            method: HTTP method (GET, POST, DELETE, etc.).
            route: API endpoint route.
            payload: Request body for POST requests.

        Returns:
            JSON response data.

        Raises:
            RuntimeError: If the request fails.
        """
        payload = payload or {}
        parts = [self.base, self.version, route]
        url = "/".join(parts)
        headers = {
            "accept": "application/json",
            "APCA-API-KEY-ID": self.token,
            "APCA-API-SECRET-KEY": self.secret,
        }
        for attempt in range(C.DEFAULT_RETRIES + 1):
            response = requests.request(
                method, url, json=payload, headers=headers, timeout=C.API_TIMEOUT
            )
            if response.status_code != 429 or attempt == C.DEFAULT_RETRIES:
                break
            # Refused before it reached the book, so a retry cannot double an order
            reset = response.headers.get("X-RateLimit-Reset", "")
            wait = float(reset) - time.time() if reset.isdigit() else 60
            sleep(min(60, max(1, wait)))
        if response.ok:
            # A cancelled order answers 204 with no body, so decoding is guarded.
            return response.json() if response.content else None
        else:
            raise AlpacaRequestError(response.status_code, response.text)

    def get_positions(self) -> Any:
        """Get all open positions.

        Returns:
            List of position data.
        """
        return self.make_request("GET", "positions")

    def close_position(self, symbol: str) -> Any:
        """Close a position for a symbol.

        Args:
            symbol: Trading symbol to close.

        Returns:
            Close order response.
        """
        return self.make_request("DELETE", f"positions/{symbol}")

    def get_order(self, id: str) -> Any:
        """Get order details by ID.

        Args:
            id: Order ID.

        Returns:
            Order data.
        """
        return self.make_request("GET", f"orders/{id}")

    def cancel_order(self, id: str) -> Any:
        """Cancel an open order by ID.

        Args:
            id: Order ID.

        Returns:
            None, since Alpaca answers a cancellation with an empty body.
        """
        return self.make_request("DELETE", f"orders/{id}")

    def cancel_orders(self) -> Any:
        """Cancel every open order on the account.

        An order left resting reserves buying power until it is withdrawn, so
        a run that ends without filling starves the next one. Clearing them
        before ordering keeps a stalled run from blocking the following days.

        Returns:
            Per order cancellation results.
        """
        return self.make_request("DELETE", "orders")

    def get_account(self) -> Any:
        """Get account information.

        Returns:
            Account data including balances.
        """
        return self.make_request("GET", "account")

    def get_clock(self) -> Any:
        """Get the US market clock.

        Returns:
            Clock data with timestamp, is_open, next_open, and next_close. The
            three times are ISO 8601 strings that carry their UTC offsets.
        """
        return self.make_request("GET", "clock")

    def create_order(self, symbol: str, side: str, notional: int | float | str) -> Any:
        """Create a market order by notional value.

        Args:
            symbol: Trading symbol.
            side: 'buy' or 'sell'.
            notional: Dollar amount to trade.

        Returns:
            Order response.
        """
        payload = {
            "symbol": symbol,
            "side": side.lower(),
            "type": "market",
            "notional": str(notional),
            "time_in_force": ("gtc" if symbol in C.ALPC_CRYPTO_SYMBOLS else "day"),
        }
        return self.make_request("POST", "orders", payload)

    def get_trade_asset(self, symbol: str) -> TradeAsset:
        """Return constraints for a tradable USD asset."""
        try:
            asset = self.make_request(
                "GET", f"assets/{urllib.parse.quote(symbol, safe='')}"
            )
        except AlpacaRequestError as error:
            if error.status == 404:
                raise ValueError("Unknown asset") from None
            raise
        kind = asset["class"]
        if (
            asset["status"] != "active"
            or asset["tradable"] is not True
            or kind not in {"us_equity", "crypto"}
            or (kind == "crypto" and not symbol.endswith("/USD"))
        ):
            raise ValueError("Asset cannot be traded in USD")
        fractional = asset["fractionable"] is True
        step = Decimal("0.000000001") if fractional else Decimal(1)
        minimum = Decimal(0)
        if kind == "crypto":
            step = Decimal(str(asset["min_trade_increment"]))
            minimum = Decimal(str(asset["min_order_size"]))
        if not step.is_finite() or step <= 0 or not minimum.is_finite() or minimum < 0:
            raise ValueError("Invalid quantity constraints")
        return TradeAsset(fractional, kind == "crypto", step, minimum)

    def get_trade_balance(self) -> TradeBalance:
        """Return equity and cap spendable cash at the broker's buying power.

        Orders can leave a small debit, which counts as no cash until sales have
        paid it back. A larger one is a loan, and is refused.
        """
        account = self.get_account()
        equity = Decimal(account["equity"])
        cash = Decimal(account["cash"])
        buying_power = Decimal(account["buying_power"])
        if (
            account["trading_blocked"]
            or account["account_blocked"]
            or not all(x.is_finite() for x in (equity, cash, buying_power))
            or equity <= 0
        ):
            raise ValueError("Account cannot rebalance from its available cash")
        if cash < -equity * Decimal(C.CASH_DEBIT_LIMIT):
            raise ValueError("Account cannot rebalance while it owes a loan")
        return TradeBalance(equity, max(Decimal(0), min(cash, buying_power)))

    def get_trade_holdings(self) -> dict[str, TradeHolding]:
        """Return available long positions with canonical asset symbols."""
        holdings = {}
        for item in self.get_positions():
            symbol = item["symbol"]
            if item["asset_class"] == "crypto" and "/" not in symbol:
                symbol = f"{symbol[:-3]}/{symbol[-3:]}"
            quantity = Decimal(item["qty"])
            available = Decimal(item["qty_available"])
            value = Decimal(item["market_value"])
            if (
                item["side"] != "long"
                or symbol in holdings
                or not all(
                    number.is_finite() for number in (quantity, available, value)
                )
                or quantity <= 0
                or not 0 <= available <= quantity
                or value < 0
            ):
                raise ValueError("Unsupported position")
            holdings[symbol] = TradeHolding(quantity, available, value)
        return holdings

    def get_trade_ask(self, symbol: str, asset: TradeAsset) -> Decimal:
        """Read the latest ask for a price-capped buy."""
        headers = {
            "APCA-API-KEY-ID": self.token,
            "APCA-API-SECRET-KEY": self.secret,
        }
        route = (
            "v1beta3/crypto/us/latest/quotes"
            if asset.crypto
            else "v2/stocks/quotes/latest"
        )
        response = requests.get(
            f"https://data.alpaca.markets/{route}",
            headers=headers,
            params={"symbols": symbol},
            timeout=C.API_TIMEOUT,
        )
        response.raise_for_status()
        ask = Decimal(str(response.json()["quotes"][symbol]["ap"]))
        if not ask.is_finite() or ask <= 0:
            raise ValueError("Invalid ask")
        return ask

    def market_clock(self) -> tuple[datetime, bool, datetime]:
        """Return the broker's time, open flag and upcoming close."""
        clock = self.get_clock()
        return (
            datetime.fromisoformat(clock["timestamp"]),
            clock["is_open"] is True,
            datetime.fromisoformat(clock["next_close"]),
        )

    def market_session(self, day: date) -> tuple[datetime, datetime] | None:
        """Return the regular session in Eastern time, including early closes."""
        sessions = self.make_request("GET", f"calendar?start={day}&end={day}")
        if not sessions:
            return None
        opening, close = (
            clock_time.fromisoformat(sessions[0][bell]) for bell in ("open", "close")
        )
        return C.TZ.localize(datetime.combine(day, opening)), C.TZ.localize(
            datetime.combine(day, close)
        )

    @staticmethod
    def _trade_order(raw: dict[str, Any]) -> TradeOrder:
        price = raw.get("filled_avg_price")
        return TradeOrder(
            raw["id"],
            raw["client_order_id"],
            raw["status"],
            Decimal(raw.get("filled_qty") or 0),
            Decimal(price) if price else None,
        )

    def find_trade_order(self, client_id: str) -> TradeOrder | None:
        """Look up an order by client ID, allowing only a 404 as missing."""
        query = urllib.parse.urlencode({"client_order_id": client_id})
        try:
            raw = self.make_request("GET", f"orders:by_client_order_id?{query}")
        except AlpacaRequestError as error:
            if error.status == 404:
                return None
            raise
        return self._trade_order(raw)

    def get_open_trade_ids(self) -> set[str]:
        """Return client IDs of orders still open on the account."""
        orders = self.make_request("GET", "orders?status=open&limit=500")
        if len(orders) == 500:
            raise ValueError("Account open order limit reached")
        return {order["client_order_id"] for order in orders}

    def submit_trade(
        self,
        symbol: str,
        side: str,
        client_id: str,
        *,
        amount: Decimal | None = None,
        quantity: Decimal | None = None,
        limit_price: Decimal | None = None,
    ) -> TradeOrder:
        """Submit or recover an order for this client ID."""
        if (amount is None) == (quantity is None):
            raise ValueError("Supply exactly one order size")
        payload = {
            "symbol": symbol,
            "side": side.lower(),
            "client_order_id": client_id,
            "time_in_force": "ioc" if "/" in symbol else "day",
            "type": "limit" if limit_price is not None else "market",
        }
        if quantity is not None:
            payload["qty"] = format(quantity, "f")
        if amount is not None:
            payload["notional"] = format(amount, "f")
        if limit_price is not None:
            payload["limit_price"] = format(limit_price, "f")
        try:
            raw = self.make_request("POST", "orders", payload)
        except (RuntimeError, requests.RequestException):
            existing = self.find_trade_order(client_id)
            if existing:
                return existing
            raise
        return self._trade_order(raw)

    def settle_trade(self, order: TradeOrder) -> TradeOrder:
        """Wait for a terminal report, cancelling any remainder at the deadline."""
        if order.ended:
            return order
        pending: dict[str, dict[str, Any]] = {order.id: {}}
        timeout = C.ORDER_FILL_TEST_TIMEOUT if self.paper else C.ORDER_FILL_TIMEOUT
        ended = self.await_orders(pending, timeout)
        if ended:
            return self._trade_order(ended[0])
        try:
            self.cancel_order(order.id)
        except (RuntimeError, requests.RequestException):
            # The order may have filled while the cancellation was in flight.
            pass
        ended = self.await_orders(pending, C.ORDER_CANCEL_TIMEOUT)
        if not ended:
            raise TimeoutError("Order settlement failed")
        return self._trade_order(ended[0])


class Kraken(CEX):
    """Kraken exchange client for cryptocurrency trading.

    Attributes:
        key: API key.
        secret: API secret.
        test: Enable test mode.
        api_url: Base API URL.
        version: API version.
    """

    def __init__(
        self,
        key: str | None = None,
        secret: str | None = None,
        test: bool = False,
    ) -> None:
        """Initialize the Kraken client.

        Args:
            key: API key. Defaults to KRAKEN_KEY env var.
            secret: API secret. Defaults to KRAKEN_SECRET env var.
            test: Enable test/validation mode.
        """
        super().__init__()
        self.key = key
        self.secret = secret
        self.test = test
        if not key:
            self.key = os.environ["KRAKEN_KEY"]
        if not secret:
            self.secret = os.environ["KRAKEN_SECRET"]
        self.api_url = "https://api.kraken.com"
        self.version = "0"

    def get_signature(self, urlpath: str, data: dict[str, Any]) -> str:
        """Generate API signature for authenticated requests.

        Args:
            urlpath: API endpoint path.
            data: Request data including nonce.

        Returns:
            Base64-encoded signature string.
        """
        postdata = urllib.parse.urlencode(data)
        encoded = (str(data["nonce"]) + postdata).encode()
        message = urlpath.encode() + hashlib.sha256(encoded).digest()

        mac = hmac.new(base64.b64decode(self.secret or ""), message, hashlib.sha512)
        sigdigest = base64.b64encode(mac.digest())
        return sigdigest.decode()

    def make_auth_req(self, uri_path: str, data: dict[str, Any] | None = None) -> Any:
        """Make an authenticated API request.

        Args:
            uri_path: API endpoint path.
            data: Request data.

        Returns:
            API response result.
        """
        data = data or {}
        data["nonce"] = self.gen_nonce()
        headers: dict[str, str] = {}
        headers["API-Key"] = self.key or ""
        # Equivalent to get_kraken_signature() in the Authentication section of
        # Kraken's REST API docs.
        headers["API-Sign"] = self.get_signature(uri_path, data)
        response = requests.post(
            self.api_url + uri_path, headers=headers, data=data, timeout=C.API_TIMEOUT
        )
        return self.handle_response(response)

    def gen_nonce(self) -> str:
        """Generate a unique nonce for API requests.

        Returns:
            Millisecond timestamp as string.
        """
        return str(int(1000 * time.time()))

    def get_balance(self) -> dict[str, float]:
        """Get account balances for all assets.

        Returns:
            Dictionary mapping asset symbols to balances.
        """
        access = "private"
        endpoint = "Balance"
        parts = [
            "",
            self.version,
            access,
            endpoint,
        ]
        url = "/".join(parts)
        response = self.make_auth_req(url)
        for asset in response:
            response[asset] = float(response[asset])
        return response

    def get_asset_pair(self, pair: str) -> dict[str, Any]:
        """Get trading pair information.

        Args:
            pair: Trading pair symbol.

        Returns:
            Pair configuration and limits.
        """
        access = "public"
        endpoint = "AssetPairs"
        parts = [
            self.api_url,
            self.version,
            access,
            endpoint,
        ]
        url = "/".join(parts)
        params = {"pair": pair}
        response = requests.get(url, params=params, timeout=C.API_TIMEOUT)
        result = self.handle_response(response)[pair]
        return result

    def order(
        self,
        base: str,
        quote: str,
        side: str,
        spend_ratio: float = 1,
        test: bool = False,
    ) -> Any:
        """Place a market order.

        Args:
            base: Base currency.
            quote: Quote currency.
            side: 'buy' or 'sell'.
            spend_ratio: Fraction of balance to use.
            test: Validate order without executing.

        Returns:
            Order response.
        """
        return self.place_order(self.build_order(base, quote, side, spend_ratio, test))

    def build_order(
        self,
        base: str,
        quote: str,
        side: str,
        spend_ratio: float = 1,
        test: bool = False,
        client_id: str | None = None,
    ) -> dict[str, Any]:
        """Size a market order without sending it.

        Args:
            base: Base currency.
            quote: Quote currency.
            side: 'buy' or 'sell'.
            spend_ratio: Fraction of balance to use.
            test: Validate order without executing.
            client_id: ID of our own that find_order can find the order by.

        Returns:
            The request for place_order.

        Raises:
            Exception: If side is not BUY or SELL.
            ValueError: If the balance is too small for an order.
        """
        pair = self.create_pair(base, quote)
        pair_info = self.get_asset_pair(pair)
        fee = self.get_fee(pair) / 100
        spend_ratio = spend_ratio - fee
        side = side.lower()

        oflags = ["nompp"]
        balance_label = base
        precision_label = "lot_decimals"
        minimum_label = "ordermin"

        if side.upper() == C.BUY:
            # viqc makes the volume an amount of the quote currency
            oflags.append("viqc")
            balance_label = quote
            precision_label = "cost_decimals"
            minimum_label = "costmin"
        elif side.upper() != C.SELL:
            raise Exception("Need to specify BUY or SELL side for order")

        # An asset that is missing from the answer has no balance
        balance = self.get_balance().get(balance_label, 0)
        amount = spend_ratio * balance
        volume = self.round_down(amount, pair_info[precision_label])
        self.check_size(pair, volume, pair_info.get(minimum_label, 0))

        data: dict[str, Any] = {
            "ordertype": "market",
            "type": side.lower(),
            "pair": pair,
            "oflags": ",".join(oflags),
            "volume": volume,
        }
        # A bool posts as "True" or "False", so send validate only when testing
        # and keep a live order from depending on how Kraken reads "False".
        if test or self.test:
            data["validate"] = True
        if client_id:
            data["cl_ord_id"] = client_id
        return data

    def place_order(self, order: dict[str, Any]) -> Any:
        """Send an order that build_order sized.

        Args:
            order: The request from build_order.

        Returns:
            Order response.
        """
        access = "private"
        endpoint = "AddOrder"
        parts = [
            "",
            self.version,
            access,
            endpoint,
        ]
        url = "/".join(parts)
        response = self.make_auth_req(url, order)
        return response

    def find_order(self, client_id: str, pair: str) -> dict[str, Any] | None:
        """Find the order that was placed with an ID of our own.

        Args:
            client_id: The client_id that build_order was given.
            pair: Trading pair symbol. Kraken does not ask for it.

        Returns:
            Its transaction ID as place_order returns it, or None without an order.

        Raises:
            RuntimeError: If more than one order has the ID.
        """
        orders: dict[str, Any] = {}
        # In this order, one that closes between the two requests is not missed
        for endpoint, state in (("OpenOrders", "open"), ("ClosedOrders", "closed")):
            url = "/".join(["", self.version, "private", endpoint])
            orders |= self.make_auth_req(url, {"cl_ord_id": client_id})[state]
        if len(orders) > 1:
            raise RuntimeError(f"{len(orders)} orders have the ID {client_id}")
        return {"txid": list(orders)} if orders else None

    def handle_response(self, response: requests.Response) -> Any:
        """Handle API response and check for errors.

        Args:
            response: HTTP response object.

        Returns:
            Result data from response.

        Raises:
            Exception: If response contains errors.
        """
        response = response.json()
        error = response["error"]
        if error:
            raise Exception(error)
        return response["result"]

    def get_order(self, order_id: str) -> dict[str, Any]:
        """Get order details by ID.

        Args:
            order_id: Transaction ID of the order.

        Returns:
            Order data with order_id field added.
        """
        access = "private"
        endpoint = "QueryOrders"
        parts = [
            "",
            self.version,
            access,
            endpoint,
        ]
        url = "/".join(parts)
        data = {"txid": order_id, "trades": True}
        response = self.make_auth_req(url, data)
        order = response[order_id]
        order["order_id"] = order_id
        return order

    def await_order(self, order_id: str) -> dict[str, Any]:
        """Wait for an order to end and return it in the standardized format.

        A market order can still be pending right after it is placed. One that
        is open when the time is up is returned as it stands, so the caller can
        record it either way.

        Args:
            order_id: Transaction ID of the order.

        Returns:
            Standardized order data.

        Raises:
            TimeoutError: If the order or its trades could not be read when the time
                was up. What an earlier read showed may no longer be true.
        """
        order: dict[str, Any] = {}
        deadline = monotonic() + C.ORDER_FILL_TIMEOUT
        while True:
            time_is_up = monotonic() >= deadline
            try:
                # Kraken gives back one call in each pause, so an order that has
                # ended is not read again while its trades are missing.
                if order.get("status") not in C.KRAKEN_ENDED_STATES:
                    order = self.get_order(order_id)
                if time_is_up or order["status"] in C.KRAKEN_ENDED_STATES:
                    trades = self.get_trades(order.get("trades") or [])
                    break
            except Exception as error:
                # The order stands at the exchange, so keep asking for it.
                print(f"Order {order_id} could not be read: {error}")
                if time_is_up:
                    raise TimeoutError(f"Order {order_id} could not be read") from error
            sleep(C.KRAKEN_POLL_DELAY)

        if order["status"] not in C.KRAKEN_ENDED_STATES:
            print(f"Order {order_id} has not ended after {C.ORDER_FILL_TIMEOUT}s")
        return self.standardize_order(order, trades)

    def get_trades(self, trade_ids: list[str]) -> list[dict[str, Any]]:
        """Get trade details for multiple trade IDs.

        Args:
            trade_ids: List of trade transaction IDs.

        Returns:
            List of trade data with trade_id field added.
        """
        access = "private"
        endpoint = "QueryTrades"
        parts = [
            "",
            self.version,
            access,
            endpoint,
        ]
        url = "/".join(parts)
        trades: list[dict[str, Any]] = []
        for start in range(0, len(trade_ids), C.KRAKEN_MAX_TRADE_IDS):
            batch = trade_ids[start : start + C.KRAKEN_MAX_TRADE_IDS]
            data = {"txid": ",".join(batch), "trades": True}
            response = self.make_auth_req(url, data)
            trades += [{**response[id], "trade_id": id} for id in batch]
        return trades

    def standardize_order(
        self, order: dict[str, Any], trades: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Convert Kraken order format to standardized format.

        Args:
            order: Kraken order data.
            trades: List of associated trades.

        Returns:
            Standardized order data compatible with other exchanges.
        """
        std: dict[str, Any] = {}
        std["symbol"] = order["descr"]["pair"]
        std["orderId"] = order["order_id"]
        # Kraken leaves closetm out until the order has closed.
        closed = order.get("closetm", order["opentm"])
        std["transactTime"] = int((closed + order["opentm"]) / 2 * 1000)
        std["price"] = round(float(order["price"]), 10)
        side = order["descr"]["type"].upper()
        origQty: float | None = float(order["vol"])
        if side == C.BUY:
            # Buys are submitted with the viqc flag, so Kraken reports vol in the
            # quote currency. Divide by price to recover base quantity. A stricter
            # test is `"viqc" in order["oflags"].split(",")`. An order that did not
            # trade has no price to divide by.
            origQty = round(origQty / std["price"], 10) if std["price"] else None
        std["origQty"] = origQty
        std["executedQty"] = float(order["vol_exec"])
        std["cummulativeQuoteQty"] = round(std["price"] * std["executedQty"], 10)
        std["status"] = order["status"].upper()
        std["type"] = order["descr"]["ordertype"].upper()
        std["side"] = side

        def standardize_trade(trade: dict[str, Any]) -> dict[str, Any]:
            std_trade: dict[str, Any] = {}
            std_trade["price"] = str(round(float(trade["price"]), 10))
            std_trade["qty"] = trade["vol"]
            std_trade["commission"] = trade["fee"]
            std_trade["tradeId"] = trade["trade_id"]
            return std_trade

        fills = [standardize_trade(trade) for trade in trades]
        std["fills"] = fills
        return std

    def get_test_side(self, base: str, quote: str) -> str:
        """Determine optimal trade side for testing.

        Args:
            base: Base currency.
            quote: Quote currency.

        Returns:
            'buy' or 'sell' based on current balances.
        """
        pair = f"{base}{quote}"
        balances = self.get_balance()
        base_bal = balances[base]
        quote_bal = balances[quote]
        price = self.get_price(pair)
        base_val = base_bal * price
        side = "buy" if quote_bal > base_val else "sell"
        return side

    def get_fee(self, pair: str) -> float:
        """Get trading fee for a pair.

        Args:
            pair: Trading pair symbol.

        Returns:
            Fee as a percentage (e.g., 0.26 for 0.26%).
        """
        access = "private"
        endpoint = "TradeVolume"
        parts = [
            "",
            self.version,
            access,
            endpoint,
        ]
        url = "/".join(parts)
        data = {"pair": pair}
        response = self.make_auth_req(url, data)
        fee = float(response["fees"][pair]["fee"])
        return fee

    def get_ticker(self, pair: str | None = None) -> dict[str, Any]:
        """Get ticker data for a trading pair.

        Args:
            pair: Trading pair symbol. None for all pairs.

        Returns:
            Ticker data including price and volume.
        """
        access = "public"
        endpoint = "Ticker"
        parts = [
            self.api_url,
            self.version,
            access,
            endpoint,
        ]
        url = "/".join(parts)
        # A public endpoint, so the request carries no key or signature
        params = {"pair": pair} if pair else {}
        response = requests.get(url, params=params, timeout=C.API_TIMEOUT)
        return self.handle_response(response)

    def get_price(self, pair: str) -> float:
        """Get current price for a trading pair.

        Args:
            pair: Trading pair symbol.

        Returns:
            Current price as float.
        """
        ticker = self.get_ticker(pair)
        price = float(ticker[pair]["c"][0])
        return price


class Binance(CEX):
    """Binance exchange client for cryptocurrency trading.

    Attributes:
        key: API key.
        secret: API secret.
        client: Binance API client instance.
    """

    def __init__(
        self,
        key: str | None = None,
        secret: str | None = None,
        testnet: bool = False,
    ) -> None:
        """Initialize the Binance client.

        Args:
            key: API key. Defaults to BINANCE_KEY env var.
            secret: API secret. Defaults to BINANCE_SECRET env var.
            testnet: Use testnet if True.
        """
        super().__init__()
        self.key = key
        self.secret = secret
        if not key:
            if testnet:
                self.key = os.environ["BINANCE_TESTNET_KEY"]
            else:
                self.key = os.environ["BINANCE_KEY"]
        if not secret:
            if testnet:
                self.secret = os.environ["BINANCE_TESTNET_SECRET"]
            else:
                self.secret = os.environ["BINANCE_SECRET"]
        self.client = Client(self.key, self.secret, testnet=testnet, tld="us")

    def order(
        self,
        base: str,
        quote: str,
        side: str,
        spend_ratio: float = 1,
        test: bool = False,
    ) -> dict[str, Any]:
        """Place a market order.

        Args:
            base: Base currency.
            quote: Quote currency.
            side: 'BUY' or 'SELL'.
            spend_ratio: Fraction of balance to use.
            test: Validate order without executing.

        Returns:
            Order response data.
        """
        order = self.build_order(base, quote, side, spend_ratio)
        return self.place_order(order, test)

    def build_order(
        self,
        base: str,
        quote: str,
        side: str,
        spend_ratio: float = 1,
        client_id: str | None = None,
    ) -> dict[str, Any]:
        """Size a market order without sending it.

        Args:
            base: Base currency.
            quote: Quote currency.
            side: 'BUY' or 'SELL'.
            spend_ratio: Fraction of balance to use.
            client_id: ID of our own that find_order can find the order by.

        Returns:
            The request for place_order.

        Raises:
            Exception: If side is not BUY or SELL.
            ValueError: If the balance is too small for an order.
        """
        # fee is 0.1%, so max spend_ratio is 99.9%
        spend_ratio = spend_ratio - C.BINANCE_FEE
        pair = self.create_pair(base, quote)
        side = side.upper()
        order_type = self.client.ORDER_TYPE_MARKET
        params: dict[str, Any] = {"symbol": pair, "type": order_type}
        symbol_info = self.client.get_symbol_info(pair)
        if symbol_info:
            validated_symbol_info = symbol_info
        else:
            raise Exception(f"Symbol info not found for {pair}")
        filters = {
            filter["filterType"]: filter for filter in validated_symbol_info["filters"]
        }

        if side == C.SELL:
            side = self.client.SIDE_SELL
            balance_label = base
            quantity_label = "quantity"
            if "LOT_SIZE" not in filters:
                raise ValueError(f"Symbol info for {pair} has no LOT_SIZE filter")
            step_size = Decimal(filters["LOT_SIZE"]["stepSize"])
            minimum = filters["LOT_SIZE"].get("minQty", 0)
        elif side == C.BUY:
            side = self.client.SIDE_BUY
            balance_label = quote
            quantity_label = "quoteOrderQty"
            precision = int(validated_symbol_info["quoteAssetPrecision"])
            # Either filter holds the least value of an order
            notional = filters.get("NOTIONAL") or filters.get("MIN_NOTIONAL") or {}
            minimum = notional.get("minNotional", 0)
        else:
            raise Exception("Need to specify BUY or SELL side for order")

        # None for an asset that is missing from the account
        balance = self.client.get_asset_balance(balance_label) or {"free": 0}
        amount = spend_ratio * float(balance["free"])

        if side == C.BUY:
            quantity = self.round_down(amount, precision)
        else:
            # As text: a float such as 8.9e-05 is refused for its characters
            steps = Decimal(str(amount)) // step_size
            quantity = f"{(steps * step_size).normalize():f}"
        self.check_size(pair, quantity, minimum)

        params[quantity_label] = quantity

        params["side"] = side
        if client_id:
            params["newClientOrderId"] = client_id
        return params

    def place_order(self, order: dict[str, Any], test: bool = False) -> dict[str, Any]:
        """Send an order that build_order sized.

        Args:
            order: The request from build_order.
            test: Validate order without executing.

        Returns:
            Order response data.
        """
        fx = self.client.create_test_order if test else self.client.create_order
        return fx(**order)

    def find_order(self, client_id: str, pair: str) -> dict[str, Any] | None:
        """Find the order that was placed with an ID of our own.

        Args:
            client_id: The client_id that build_order was given.
            pair: Trading pair symbol.

        Returns:
            The order without its fills, or None without an order.

        Raises:
            BinanceAPIException: If Binance refuses the request for another reason.
        """
        try:
            return self.client.get_order(symbol=pair, origClientOrderId=client_id)
        except BinanceAPIException as error:
            if error.code != C.BINANCE_NO_SUCH_ORDER:
                raise
            return None


# TODO: nightly pipeline. Fetch the most recent data at 9pm EST, predict with the
# current model, write the prediction back to predict.csv, and record successful
# orders in binance.csv.
