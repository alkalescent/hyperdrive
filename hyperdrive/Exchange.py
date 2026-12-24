"""Cryptocurrency exchange integrations for trading operations."""

import base64
import hashlib
import hmac
import os
import time
import urllib.parse
from collections.abc import Callable, Iterable
from time import monotonic, sleep
from typing import Any

import requests
from binance import Client
from binance.helpers import round_step_size
from dotenv import find_dotenv, load_dotenv

from . import Constants as C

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
        response = requests.request(
            method, url, json=payload, headers=headers, timeout=C.API_TIMEOUT
        )
        if response.ok:
            # A cancelled order answers 204 with no body, so decoding is guarded.
            return response.json() if response.content else None
        else:
            raise RuntimeError(response.text)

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

        Raises:
            Exception: If side is not BUY or SELL.
        """
        pair = self.create_pair(base, quote)
        pair_info = self.get_asset_pair(pair)
        fee = self.get_fee(pair) / 100
        spend_ratio = spend_ratio - fee
        side = side.lower()
        access = "private"
        endpoint = "AddOrder"
        parts = [
            "",
            self.version,
            access,
            endpoint,
        ]
        url = "/".join(parts)

        oflags = ["nompp"]
        balance_label = base
        precision_label = "lot_decimals"

        if side.upper() == C.BUY:
            oflags.append("viqc")
            balance_label = quote
            precision_label = "cost_decimals"
        elif side.upper() != C.SELL:
            raise Exception("Need to specify BUY or SELL side for order")

        balance = self.get_balance()[balance_label]
        amount = spend_ratio * balance
        precision = pair_info[precision_label]
        volume = "{:0.0{}f}".format(amount, precision)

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
        response = self.make_auth_req(url, data)
        return response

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

        Raises:
            Exception: If side is not BUY or SELL.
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

        if side == C.SELL:
            side = self.client.SIDE_SELL
            balance_label = base
            quantity_label = "quantity"
            filters = validated_symbol_info["filters"]
            step_size = None
            for filter in filters:
                if filter["filterType"] == "LOT_SIZE":
                    step_size = float(filter["stepSize"])
            if step_size is None:
                raise ValueError(f"Symbol info for {pair} has no LOT_SIZE filter")
        elif side == C.BUY:
            side = self.client.SIDE_BUY
            balance_label = quote
            quantity_label = "quoteOrderQty"
            precision = int(validated_symbol_info["quoteAssetPrecision"])
        else:
            raise Exception("Need to specify BUY or SELL side for order")

        balance = float(self.client.get_asset_balance(balance_label)["free"])
        amount = spend_ratio * balance

        if side == C.BUY:
            quantity = "{:0.0{}f}".format(amount, precision)
        else:
            quantity = round_step_size(amount, step_size)

        params[quantity_label] = quantity

        params["side"] = side
        fx = self.client.create_test_order if test else self.client.create_order

        order = fx(**params)
        return order


# TODO: nightly pipeline. Fetch the most recent data at 9pm EST, predict with the
# current model, write the prediction back to predict.csv, and record successful
# orders in binance.csv.
