"""Unit tests for Exchange module with mocked API clients.

This test file mocks all external API calls to Binance, Kraken, and Alpaca
for fast, deterministic, offline testing.
"""

import io
import itertools
import sys
import urllib.parse
from collections.abc import Generator
from datetime import UTC, date, datetime, time
from decimal import Decimal
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest
import responses
from binance.exceptions import BinanceAPIException

from hyperdrive import Constants as C
from hyperdrive.Exchange import (
    TradeAsset,
    TradeBalance,
    TradeHolding,
    TradeOrder,
    UnfilledOrderError,
)

# ============================================================
# Sample Response Data
# ============================================================

SAMPLE_BINANCE_ORDER = {
    "symbol": "BTCUSD",
    "orderId": 12345,
    "orderListId": -1,
    "clientOrderId": "test123",
    "transactTime": 1634612257816,
    "price": "0.0000",
    "origQty": "0.00080000",
    "executedQty": "0.00080000",
    "cummulativeQuoteQty": "49.4641",
    "status": "FILLED",
    "timeInForce": "GTC",
    "type": "MARKET",
    "side": "BUY",
    "fills": [
        {
            "price": "61830.1400",
            "qty": "0.00080000",
            "commission": "0.0500",
            "commissionAsset": "USD",
            "tradeId": 24328534,
        }
    ],
}

SAMPLE_KRAKEN_ORDER = {
    "closetm": 1671356188.5147808,
    "opentm": 1671356188.5141125,
    "cost": "5.41340502",
    "descr": {
        "order": "sell 5.41394641 USDCUSD @ market",
        "ordertype": "market",
        "pair": "USDCUSD",
        "type": "sell",
    },
    "fee": "0.01082681",
    "price": "0.9999",
    "status": "closed",
    "vol": "5.41394641",
    "vol_exec": "5.41394641",
    "trades": ["TZX2YO-WCZN5-6GIH3E"],
    "order_id": "OD74VW-UPIQ7-A47XCN",
}

SAMPLE_KRAKEN_TRADE = {
    "cost": "5.41340502",
    "fee": "0.01082681",
    "pair": "USDCUSD",
    "price": "0.99990000",
    "time": 1671356188.5147705,
    "type": "sell",
    "vol": "5.41394641",
    "trade_id": "TZX2YO-WCZN5-6GIH3E",
}

# The example body on Alpaca's Get US Market Clock page (read 2026-12-01).
SAMPLE_ALPACA_CLOCK = {
    "is_open": True,
    "next_close": "2025-06-24T16:00:00-04:00",
    "next_open": "2025-06-25T09:30:00-04:00",
    "timestamp": "2025-06-24T14:15:22-04:00",
}


# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def mock_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set up mock environment variables."""
    monkeypatch.setenv("BINANCE_KEY", "test_key")
    monkeypatch.setenv("BINANCE_SECRET", "test_secret")
    monkeypatch.setenv("BINANCE_TESTNET_KEY", "test_key")
    monkeypatch.setenv("BINANCE_TESTNET_SECRET", "test_secret")
    monkeypatch.setenv("KRAKEN_KEY", "test_kraken_key")
    monkeypatch.setenv("KRAKEN_SECRET", "dGVzdF9rcmFrZW5fc2VjcmV0")  # base64
    monkeypatch.setenv("ALPACA_PAPER", "test_alpaca_key")
    monkeypatch.setenv("ALPACA_PAPER_SECRET", "test_alpaca_secret")
    monkeypatch.setenv("TEST", "true")


@pytest.fixture
def mock_binance_client(mock_env_vars: None) -> Generator[MagicMock, None, None]:
    """Mock Binance Client."""
    with patch("hyperdrive.Exchange.Client") as MockClient:
        client = MagicMock()

        # Mock constants
        client.ORDER_TYPE_MARKET = "MARKET"
        client.SIDE_BUY = "BUY"
        client.SIDE_SELL = "SELL"

        # Mock get_symbol_info
        client.get_symbol_info.return_value = {
            "baseAsset": "BTC",
            "quoteAsset": "USD",
            "baseAssetPrecision": 8,
            "quoteAssetPrecision": 4,
            "filters": [
                {
                    "filterType": "LOT_SIZE",
                    "minQty": "0.00001000",
                    "stepSize": "0.00000100",
                },
                {"filterType": "MIN_NOTIONAL", "minNotional": "10.0000"},
            ],
        }

        # Mock get_asset_balance
        client.get_asset_balance.return_value = {"free": "1000.00", "locked": "0"}

        # Mock create_order / create_test_order
        client.create_order.return_value = SAMPLE_BINANCE_ORDER.copy()
        client.create_test_order.return_value = {}

        MockClient.return_value = client
        yield client


@pytest.fixture
def binance(mock_binance_client: MagicMock) -> Any:
    """Create Binance instance with mocked client."""
    from hyperdrive.Exchange import Binance

    return Binance(testnet=True)


@pytest.fixture
def mock_kraken_api(
    mock_env_vars: None,
) -> Generator[responses.RequestsMock, None, None]:
    """Mock Kraken API responses."""
    with responses.RequestsMock(assert_all_requests_are_fired=False) as rsps:
        base = "https://api.kraken.com"

        # Mock Balance
        rsps.add(
            responses.POST,
            f"{base}/0/private/Balance",
            json={"result": {"XXBT": "0.5", "ZUSD": "1000"}, "error": []},
        )

        # Mock AssetPairs
        rsps.add(
            responses.GET,
            f"{base}/0/public/AssetPairs",
            json={
                "result": {
                    "XXBTZUSD": {
                        "lot_decimals": 8,
                        "cost_decimals": 5,
                        "ordermin": "0.0001",
                        "costmin": "0.5",
                    }
                },
                "error": [],
            },
        )

        # Mock TradeVolume (for fees)
        rsps.add(
            responses.POST,
            f"{base}/0/private/TradeVolume",
            json={"result": {"fees": {"XXBTZUSD": {"fee": "0.26"}}}, "error": []},
        )

        # Mock AddOrder
        rsps.add(
            responses.POST,
            f"{base}/0/private/AddOrder",
            json={"result": {"txid": ["ORDER123"]}, "error": []},
        )

        # Mock QueryOrders
        rsps.add(
            responses.POST,
            f"{base}/0/private/QueryOrders",
            json={"result": {"OD74VW-UPIQ7-A47XCN": SAMPLE_KRAKEN_ORDER}, "error": []},
        )

        # Mock QueryTrades
        rsps.add(
            responses.POST,
            f"{base}/0/private/QueryTrades",
            json={"result": {"TZX2YO-WCZN5-6GIH3E": SAMPLE_KRAKEN_TRADE}, "error": []},
        )

        # Mock Ticker
        rsps.add(
            responses.GET,
            f"{base}/0/public/Ticker",
            json={"result": {"XXBTZUSD": {"c": ["50000.00"]}}, "error": []},
        )

        yield rsps


@pytest.fixture
def kraken(mock_env_vars: None, mock_kraken_api: responses.RequestsMock) -> Any:
    """Create Kraken instance with mocked API."""
    from hyperdrive.Exchange import Kraken

    return Kraken(test=True)


@pytest.fixture
def mock_alpaca_api(
    mock_env_vars: None,
) -> Generator[responses.RequestsMock, None, None]:
    """Mock Alpaca API responses."""
    with responses.RequestsMock(assert_all_requests_are_fired=False) as rsps:
        base = "https://paper-api.alpaca.markets/v2"

        # Mock account
        rsps.add(
            responses.GET,
            f"{base}/account",
            json={"status": "ACTIVE", "buying_power": "10000"},
        )

        # Mock positions
        rsps.add(
            responses.GET,
            f"{base}/positions",
            json=[{"symbol": "LTC/USD", "qty": "0.1", "market_value": "10.00"}],
        )

        # Mock create order
        rsps.add(
            responses.POST,
            f"{base}/orders",
            json={"id": "order123", "status": "filled", "symbol": "LTC/USD"},
        )

        # Mock get order
        rsps.add(
            responses.GET,
            f"{base}/orders/order123",
            json={"id": "order123", "status": "filled"},
        )

        # Mock delete position
        rsps.add(
            responses.DELETE,
            f"{base}/positions/LTC/USD",
            json={"id": "close123", "status": "filled"},
        )

        # Mock 404 for invalid routes/orders
        rsps.add(responses.GET, f"{base}/not_a_real_route", status=404)
        rsps.add(responses.GET, f"{base}/orders/not_a_real_id", status=404)

        yield rsps


@pytest.fixture
def alpaca(mock_env_vars: None, mock_alpaca_api: responses.RequestsMock) -> Any:
    """Create AlpacaEx instance with mocked API."""
    from hyperdrive.Exchange import AlpacaEx

    return AlpacaEx(paper=True)


@pytest.fixture
def fake_clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Move time only while the code sleeps, so no test waits."""
    now = [0.0]

    def pass_time(seconds: float) -> None:
        now[0] += seconds
        # A wait without an end would hang the run, since no real time passes.
        assert now[0] < 3600, "still waiting after an hour"

    monkeypatch.setattr("hyperdrive.Exchange.monotonic", lambda: now[0])
    monkeypatch.setattr("hyperdrive.Exchange.sleep", pass_time)
    return now


# ============================================================
# Test Classes
# ============================================================


def test_paper_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the paper host and paper credentials on a normal workflow run."""
    from hyperdrive.Exchange import AlpacaEx

    monkeypatch.setattr(C, "TEST", False)
    monkeypatch.setenv("ALPACA_PAPER", "paper-key")
    monkeypatch.setenv("ALPACA_PAPER_SECRET", "paper-secret")
    with responses.RequestsMock() as api:
        api.get(
            "https://paper-api.alpaca.markets/v2/account",
            json={"status": "ACTIVE"},
            match=[
                responses.matchers.header_matcher(
                    {
                        "APCA-API-KEY-ID": "paper-key",
                        "APCA-API-SECRET-KEY": "paper-secret",
                    }
                )
            ],
        )
        broker = AlpacaEx(token="live-key", secret="live-secret", paper=True)
        assert broker.get_account() == {"status": "ACTIVE"}


class TestAlpacaEx:
    """Unit tests for AlpacaEx class."""

    def test_init(self, alpaca: Any) -> None:
        """Test AlpacaEx initialization."""
        assert hasattr(alpaca, "base")
        assert alpaca.base == "https://paper-api.alpaca.markets"
        assert hasattr(alpaca, "version")
        assert hasattr(alpaca, "token")
        assert hasattr(alpaca, "secret")

    def test_make_request_success(self, alpaca: Any) -> None:
        """Test successful API request."""
        result = alpaca.make_request("GET", "account")
        assert result["status"] == "ACTIVE"

    def test_make_request_failure(self, alpaca: Any) -> None:
        """Test failed API request raises exception."""
        with pytest.raises(RuntimeError):
            alpaca.make_request("GET", "not_a_real_route")

    def test_make_request_uses_request_timeout(self, alpaca: Any) -> None:
        """Bound Alpaca requests so a stalled connection cannot hang the job."""
        response = MagicMock(ok=True, content=b"{}")
        response.json.return_value = {}

        with patch(
            "hyperdrive.Exchange.requests.request", return_value=response
        ) as request:
            alpaca.make_request("GET", "account")

        assert request.call_args.kwargs["timeout"] == C.API_TIMEOUT

    def test_get_positions(self, alpaca: Any) -> None:
        """Test getting positions."""
        positions = alpaca.get_positions()
        assert len(positions) == 1
        assert positions[0]["symbol"] == "LTC/USD"

    def test_get_account(self, alpaca: Any) -> None:
        """Test getting account info."""
        account = alpaca.get_account()
        assert account["status"] == "ACTIVE"
        assert account["buying_power"] == "10000"

    def test_create_order(self, alpaca: Any) -> None:
        """Test creating an order."""
        order = alpaca.create_order("LTC/USD", "buy", 10)
        assert order["id"] == "order123"
        assert order["status"] == "filled"

    def test_get_order(
        self, alpaca: Any, mock_alpaca_api: responses.RequestsMock
    ) -> None:
        """Test getting order by ID."""
        # Add specific order response
        mock_alpaca_api.add(
            responses.GET,
            "https://paper-api.alpaca.markets/v2/orders/order123",
            json={"id": "order123", "status": "filled"},
        )
        order = alpaca.get_order("order123")
        assert order["status"] == "filled"

    def test_get_order_not_found(self, alpaca: Any) -> None:
        """Test getting non-existent order raises exception."""
        with pytest.raises(RuntimeError):
            alpaca.get_order("not_a_real_id")

    def test_close_position(self, alpaca: Any) -> None:
        """Test closing a position."""
        result = alpaca.close_position("LTC/USD")
        assert result["status"] == "filled"

    def test_fill_orders(
        self, alpaca: Any, mock_alpaca_api: responses.RequestsMock
    ) -> None:
        """Test filling multiple orders."""
        # Add response for the order
        mock_alpaca_api.add(
            responses.POST,
            "https://paper-api.alpaca.markets/v2/orders",
            json={"id": "order456", "status": "filled", "symbol": "ETH/USD"},
        )
        orders = alpaca.fill_orders(
            ["ETH/USD"], alpaca.create_order, side="buy", notional=10
        )
        assert len(orders) == 1
        assert orders[0]["status"] == "filled"


class TestBinance:
    """Unit tests for Binance class."""

    def test_init(self, binance: Any) -> None:
        """Test Binance initialization."""
        assert hasattr(binance, "key")
        assert hasattr(binance, "secret")
        assert hasattr(binance, "client")

    def test_init_mainnet(
        self, mock_env_vars: None, mock_binance_client: MagicMock
    ) -> None:
        """Test Binance initialization with testnet=False."""
        from hyperdrive.Exchange import Binance

        b = Binance(testnet=False)
        assert b.key == "test_key"
        assert b.secret == "test_secret"

    def test_create_pair(self, binance: Any) -> None:
        """Test pair creation."""
        assert binance.create_pair("BTC", "USD") == "BTCUSD"
        assert binance.create_pair("ETH", "USDT") == "ETHUSDT"

    def test_order_buy(self, binance: Any, mock_binance_client: MagicMock) -> None:
        """Test buy order."""
        mock_binance_client.create_test_order.return_value = {}

        binance.order("BTC", "USD", "buy", 0.02, test=True)

        # Verify the client was called correctly
        mock_binance_client.get_symbol_info.assert_called_with("BTCUSD")
        mock_binance_client.get_asset_balance.assert_called_with("USD")
        mock_binance_client.create_test_order.assert_called_once()

    def test_order_sell(self, binance: Any, mock_binance_client: MagicMock) -> None:
        """Test sell order."""
        mock_binance_client.create_test_order.return_value = {}

        binance.order("BTC", "USD", "sell", 1, test=True)

        mock_binance_client.get_asset_balance.assert_called_with("BTC")
        mock_binance_client.create_test_order.assert_called()

    def test_order_invalid_side(self, binance: Any) -> None:
        """Test order with invalid side raises exception."""
        with pytest.raises(Exception, match="Need to specify BUY or SELL"):
            binance.order("BTC", "USD", "invalid", 0.01)


class TestKraken:
    """Unit tests for Kraken class."""

    def test_init(self, kraken: Any) -> None:
        """Test Kraken initialization."""
        assert hasattr(kraken, "key")
        assert hasattr(kraken, "secret")
        assert hasattr(kraken, "version")
        assert hasattr(kraken, "api_url")
        assert kraken.api_url == "https://api.kraken.com"

    def test_gen_nonce(self, kraken: Any) -> None:
        """Test nonce generation."""
        nonce = kraken.gen_nonce()
        assert isinstance(nonce, str)
        assert len(nonce) > 10

    def test_get_signature(self, kraken: Any) -> None:
        """Test signature generation."""
        data = {"nonce": "1234567890"}
        sig = kraken.get_signature("/0/private/Balance", data)
        assert isinstance(sig, str)
        assert len(sig) > 0

    def test_get_balance(self, kraken: Any) -> None:
        """Test getting account balance."""
        balance = kraken.get_balance()
        assert "XXBT" in balance
        assert "ZUSD" in balance
        assert balance["XXBT"] == 0.5
        assert balance["ZUSD"] == 1000.0

    def test_get_asset_pair(self, kraken: Any) -> None:
        """Test getting asset pair info."""
        pair_info = kraken.get_asset_pair("XXBTZUSD")
        assert "lot_decimals" in pair_info
        assert pair_info["lot_decimals"] == 8

    def test_order_invalid_side(self, kraken: Any) -> None:
        """Test order with invalid side raises exception."""
        with pytest.raises(Exception, match="Need to specify BUY or SELL"):
            kraken.order("XXBT", "ZUSD", "invalid", 0.01)

    def test_standardize_order_buy(self, kraken: Any) -> None:
        """Test standardize_order with BUY side adjusts origQty."""
        buy_order = SAMPLE_KRAKEN_ORDER.copy()
        descr = dict(cast(dict[str, str], SAMPLE_KRAKEN_ORDER["descr"]))
        descr["type"] = "buy"
        buy_order["descr"] = descr
        trades = [SAMPLE_KRAKEN_TRADE.copy()]
        std = kraken.standardize_order(buy_order, trades)
        assert std["side"] == "BUY"
        # BUY adjusts origQty by dividing by price
        vol = str(buy_order["vol"])
        assert std["origQty"] != float(vol)

    def test_order_with_test_flag(self, kraken: Any) -> None:
        """Test order with validation (test) flag."""
        result = kraken.order("XXBT", "ZUSD", "sell", 0.005, test=True)
        assert "txid" in result

    def test_order_sends_validate_only_when_testing(
        self, mock_env_vars: None, mock_kraken_api: responses.RequestsMock
    ) -> None:
        """Test AddOrder carries validate when testing and leaves it out otherwise."""
        from hyperdrive.Exchange import Kraken

        def add_order_body() -> dict[str, list[str]]:
            calls = mock_kraken_api.calls
            request = [c.request for c in calls if "AddOrder" in str(c.request.url)][-1]
            return urllib.parse.parse_qs(str(request.body))

        Kraken(test=True).order("XXBT", "ZUSD", "sell", 0.005)
        assert add_order_body()["validate"] == ["True"]

        Kraken().order("XXBT", "ZUSD", "sell", 0.005, test=True)
        assert add_order_body()["validate"] == ["True"]

        Kraken().order("XXBT", "ZUSD", "sell", 0.005)
        assert "validate" not in add_order_body()

    def test_standardize_order(self, kraken: Any) -> None:
        """Test order standardization."""
        order = SAMPLE_KRAKEN_ORDER.copy()
        trades = [SAMPLE_KRAKEN_TRADE.copy()]

        std_order = kraken.standardize_order(order, trades)

        assert std_order["symbol"] == "USDCUSD"
        assert std_order["orderId"] == "OD74VW-UPIQ7-A47XCN"
        assert std_order["status"] == "CLOSED"
        assert std_order["type"] == "MARKET"
        assert std_order["side"] == "SELL"
        assert len(std_order["fills"]) == 1

    def test_get_order(self, kraken: Any) -> None:
        """Test getting order by ID (returns order with order_id added)."""
        # Use the existing fixture mock that already has the right response
        order = kraken.get_order("OD74VW-UPIQ7-A47XCN")
        assert order["order_id"] == "OD74VW-UPIQ7-A47XCN"
        assert "status" in order

    def test_get_trades(self, kraken: Any) -> None:
        """Test getting trades by IDs."""
        trades = kraken.get_trades(["TZX2YO-WCZN5-6GIH3E"])
        assert len(trades) == 1
        assert trades[0]["trade_id"] == "TZX2YO-WCZN5-6GIH3E"

    def test_get_fee(
        self, kraken: Any, mock_kraken_api: responses.RequestsMock
    ) -> None:
        """Test getting trading fees."""
        mock_kraken_api.add(
            responses.POST,
            "https://api.kraken.com/0/private/TradeVolume",
            json={"result": {"fees": {"XXBTZUSD": {"fee": "0.26"}}}, "error": []},
        )
        fee = kraken.get_fee("XXBTZUSD")
        assert fee == 0.26

    def test_get_ticker(
        self, kraken: Any, mock_kraken_api: responses.RequestsMock
    ) -> None:
        """Test getting ticker data."""
        mock_kraken_api.add(
            responses.GET,
            "https://api.kraken.com/0/public/Ticker",
            json={"result": {"XXBTZUSD": {"c": ["50000.00"]}}, "error": []},
        )
        ticker = kraken.get_ticker("XXBTZUSD")
        assert "XXBTZUSD" in ticker

    def test_get_ticker_is_unsigned(
        self, kraken: Any, mock_kraken_api: responses.RequestsMock
    ) -> None:
        """Test the public ticker request sends no API key or signature."""
        kraken.get_ticker("XXBTZUSD")

        request = mock_kraken_api.calls[-1].request
        query = urllib.parse.urlsplit(str(request.url)).query
        assert request.method == "GET"
        assert urllib.parse.parse_qs(query) == {"pair": ["XXBTZUSD"]}
        assert request.headers is not None
        assert "API-Key" not in request.headers
        assert "API-Sign" not in request.headers

    def test_get_price(
        self, kraken: Any, mock_kraken_api: responses.RequestsMock
    ) -> None:
        """Test getting asset price."""
        mock_kraken_api.add(
            responses.GET,
            "https://api.kraken.com/0/public/Ticker",
            json={"result": {"XXBTZUSD": {"c": ["50000.00"]}}, "error": []},
        )
        price = kraken.get_price("XXBTZUSD")
        assert price == 50000.0

    def test_order_buy(
        self, kraken: Any, mock_kraken_api: responses.RequestsMock
    ) -> None:
        """Test buy order."""
        mock_kraken_api.add(
            responses.POST,
            "https://api.kraken.com/0/private/AddOrder",
            json={"result": {"txid": ["BUY123"]}, "error": []},
        )
        result = kraken.order("XXBT", "ZUSD", "buy", 0.01, test=True)
        assert "txid" in result
        request = mock_kraken_api.calls[-1].request
        payload = urllib.parse.parse_qs(str(request.body))
        assert "viqc" in payload["oflags"][0].split(",")

    def test_get_test_side(self, kraken: Any) -> None:
        """Test getting test order side (opposite for testing)."""
        side = kraken.get_test_side("XXBT", "ZUSD")
        assert side in ["buy", "sell"]

    def test_handle_response_with_error(self, kraken: Any) -> None:
        """Test handling response with API error."""
        mock_response = MagicMock()
        mock_response.json.return_value = {"result": {}, "error": ["Test error"]}

        with pytest.raises(Exception, match="Test error"):
            kraken.handle_response(mock_response)

    def test_make_auth_req(
        self, kraken: Any, mock_kraken_api: responses.RequestsMock
    ) -> None:
        """Test making authenticated request."""
        mock_kraken_api.add(
            responses.POST,
            "https://api.kraken.com/0/private/Balance",
            json={"result": {"XXBT": "1.0"}, "error": []},
        )
        result = kraken.make_auth_req("/0/private/Balance")
        assert isinstance(result, dict)

    def test_requests_use_request_timeout(self, kraken: Any) -> None:
        """Bound Kraken requests so a stalled connection cannot hang the job."""
        response = MagicMock()
        response.json.return_value = {"result": {"XXBTZUSD": {}}, "error": []}

        with (
            patch("hyperdrive.Exchange.requests.post", return_value=response) as post,
            patch("hyperdrive.Exchange.requests.get", return_value=response) as get,
        ):
            kraken.make_auth_req("/0/private/Balance")
            kraken.get_asset_pair("XXBTZUSD")
            kraken.get_ticker("XXBTZUSD")

        assert post.call_args.kwargs["timeout"] == C.API_TIMEOUT
        assert [call.kwargs.get("timeout") for call in get.call_args_list] == [
            C.API_TIMEOUT,
            C.API_TIMEOUT,
        ]


class TestOrderSize:
    """Tests for orders that the balance pays and the exchange takes."""

    @pytest.mark.parametrize(
        ("amount", "places", "text"),
        [
            (0.123456789, 8, "0.12345678"),
            (999.996, 2, "999.99"),
            (0.00000001, 8, "0.00000001"),
            (25.0, 0, "25"),
        ],
    )
    def test_round_down(
        self, kraken: Any, amount: float, places: int, text: str
    ) -> None:
        """Never write more than the amount, nor an exponent."""
        assert kraken.round_down(amount, places) == text

    def test_check_size(self, kraken: Any) -> None:
        """Take the minimum itself, and nothing below it or without a size."""
        kraken.check_size("XXBTZUSD", "0.50000", "0.5")
        for size, minimum in (("0.49999", "0.5"), ("0.00000000", 0), (-0.1, 0)):
            with pytest.raises(ValueError, match="too small for an order on XXBTZUSD"):
                kraken.check_size("XXBTZUSD", size, minimum)

    def test_a_free_order_stays_within_the_balance(
        self, kraken: Any, binance: Any, mock_binance_client: MagicMock
    ) -> None:
        """Without a fee, rounding to the nearest would ask for more than there is."""
        balances = {"XXBT": 0.123456789, "ZUSD": 25.123456789}
        kraken.get_balance = MagicMock(return_value=balances)
        kraken.get_fee = MagicMock(return_value=0)
        assert kraken.build_order("XXBT", "ZUSD", "sell")["volume"] == "0.12345678"
        assert kraken.build_order("XXBT", "ZUSD", "buy")["volume"] == "25.12345"

        mock_binance_client.get_asset_balance.return_value = {"free": "25.12999"}
        with patch.object(C, "BINANCE_FEE", 0):
            order = binance.build_order("BTC", "USD", "buy")
        assert order["quoteOrderQty"] == "25.1299"

    @pytest.mark.parametrize(
        ("side", "balances"),
        [
            ("buy", {"ZUSD": 0.5}),
            ("buy", {"XXBT": 1.0}),
            ("sell", {"XXBT": 0.0001}),
            ("sell", {"ZUSD": 1000.0}),
        ],
        ids=[
            "little to buy with",
            "none to buy with",
            "little to sell",
            "none to sell",
        ],
    )
    def test_kraken_order_too_small_is_not_sent(
        self,
        kraken: Any,
        mock_kraken_api: responses.RequestsMock,
        side: str,
        balances: dict[str, float],
    ) -> None:
        """The fee takes these balances below the pair's minimum."""
        kraken.get_balance = MagicMock(return_value=balances)

        with pytest.raises(ValueError, match="too small"):
            kraken.order("XXBT", "ZUSD", side)

        urls = [str(call.request.url) for call in mock_kraken_api.calls]
        assert not [url for url in urls if "AddOrder" in url]

    @pytest.mark.parametrize(
        ("side", "balance"),
        [
            ("buy", {"free": "10.00"}),
            ("buy", None),
            ("sell", {"free": "0.00001"}),
            ("sell", None),
        ],
    )
    def test_binance_order_too_small_is_not_sent(
        self,
        binance: Any,
        mock_binance_client: MagicMock,
        side: str,
        balance: dict[str, str] | None,
    ) -> None:
        """The fee takes these balances below the symbol's minimum."""
        mock_binance_client.get_asset_balance.return_value = balance

        with pytest.raises(ValueError, match="too small"):
            binance.order("BTC", "USD", side)

        mock_binance_client.create_order.assert_not_called()

    def test_binance_sells_a_small_amount_as_plain_text(
        self, binance: Any, mock_binance_client: MagicMock
    ) -> None:
        """A float would go out as 8.9e-05, which Binance refuses for its characters."""
        mock_binance_client.get_asset_balance.return_value = {"free": "0.00009"}
        with patch.object(C, "BINANCE_FEE", 0.001):
            order = binance.build_order("BTC", "USD", "sell")
        assert order["quantity"] == "0.000089"

    def test_binance_minimum_goes_by_either_name(
        self, binance: Any, mock_binance_client: MagicMock
    ) -> None:
        """Read the least value of an order from the NOTIONAL filter as well."""
        info = mock_binance_client.get_symbol_info.return_value
        info["filters"][1]["filterType"] = "NOTIONAL"

        with pytest.raises(ValueError, match="too small"):
            binance.order("BTC", "USD", "buy", 0.01)


class TestClientId:
    """Tests for finding an order by an ID of our own."""

    ID = "hd-2026-12-25"

    def test_kraken_order_carries_the_id(
        self, kraken: Any, mock_kraken_api: responses.RequestsMock
    ) -> None:
        """Send the ID with the order, and none when there is none."""
        kraken.place_order(kraken.build_order("XXBT", "ZUSD", "buy", client_id=self.ID))

        body = urllib.parse.parse_qs(str(mock_kraken_api.calls[-1].request.body))
        assert body["cl_ord_id"] == [self.ID]
        assert "cl_ord_id" not in kraken.build_order("XXBT", "ZUSD", "buy")

    @pytest.mark.parametrize(
        ("open_ids", "closed_ids", "found"),
        [
            (["A"], [], {"txid": ["A"]}),
            ([], ["A"], {"txid": ["A"]}),
            # It closed between the two requests.
            (["A"], ["A"], {"txid": ["A"]}),
            ([], [], None),
        ],
    )
    def test_kraken_finds_an_order(
        self,
        kraken: Any,
        open_ids: list[str],
        closed_ids: list[str],
        found: dict[str, list[str]] | None,
    ) -> None:
        """Look among open and closed orders, and answer as place_order does."""
        kraken.make_auth_req = MagicMock(
            side_effect=[
                {"open": {id: {} for id in open_ids}},
                {"closed": {id: {} for id in closed_ids}, "count": len(closed_ids)},
            ]
        )

        assert kraken.find_order(self.ID, "XXBTZUSD") == found
        assert [call.args for call in kraken.make_auth_req.call_args_list] == [
            ("/0/private/OpenOrders", {"cl_ord_id": self.ID}),
            ("/0/private/ClosedOrders", {"cl_ord_id": self.ID}),
        ]

    def test_kraken_does_not_choose_between_two_orders(self, kraken: Any) -> None:
        """Kraken lets a closed order's ID be used again."""
        kraken.make_auth_req = MagicMock(
            side_effect=[{"open": {"A": {}}}, {"closed": {"B": {}}}]
        )
        with pytest.raises(RuntimeError, match=f"2 orders have the ID {self.ID}"):
            kraken.find_order(self.ID, "XXBTZUSD")

    def test_binance_order_carries_the_id(
        self, binance: Any, mock_binance_client: MagicMock
    ) -> None:
        """Send the ID with the order, and none when there is none."""
        binance.place_order(binance.build_order("BTC", "USD", "buy", client_id=self.ID))

        sent = mock_binance_client.create_order.call_args.kwargs
        assert sent["newClientOrderId"] == self.ID
        assert "newClientOrderId" not in binance.build_order("BTC", "USD", "buy")

    def test_binance_finds_an_order(
        self, binance: Any, mock_binance_client: MagicMock
    ) -> None:
        """Ask by the ID, and tell a missing order from a request that failed."""
        find = mock_binance_client.get_order
        find.return_value = SAMPLE_BINANCE_ORDER
        assert binance.find_order(self.ID, "BTCUSD") == SAMPLE_BINANCE_ORDER
        find.assert_called_once_with(symbol="BTCUSD", origClientOrderId=self.ID)

        missing = '{"code": -2013, "msg": "Order does not exist."}'
        find.side_effect = BinanceAPIException(MagicMock(), 400, missing)
        assert binance.find_order(self.ID, "BTCUSD") is None

        refused = '{"code": -1003, "msg": "Too many requests."}'
        find.side_effect = BinanceAPIException(MagicMock(), 429, refused)
        with pytest.raises(BinanceAPIException, match="Too many requests"):
            binance.find_order(self.ID, "BTCUSD")


class TestKrakenAwaitOrder:
    """Tests for recording a Kraken order that has not closed when first read."""

    # A market buy before it trades. Kraken adds closetm and trades later.
    PLACED = {
        "opentm": 1671356188.5,
        "descr": {"ordertype": "market", "pair": "XBTUSD", "type": "buy"},
        "order_id": "OD74VW-UPIQ7-A47XCN",
        "price": "0.00000",
        "status": "pending",
        "vol": "5.41000",
        "vol_exec": "0.00000000",
    }

    def test_waits_until_the_order_closes(
        self, kraken: Any, fake_clock: list[float]
    ) -> None:
        """Poll past a pending order, a failed read, and an open order."""
        kraken.get_order = MagicMock(
            side_effect=[
                self.PLACED,
                Exception(["EService:Unavailable"]),
                {**self.PLACED, "status": "open"},
                SAMPLE_KRAKEN_ORDER,
            ]
        )

        order = kraken.await_order("OD74VW-UPIQ7-A47XCN")

        assert order["status"] == "CLOSED"
        assert [fill["tradeId"] for fill in order["fills"]] == ["TZX2YO-WCZN5-6GIH3E"]
        assert fake_clock == [3 * C.KRAKEN_POLL_DELAY]

    def test_asks_again_for_the_trades_of_a_closed_order(
        self, kraken: Any, fake_clock: list[float]
    ) -> None:
        """One failed request must not lose the record of a closed order."""
        trades = kraken.get_trades(SAMPLE_KRAKEN_ORDER["trades"])
        kraken.get_order = MagicMock(return_value=SAMPLE_KRAKEN_ORDER)
        kraken.get_trades = MagicMock(
            side_effect=[Exception(["EService:Unavailable"]), trades]
        )

        order = kraken.await_order("OD74VW-UPIQ7-A47XCN")

        assert [fill["tradeId"] for fill in order["fills"]] == ["TZX2YO-WCZN5-6GIH3E"]
        assert fake_clock == [C.KRAKEN_POLL_DELAY]
        # A second read of the order would use up the call that its trades need.
        kraken.get_order.assert_called_once()

    @pytest.mark.parametrize(("status", "waited"), [("open", 300), ("canceled", 0)])
    def test_records_an_order_that_did_not_trade(
        self, kraken: Any, fake_clock: list[float], status: str, waited: float
    ) -> None:
        """Return an order without closetm, trades, or a price to convert with."""
        kraken.get_order = MagicMock(return_value={**self.PLACED, "status": status})

        order = kraken.await_order("OD74VW-UPIQ7-A47XCN")

        assert order["status"] == status.upper()
        assert order["orderId"] == "OD74VW-UPIQ7-A47XCN"
        assert order["transactTime"] == 1671356188500
        assert order["origQty"] is None
        assert order["executedQty"] == 0
        assert order["fills"] == []
        assert fake_clock == [waited]

    @pytest.mark.parametrize("reads", [[], [PLACED]], ids=["never", "while pending"])
    def test_order_that_cannot_be_read_fails(
        self, kraken: Any, fake_clock: list[float], reads: list[dict[str, Any]]
    ) -> None:
        """An order last read before it traded must not be recorded as pending."""
        outage = itertools.repeat(Exception(["EService:Unavailable"]))
        kraken.get_order = MagicMock(side_effect=itertools.chain(reads, outage))

        with pytest.raises(TimeoutError, match="OD74VW-UPIQ7-A47XCN"):
            kraken.await_order("OD74VW-UPIQ7-A47XCN")

        assert fake_clock == [C.ORDER_FILL_TIMEOUT]

    def test_get_trades_asks_for_at_most_twenty(self, kraken: Any) -> None:
        """Kraken answers for at most 20 trade IDs in one request."""
        ids = [f"T{number}" for number in range(45)]
        asked: list[list[str]] = []

        def query(url: str, data: dict[str, Any]) -> dict[str, dict[str, str]]:
            asked.append(data["txid"].split(","))
            return {id: {"vol": "1"} for id in asked[-1]}

        kraken.make_auth_req = query

        assert [trade["trade_id"] for trade in kraken.get_trades(ids)] == ids
        assert [len(batch) for batch in asked] == [20, 20, 5]
        assert kraken.get_trades([]) == []
        assert len(asked) == 3


class TestAlpacaExEdgeCases:
    """Edge case tests for AlpacaEx class."""

    def test_fill_orders_empty(self, alpaca: Any) -> None:
        """Test fill_orders with empty symbols list."""
        orders = alpaca.fill_orders([], alpaca.create_order, side="buy", notional=10)
        assert orders == []

    def test_create_pair(self, alpaca: Any) -> None:
        """Test pair creation - CEX base class uses no separator."""
        # CEX.create_pair returns base+quote without separator
        assert alpaca.create_pair("BTC", "USD") == "BTCUSD"
        assert alpaca.create_pair("ETH", "USDT") == "ETHUSDT"

    def open_order(self, id: str) -> Any:
        """Build an order func that always returns one unfilled order."""

        def submit(symbol: str, **kwargs: Any) -> dict[str, Any]:
            """Stand in for create_order so the loop can be tested alone."""
            return {"id": id, "status": "accepted", "symbol": symbol}

        return submit

    def test_fill_orders_drops_dead_order(
        self,
        alpaca: Any,
        mock_alpaca_api: responses.RequestsMock,
        monkeypatch: pytest.MonkeyPatch,
        fake_clock: list[float],
    ) -> None:
        """Test an order that ended as rejected stops being polled."""
        monkeypatch.setattr(C, "ORDER_FILL_TEST_TIMEOUT", 5)
        mock_alpaca_api.add(
            responses.GET,
            "https://paper-api.alpaca.markets/v2/orders/dead1",
            json={"id": "dead1", "status": "rejected"},
        )

        orders = alpaca.fill_orders(["ETH/USD"], self.open_order("dead1"))

        assert orders == []
        # Returns on the terminal status rather than waiting out the deadline.
        assert fake_clock[0] < 5

    def test_fill_orders_paper_reports_unfilled(
        self,
        alpaca: Any,
        mock_alpaca_api: responses.RequestsMock,
        monkeypatch: pytest.MonkeyPatch,
        fake_clock: list[float],
    ) -> None:
        """Test paper expiry cancels the stragglers without raising."""
        monkeypatch.setattr(C, "ORDER_FILL_TEST_TIMEOUT", 0.2)
        monkeypatch.setattr(C, "ORDER_CANCEL_TIMEOUT", 0.2)
        monkeypatch.setattr(C, "ORDER_POLL_DELAY", 0.05)
        base = "https://paper-api.alpaca.markets/v2"
        mock_alpaca_api.add(
            responses.GET,
            f"{base}/orders/open1",
            json={"id": "open1", "status": "accepted"},
        )
        cancel = mock_alpaca_api.add(
            responses.DELETE, f"{base}/orders/open1", body="", status=204
        )

        assert alpaca.fill_orders(["ETH/USD"], self.open_order("open1")) == []
        # A resting paper order would reserve buying power for every later run.
        assert cancel.call_count == 1

    def test_cancel_orders_clears_the_account(
        self, alpaca: Any, mock_alpaca_api: responses.RequestsMock
    ) -> None:
        """Test every resting order is withdrawn in one call."""
        cancel = mock_alpaca_api.add(
            responses.DELETE,
            "https://paper-api.alpaca.markets/v2/orders",
            json=[{"id": "stale1", "status": 200}, {"id": "stale2", "status": 200}],
            status=207,
        )

        assert len(alpaca.cancel_orders()) == 2
        assert cancel.call_count == 1

    def test_cancel_order_handles_empty_body(
        self, alpaca: Any, mock_alpaca_api: responses.RequestsMock
    ) -> None:
        """Test a 204 cancellation does not fail on an empty body."""
        base = "https://paper-api.alpaca.markets/v2"
        mock_alpaca_api.add(
            responses.DELETE, f"{base}/orders/gone1", body="", status=204
        )
        assert alpaca.cancel_order("gone1") is None


class TestAlpacaClock:
    """Tests for AlpacaEx.get_clock."""

    def test_get_clock_paper(
        self, alpaca: Any, mock_alpaca_api: responses.RequestsMock
    ) -> None:
        """Test the clock is read from the paper host with the paper keys."""
        route = mock_alpaca_api.add(
            responses.GET,
            "https://paper-api.alpaca.markets/v2/clock",
            json=SAMPLE_ALPACA_CLOCK,
        )

        assert alpaca.get_clock() == SAMPLE_ALPACA_CLOCK

        assert route.call_count == 1
        request = route.calls[0].request
        assert request.method == "GET"
        assert request.url == "https://paper-api.alpaca.markets/v2/clock"
        headers = request.headers
        assert headers is not None
        assert headers["APCA-API-KEY-ID"] == "test_alpaca_key"
        assert headers["APCA-API-SECRET-KEY"] == "test_alpaca_secret"

    def test_get_clock_live(
        self, mock_env_vars: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test the clock is read from the live host with the live keys."""
        from hyperdrive.Exchange import AlpacaEx

        # C.TEST is read at import, and AlpacaEx trades on paper whenever it is set.
        monkeypatch.setattr(C, "TEST", False)
        live = AlpacaEx("live_key", "live_secret", paper=False)
        assert live.base == "https://api.alpaca.markets"

        with responses.RequestsMock() as rsps:
            route = rsps.add(
                responses.GET,
                "https://api.alpaca.markets/v2/clock",
                json=SAMPLE_ALPACA_CLOCK,
            )
            assert live.get_clock() == SAMPLE_ALPACA_CLOCK

        request = route.calls[0].request
        assert request.url == "https://api.alpaca.markets/v2/clock"
        headers = request.headers
        assert headers is not None
        assert headers["APCA-API-KEY-ID"] == "live_key"
        assert headers["APCA-API-SECRET-KEY"] == "live_secret"

    @pytest.mark.parametrize("status", [401, 403, 429, 500])
    def test_get_clock_error_status(
        self, alpaca: Any, mock_alpaca_api: responses.RequestsMock, status: int
    ) -> None:
        """Test a non-200 answer raises with the response text."""
        mock_alpaca_api.add(
            responses.GET,
            "https://paper-api.alpaca.markets/v2/clock",
            json={"message": "clock refused"},
            status=status,
        )

        with (
            patch("hyperdrive.Exchange.sleep"),
            pytest.raises(RuntimeError, match="clock refused"),
        ):
            alpaca.get_clock()

    def test_get_clock_uses_request_timeout(self, alpaca: Any) -> None:
        """Bound the clock request so a stalled connection cannot hang the job."""
        response = MagicMock(ok=True, content=b"{}")
        response.json.return_value = {}

        with patch(
            "hyperdrive.Exchange.requests.request", return_value=response
        ) as request:
            alpaca.get_clock()

        assert request.call_args.args == (
            "GET",
            "https://paper-api.alpaca.markets/v2/clock",
        )
        assert request.call_args.kwargs["timeout"] == C.API_TIMEOUT


class TestBinanceEdgeCases:
    """Edge case tests for Binance class."""

    def test_order_real_mode(
        self, binance: Any, mock_binance_client: MagicMock
    ) -> None:
        """Test order in real mode (not test)."""
        mock_binance_client.create_order.return_value = SAMPLE_BINANCE_ORDER.copy()

        result = binance.order("BTC", "USD", "buy", 0.02, test=False)

        mock_binance_client.create_order.assert_called_once()
        assert "orderId" in result

    def test_order_symbol_info_none(
        self, binance: Any, mock_binance_client: MagicMock
    ) -> None:
        """Test order raises when symbol information is absent."""
        mock_binance_client.get_symbol_info.return_value = None
        with pytest.raises(Exception, match="Symbol info not found"):
            binance.order("INVALID", "USD", "buy", 0.01)

    def test_order_sell_without_lot_size(
        self, binance: Any, mock_binance_client: MagicMock
    ) -> None:
        """Test a sell raises ValueError when the symbol has no LOT_SIZE filter."""
        mock_binance_client.get_symbol_info.return_value = {
            "quoteAssetPrecision": 4,
            "filters": [{"filterType": "MIN_NOTIONAL", "minNotional": "10.0000"}],
        }
        with pytest.raises(ValueError, match="LOT_SIZE"):
            binance.order("BTC", "USD", "sell", 1, test=True)
        mock_binance_client.create_test_order.assert_not_called()


@pytest.mark.usefixtures("fake_clock")
class TestAlpacaFillOrders:
    """Tests for AlpacaEx fill_orders with pending orders."""

    def test_orders_that_fill_at_once_are_not_read_again(self, alpaca: Any) -> None:
        """The answer to the placement already holds the fill."""
        alpaca.get_order = MagicMock(return_value={"status": "filled"})

        def mock_order_func(symbol: str, **kwargs: Any) -> dict[str, Any]:
            return {"id": f"order_{symbol}", "status": "filled", "symbol": symbol}

        orders = alpaca.fill_orders(["AAPL", "GOOG"], mock_order_func, side="buy")
        assert len(orders) == 2
        alpaca.get_order.assert_not_called()

    def test_fill_orders_waits_for_pending(
        self, alpaca: Any, mock_alpaca_api: responses.RequestsMock
    ) -> None:
        """Test fill_orders handles pending orders that later fill (lines 52-59)."""
        call_count = {"AAPL": 0}

        def mock_order_func(symbol: str, **kwargs: Any) -> dict[str, Any]:
            # First order is pending, second is filled
            if symbol == "AAPL":
                return {"id": "order_AAPL", "status": "pending", "symbol": symbol}
            return {"id": f"order_{symbol}", "status": "filled", "symbol": symbol}

        # Mock get_order to return filled status after first call
        def mock_get_order(order_id: str) -> dict[str, str]:
            call_count["AAPL"] += 1
            return {"id": order_id, "status": "filled"}

        alpaca.get_order = mock_get_order

        orders = alpaca.fill_orders(["AAPL", "GOOG"], mock_order_func, side="buy")
        assert len(orders) == 2
        assert call_count["AAPL"] >= 1  # get_order was called to check pending


class FakeAccount:
    """Orders whose state changes when a cancellation is requested.

    Attributes:
        orders: Each order's fields as the broker reports them now.
        after_cancel: Fields an order takes on once its cancellation is asked for.
        refused: Orders whose cancellation the broker refuses.
        lost_cancels: How many cancellation requests of an order fail before one
            gets through.
        failed_reads: How many reads of an order fail before one succeeds.
        unplaceable: Symbol that the broker accepts no order for.
        placed: Orders that the broker accepted, in sequence.
        cancelled: Orders whose cancellation was requested, in sequence.
        reads: How often the state of an order was asked for.
    """

    def __init__(
        self,
        orders: dict[str, dict[str, str]],
        after_cancel: dict[str, dict[str, str]] | None = None,
        refused: tuple[str, ...] = (),
        lost_cancels: dict[str, int] | None = None,
        failed_reads: dict[str, int] | None = None,
        unplaceable: str = "",
    ) -> None:
        """Take the orders by ID and how each reacts."""
        self.orders = orders
        self.after_cancel = after_cancel or {}
        self.refused = refused
        self.lost_cancels = lost_cancels or {}
        self.failed_reads = failed_reads or {}
        self.unplaceable = unplaceable
        self.placed: list[str] = []
        self.cancelled: list[str] = []
        self.reads = 0

    def place(self, symbol: str) -> dict[str, str]:
        """Accept an order, using the symbol as its ID."""
        if symbol == self.unplaceable:
            raise RuntimeError("insufficient buying power")
        self.placed.append(symbol)
        return {"id": symbol, "status": "accepted"}

    def get_order(self, id: str) -> dict[str, str]:
        """Report the order, unless a read is set to fail."""
        self.reads += 1
        if self.failed_reads.get(id, 0) > 0:
            self.failed_reads[id] -= 1
            raise RuntimeError("502 Bad Gateway")
        return {"id": id, **self.orders[id]}

    def cancel_order(self, id: str) -> None:
        """Apply a cancellation, and answer as the broker does."""
        self.cancelled.append(id)
        if self.lost_cancels.get(id, 0) > 0:
            self.lost_cancels[id] -= 1
            raise RuntimeError("502 Bad Gateway")
        self.orders[id] = self.after_cancel.get(id, self.orders[id])
        if id in self.refused:
            raise RuntimeError("order is not cancelable")


@pytest.mark.usefixtures("fake_clock")
class TestAlpacaUnfilledOrders:
    """Tests for the fills that fill_orders reports when an order does not fill."""

    def fill(self, alpaca: Any, account: FakeAccount, paper: bool = False) -> Any:
        """Place every order of the account and wait for the fills."""
        alpaca.paper = paper
        alpaca.get_order = account.get_order
        alpaca.cancel_order = account.cancel_order
        return alpaca.fill_orders(list(account.orders), account.place)

    def test_live_timeout_carries_the_orders_that_filled(self, alpaca: Any) -> None:
        """A filled order must reach the caller when another one times out."""
        account = FakeAccount(
            {"a": {"status": "filled"}, "b": {"status": "accepted"}},
            after_cancel={"b": {"status": "canceled", "filled_qty": "0"}},
        )

        with pytest.raises(
            UnfilledOrderError, match="unfilled after 300s: b$"
        ) as error:
            self.fill(alpaca, account)

        assert [order["id"] for order in error.value.orders] == ["a"]
        assert account.cancelled == ["b"]
        # Callers written before this error existed catch a plain timeout.
        assert isinstance(error.value, TimeoutError)

    def test_refused_cancellation_does_not_stop_the_others(self, alpaca: Any) -> None:
        """An order that fills just before its cancellation is a fill."""
        account = FakeAccount(
            {"a": {"status": "new"}, "b": {"status": "new"}},
            after_cancel={"a": {"status": "filled"}, "b": {"status": "canceled"}},
            refused=("a",),
        )

        with pytest.raises(
            UnfilledOrderError, match="unfilled after 300s: b$"
        ) as error:
            self.fill(alpaca, account)

        assert [order["id"] for order in error.value.orders] == ["a"]
        assert sorted(account.cancelled) == ["a", "b"]

    def test_lost_cancellation_is_sent_again(self, alpaca: Any) -> None:
        """An order that stays open can fill after the run has ended."""
        account = FakeAccount(
            {id: {"status": "new"} for id in "abc"},
            after_cancel={
                "a": {"status": "canceled"},
                "b": {"status": "canceled"},
                "c": {"status": "filled"},
            },
            refused=("c",),
            lost_cancels={"a": 2},
        )

        with pytest.raises(
            UnfilledOrderError, match="unfilled after 300s: a, b$"
        ) as error:
            self.fill(alpaca, account)

        assert account.orders["a"]["status"] == "canceled"
        assert sorted(account.cancelled) == ["a", "a", "a", "b", "c"]
        assert [order["id"] for order in error.value.orders] == ["c"]

    # A round takes a second for each open order, so fewer rounds fit in a minute.
    @pytest.mark.parametrize(("count", "refused_rounds"), [(1, 60), (50, 2), (120, 1)])
    def test_cancelling_outlasts_the_request_limit(
        self, alpaca: Any, count: int, refused_rounds: int
    ) -> None:
        """Alpaca can refuse every request until the minute is over."""
        ids = [f"order-{number}" for number in range(count)]
        account = FakeAccount(
            {id: {"status": "new"} for id in ids},
            after_cancel={id: {"status": "canceled"} for id in ids},
            lost_cancels=dict.fromkeys(ids, refused_rounds),
        )

        with pytest.raises(UnfilledOrderError):
            self.fill(alpaca, account)

        assert {order["status"] for order in account.orders.values()} == {"canceled"}

    @pytest.mark.parametrize("paper", [True, False])
    def test_orders_that_all_fill_late_are_returned(
        self, alpaca: Any, paper: bool
    ) -> None:
        """Nothing is missing when the last order fills before its cancellation."""
        account = FakeAccount(
            {"a": {"status": "new"}},
            after_cancel={"a": {"status": "filled"}},
            refused=("a",),
        )

        orders = self.fill(alpaca, account, paper)

        assert [order["id"] for order in orders] == ["a"]

    @pytest.mark.parametrize("when", ["after the cancellation", "on its own"])
    def test_partial_fill_is_reported(
        self, alpaca: Any, capsys: pytest.CaptureFixture[str], when: str
    ) -> None:
        """Shares from an order that ended early are held, but are no full fill."""
        ended = {"status": "canceled", "filled_qty": "1.5"}

        def account() -> FakeAccount:
            if when == "on its own":
                return FakeAccount({"a": ended})
            return FakeAccount({"a": {"status": "new"}}, after_cancel={"a": ended})

        with pytest.raises(UnfilledOrderError, match="filled in part: a$") as error:
            self.fill(alpaca, account())
        assert [order["filled_qty"] for order in error.value.orders] == ["1.5"]

        assert self.fill(alpaca, account(), paper=True) == []
        assert "filled in part: a" in capsys.readouterr().out

    def test_failed_read_does_not_end_the_wait(self, alpaca: Any) -> None:
        """An order stands at the broker whether or not a read succeeds."""
        account = FakeAccount({"a": {"status": "filled"}}, failed_reads={"a": 3})

        orders = self.fill(alpaca, account)

        assert [order["id"] for order in orders] == ["a"]
        assert account.cancelled == []

    @pytest.mark.parametrize("count", [1, 10, 50])
    def test_waiting_leaves_room_below_the_request_limit(
        self, alpaca: Any, fake_clock: list[float], count: int
    ) -> None:
        """Past 200 requests a minute Alpaca refuses all, cancellations included."""
        ids = [f"order-{number}" for number in range(count)]
        account = FakeAccount(
            {id: {"status": "new"} for id in ids},
            after_cancel={id: {"status": "canceled"} for id in ids},
        )

        with pytest.raises(UnfilledOrderError):
            self.fill(alpaca, account)

        assert account.reads / (fake_clock[0] / 60) <= 100

    def test_unconfirmed_cancellation_is_named(self, alpaca: Any) -> None:
        """An order that may still fill must not read as cancelled."""
        account = FakeAccount({"a": {"status": "pending_cancel"}})

        with pytest.raises(UnfilledOrderError, match="not confirmed: a$") as error:
            self.fill(alpaca, account)

        assert error.value.orders == []

    def test_unconfirmed_cancellation_keeps_the_partial_fill(self, alpaca: Any) -> None:
        """Shares seen in the last read are held, whether or not the order ended."""
        account = FakeAccount(
            {"a": {"status": "partially_filled", "filled_qty": "1.5"}},
            after_cancel={"a": {"status": "pending_cancel", "filled_qty": "2"}},
        )

        with pytest.raises(
            UnfilledOrderError, match="not confirmed: a; filled in part: a$"
        ) as error:
            self.fill(alpaca, account)

        assert [order["filled_qty"] for order in error.value.orders] == ["2"]
        # The broker took the request, so it is not sent again.
        assert account.cancelled == ["a"]

    @pytest.mark.parametrize("paper", [True, False])
    def test_failed_placement_sees_the_earlier_orders_through(
        self, alpaca: Any, paper: bool
    ) -> None:
        """Orders placed before the failure are awaited, withdrawn, and reported."""
        account = FakeAccount(
            {"a": {"status": "filled"}, "b": {"status": "new"}, "c": {}, "d": {}},
            after_cancel={"b": {"status": "canceled", "filled_qty": "1.5"}},
            unplaceable="c",
        )

        with pytest.raises(
            UnfilledOrderError, match="^Placing c failed after: a, b; .* in part: b$"
        ) as error:
            self.fill(alpaca, account, paper)

        assert [order["id"] for order in error.value.orders] == ["a", "b"]
        cause = error.value.__cause__
        assert str(cause) == "insufficient buying power"
        assert "order for c may still fill" in getattr(cause, "__notes__", [""])[0]
        assert account.placed == ["a", "b"]
        assert account.cancelled == ["b"]

    @pytest.mark.parametrize("answer", ["filled", "accepted"])
    def test_failed_placement_fails_the_call_when_the_others_fill(
        self, alpaca: Any, answer: str
    ) -> None:
        """The missing order must show, and the fill before it must not be lost."""

        def place(symbol: str) -> dict[str, str]:
            if symbol == "b":
                raise RuntimeError("insufficient buying power")
            return {"id": symbol, "status": answer}

        alpaca.get_order = lambda id: {"id": id, "status": "filled"}

        with pytest.raises(
            UnfilledOrderError, match="^Placing b failed after: a$"
        ) as error:
            alpaca.fill_orders(["a", "b"], place)

        assert [order["id"] for order in error.value.orders] == ["a"]

    def test_answer_without_an_id_sees_the_earlier_orders_through(
        self, alpaca: Any
    ) -> None:
        """An order that cannot be followed is one that could not be placed."""
        account = FakeAccount(
            {"a": {"status": "new"}}, after_cancel={"a": {"status": "canceled"}}
        )
        alpaca.get_order = account.get_order
        alpaca.cancel_order = account.cancel_order

        def place(symbol: str) -> dict[str, str]:
            return account.place(symbol) if symbol == "a" else {"message": "accepted"}

        with pytest.raises(UnfilledOrderError, match="^Placing b failed after: a; "):
            alpaca.fill_orders(["a", "b"], place)

        assert account.cancelled == ["a"]

    def test_failed_first_placement_raises_its_own_error(
        self, alpaca: Any, fake_clock: list[float]
    ) -> None:
        """Nothing stands at the broker yet, so there is nothing to wait for."""
        account = FakeAccount({"a": {}, "b": {}}, unplaceable="a")

        with pytest.raises(RuntimeError, match="insufficient buying power") as error:
            self.fill(alpaca, account)

        assert (
            "order for a may still fill" in getattr(error.value, "__notes__", [""])[0]
        )
        assert account.placed == []
        assert fake_clock == [0.0]

    def test_placed_order_is_logged_before_the_next_one(
        self, alpaca: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A job that is stopped must leave the ID of every order in its log."""
        log = io.BytesIO()
        # A job's output is no terminal, so Python holds lines back until a flush.
        monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(log, newline="\n"))
        logged = []

        def place(symbol: str) -> dict[str, str]:
            logged.append(log.getvalue())
            return {"id": symbol, "status": "filled"}

        alpaca.fill_orders(["a", "b"], place)

        assert logged == [b"", b"Order a placed\n"]

    def test_order_that_ended_without_a_fill_is_left_out(self, alpaca: Any) -> None:
        """A rejected order changes nothing at the broker, so the rest returns."""
        account = FakeAccount(
            {"a": {"status": "filled"}, "b": {"status": "rejected"}},
        )

        assert [order["id"] for order in self.fill(alpaca, account)] == ["a"]


class TestAlpacaMissingCredentials:
    """Test for missing credentials exception."""

    def test_init_missing_credentials(
        self, mock_env_vars: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test AlpacaEx raises exception with missing credentials (line 40)."""
        # Remove Alpaca credentials
        monkeypatch.delenv("ALPACA", raising=False)
        monkeypatch.delenv("ALPACA_SECRET", raising=False)
        monkeypatch.delenv("ALPACA_PAPER", raising=False)
        monkeypatch.delenv("ALPACA_PAPER_SECRET", raising=False)

        from hyperdrive.Exchange import AlpacaEx

        with pytest.raises(Exception, match="missing Alpaca credentials"):
            AlpacaEx(token=None, secret=None, paper=False)


@pytest.mark.parametrize(
    ("symbol", "size", "kind", "tif"),
    [
        ("AAA", {"amount": Decimal("4.20")}, "market", "day"),
        (
            "AAA",
            {"quantity": Decimal(2), "limit_price": Decimal("9.95")},
            "limit",
            "day",
        ),
        ("AAA/USD", {"quantity": Decimal("0.3")}, "market", "ioc"),
    ],
)
def test_rebalance_order(
    alpaca: Any,
    monkeypatch: pytest.MonkeyPatch,
    symbol: str,
    size: dict[str, Decimal],
    kind: str,
    tif: str,
) -> None:
    """Submit a single sizing instruction, without exposing an overnight order."""
    response = {"id": "order", "status": "new", "client_order_id": "fake"}
    request = MagicMock(return_value=response)
    monkeypatch.setattr(alpaca, "make_request", request)
    assert alpaca.submit_trade(symbol, C.BUY, "fake", **size).client_id == "fake"
    keys = {"amount": "notional", "quantity": "qty", "limit_price": "limit_price"}
    payload = {keys[key]: format(value, "f") for key, value in size.items()}
    request.assert_called_once_with(
        "POST",
        "orders",
        payload
        | {
            "symbol": symbol,
            "side": "buy",
            "client_order_id": "fake",
            "type": kind,
            "time_in_force": tif,
        },
    )


@pytest.mark.parametrize("status", [200, 404, 503])
def test_rebalance_lost_post(
    alpaca: Any,
    mock_alpaca_api: responses.RequestsMock,
    monkeypatch: pytest.MonkeyPatch,
    status: int,
) -> None:
    """Look up an ambiguous POST by ID without sending the order again."""
    monkeypatch.setattr("hyperdrive.Exchange.sleep", lambda _: None)
    mock_alpaca_api.replace(
        responses.POST, "https://paper-api.alpaca.markets/v2/orders", status=503
    )
    mock_alpaca_api.get(
        "https://paper-api.alpaca.markets/v2/orders:by_client_order_id?client_order_id=fake",
        status=status,
        json={"id": "order", "status": "filled", "client_order_id": "fake"},
    )
    if status == 200:
        assert alpaca.settle_trade(
            alpaca.submit_trade("AAA", C.BUY, "fake", amount=Decimal(2))
        ).ended
        assert [call.request.method for call in mock_alpaca_api.calls] == [
            "POST",
            "GET",
        ]
    elif status == 404:
        assert alpaca.find_trade_order("fake") is None
    else:
        with pytest.raises(RuntimeError):
            alpaca.find_trade_order("fake")


@pytest.mark.parametrize("tradable", [True, False, None])
def test_rebalance_assets(
    alpaca: Any, mock_alpaca_api: responses.RequestsMock, tradable: bool | None
) -> None:
    """Translate whole-share sizing and reject unknown or disabled symbols."""
    mock_alpaca_api.get(
        "https://paper-api.alpaca.markets/v2/assets/AAA",
        status=404 if tradable is None else 200,
        json={
            "class": "us_equity",
            "status": "active",
            "fractionable": False,
            "tradable": tradable,
        },
    )
    if tradable:
        assert alpaca.get_trade_asset("AAA").quantity_step == 1
    else:
        with pytest.raises(ValueError):
            alpaca.get_trade_asset("AAA")


@pytest.mark.parametrize("holiday", [True, False])
def test_rebalance_calendar(
    alpaca: Any, monkeypatch: pytest.MonkeyPatch, holiday: bool
) -> None:
    """Decode the broker's early close and empty holiday session."""
    calendar = [] if holiday else [{"open": "09:30", "close": "13:00"}]
    monkeypatch.setattr(alpaca, "make_request", lambda *_: calendar)
    session = alpaca.market_session(date(2026, 11, 27))
    if holiday:
        assert session is None
    else:
        opened, close = session
        assert (opened.hour, opened.minute, close.hour) == (9, 30, 13)


@pytest.mark.parametrize("ends", [False, True])
def test_rebalance_settle(
    alpaca: Any, monkeypatch: pytest.MonkeyPatch, ends: bool
) -> None:
    """Confirm terminal cancellation before using any sale proceeds."""
    reports = iter(
        [
            [],
            [{"id": "order", "client_order_id": "fake", "status": "canceled"}]
            if ends
            else [],
        ]
    )
    canceled = []
    monkeypatch.setattr(alpaca, "await_orders", lambda *_: next(reports))
    monkeypatch.setattr(alpaca, "cancel_order", canceled.append)
    previous = TradeOrder("order", "fake", "new", Decimal(0), None)
    if ends:
        assert alpaca.settle_trade(previous).status == "canceled"
    else:
        with pytest.raises(TimeoutError):
            alpaca.settle_trade(previous)
    assert canceled == ["order"]


def test_rebalance_balance(alpaca: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Spend cash alone, and refuse an account that cannot trade from it."""
    account = {
        "equity": "1000.5",
        "cash": "200.25",
        "buying_power": "2201",
        "trading_blocked": False,
        "account_blocked": False,
    }
    monkeypatch.setattr(alpaca, "get_account", lambda: account)
    balance = TradeBalance(Decimal("1000.5"), Decimal("200.25"))
    assert alpaca.get_trade_balance() == balance
    account["buying_power"] = "150"
    assert alpaca.get_trade_balance().cash == 150
    for wrong in (
        {"cash": "-1"},
        {"equity": "0"},
        {"trading_blocked": True},
        {"account_blocked": True},
    ):
        monkeypatch.setattr(alpaca, "get_account", lambda wrong=wrong: account | wrong)
        with pytest.raises(ValueError, match="cannot rebalance"):
            alpaca.get_trade_balance()


def test_rebalance_holdings(alpaca: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Name a coin as its orders do, and refuse a short position."""
    stock = {
        "symbol": "AAA",
        "asset_class": "us_equity",
        "side": "long",
        "qty": "1.5",
        "qty_available": "1",
        "market_value": "30",
    }
    coin = stock | {"symbol": "BTCUSD", "asset_class": "crypto"}
    monkeypatch.setattr(alpaca, "get_positions", lambda: [stock, coin])
    holding = TradeHolding(Decimal("1.5"), Decimal(1), Decimal(30))
    assert alpaca.get_trade_holdings() == {"AAA": holding, "BTC/USD": holding}
    short = stock | {"side": "short", "qty": "-1.5"}
    monkeypatch.setattr(alpaca, "get_positions", lambda: [short])
    with pytest.raises(ValueError, match="Unsupported position"):
        alpaca.get_trade_holdings()


def test_rebalance_coin(alpaca: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Take a coin's order steps from the broker, and trade it in dollars alone."""
    asset = {
        "class": "crypto",
        "status": "active",
        "tradable": True,
        "fractionable": True,
        "min_order_size": "0.00002",
        "min_trade_increment": "0.000000001",
    }
    request = MagicMock(return_value=asset)
    monkeypatch.setattr(alpaca, "make_request", request)
    steps = TradeAsset(True, True, Decimal("0.000000001"), Decimal("0.00002"))
    assert alpaca.get_trade_asset("BTC/USD") == steps
    request.assert_called_once_with("GET", "assets/BTC%2FUSD")
    with pytest.raises(ValueError, match="cannot be traded in USD"):
        alpaca.get_trade_asset("ETH/BTC")


@pytest.mark.parametrize(
    ("symbol", "coin", "route"),
    [
        ("AAA", False, "v2/stocks/quotes/latest"),
        ("BTC/USD", True, "v1beta3/crypto/us/latest/quotes"),
    ],
)
@pytest.mark.parametrize("ask", [30.25, 0])
def test_rebalance_ask(
    alpaca: Any,
    mock_alpaca_api: responses.RequestsMock,
    symbol: str,
    coin: bool,
    route: str,
    ask: float,
) -> None:
    """Read the ask of either market, and refuse the zero of a closed one."""
    mock_alpaca_api.get(
        f"https://data.alpaca.markets/{route}",
        json={"quotes": {symbol: {"ap": ask, "bp": 30.2}}},
        match=[responses.matchers.query_param_matcher({"symbols": symbol})],
    )
    asset = TradeAsset(True, coin)
    if ask:
        assert alpaca.get_trade_ask(symbol, asset) == Decimal("30.25")
    else:
        with pytest.raises(ValueError, match="Invalid ask"):
            alpaca.get_trade_ask(symbol, asset)


def test_rebalance_clock(alpaca: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Read the broker's nanoseconds and Eastern offset."""
    clock = {
        "timestamp": "2026-12-31T15:00:00.123456789-05:00",
        "is_open": True,
        "next_open": "2027-01-04T09:30:00-05:00",
        "next_close": "2026-12-31T16:00:00-05:00",
    }
    monkeypatch.setattr(alpaca, "get_clock", lambda: clock)
    assert alpaca.market_clock() == (
        datetime(2026, 12, 31, 20, 0, 0, 123456, tzinfo=UTC),
        True,
        datetime(2026, 12, 31, 21, tzinfo=UTC),
    )


def test_rebalance_rejects_impossible_holdings(
    alpaca: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A position cannot have more available shares than shares owned."""
    monkeypatch.setattr(
        alpaca,
        "get_positions",
        lambda: [
            {
                "symbol": "AAA",
                "asset_class": "us_equity",
                "side": "long",
                "qty": "1",
                "qty_available": "2",
                "market_value": "30",
            }
        ],
    )
    with pytest.raises(ValueError, match="Unsupported position"):
        alpaca.get_trade_holdings()


def test_rebalance_calendar_offsets(
    alpaca: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The provider's local calendar bells carry the offset for each date."""
    monkeypatch.setattr(
        alpaca, "make_request", lambda *_: [{"open": "09:30", "close": "13:00"}]
    )
    for day, open_hour in ((date(2026, 11, 27), 14), (date(2026, 7, 2), 13)):
        assert alpaca.market_session(day) == (
            datetime.combine(day, time(open_hour, 30), UTC),
            datetime.combine(day, time(open_hour + 4), UTC),
        )


@pytest.mark.parametrize("count", [1, 500])
def test_rebalance_open_ids(
    alpaca: Any, mock_alpaca_api: responses.RequestsMock, count: int
) -> None:
    """Reconcile open orders by client ID and refuse a possibly truncated list."""
    mock_alpaca_api.get(
        "https://paper-api.alpaca.markets/v2/orders?status=open&limit=500",
        json=[
            {"id": f"order-{i}", "client_order_id": f"client-{i}", "status": "new"}
            for i in range(count)
        ],
    )
    if count == 500:
        with pytest.raises(ValueError, match="open order limit"):
            alpaca.get_open_trade_ids()
    else:
        assert alpaca.get_open_trade_ids() == {"client-0"}


def test_rebalance_exchange_records_partial_fill(
    alpaca: Any, fake_clock: list[float], mock_alpaca_api: responses.RequestsMock
) -> None:
    """Read the actual fill after the broker cancels the outstanding quantity."""
    url = "https://paper-api.alpaca.markets/v2/orders/order"
    partial = {
        "id": "order",
        "client_order_id": "client",
        "status": "partially_filled",
        "qty": "3",
        "filled_qty": "1",
        "filled_avg_price": "20.25",
    }
    mock_alpaca_api.get(url, json=partial)
    mock_alpaca_api.get(url, json=partial | {"status": "canceled"})
    order = alpaca.settle_trade(TradeOrder("order", "client", "new", Decimal(0), None))
    assert order == TradeOrder(
        "order", "client", "canceled", Decimal(1), Decimal("20.25")
    )
    assert fake_clock == [C.ORDER_POLL_DELAY]


def test_binance_excludes_locked_balance(
    binance: Any, mock_binance_client: MagicMock
) -> None:
    """Spend only the quote balance the exchange marks as free."""
    mock_binance_client.get_asset_balance.return_value = {
        "asset": "USD",
        "free": "100",
        "locked": "900",
    }
    binance.order("BTC", "USD", C.BUY)
    assert Decimal(
        mock_binance_client.create_order.call_args.kwargs["quoteOrderQty"]
    ) == (Decimal("99.9"))
