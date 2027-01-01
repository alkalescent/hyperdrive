"""Unit tests for Exchange module with mocked API clients.

This test file mocks all external API calls to Binance and Kraken
for fast, deterministic, offline testing. test_AlpacaEx.py tests Alpaca.
"""

import itertools
import urllib.parse
from collections.abc import Generator
from decimal import Decimal
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest
import responses
from binance.exceptions import BinanceAPIException

from hyperdrive import Constants as C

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


# ============================================================
# Test Classes
# ============================================================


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
