"""Tests for AlpacaEx in the Exchange module, with Alpaca's API mocked."""

import io
import sys
from collections.abc import Generator
from datetime import UTC, date, datetime, time
from decimal import Decimal, InvalidOperation
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import responses

from hyperdrive import Constants as C
from hyperdrive.Exchange import (
    TradeAsset,
    TradeBalance,
    TradeHolding,
    TradeOrder,
    UnfilledOrderError,
)

# The example body on Alpaca's Get US Market Clock page (read 2026-12-01).
SAMPLE_ALPACA_CLOCK = {
    "is_open": True,
    "next_close": "2025-06-24T16:00:00-04:00",
    "next_open": "2025-06-25T09:30:00-04:00",
    "timestamp": "2025-06-24T14:15:22-04:00",
}


@pytest.fixture
def mock_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set up mock environment variables."""
    monkeypatch.setenv("ALPACA_PAPER", "test_alpaca_key")
    monkeypatch.setenv("ALPACA_PAPER_SECRET", "test_alpaca_secret")
    monkeypatch.setenv("TEST", "true")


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
    # Orders left a small debit, or the broker holds cash back
    for owing in (
        {"cash": "-1", "buying_power": "0"},
        {"cash": "-10.005", "buying_power": "0"},
        {"buying_power": "-5"},
    ):
        monkeypatch.setattr(alpaca, "get_account", lambda owing=owing: account | owing)
        balance = TradeBalance(Decimal("1000.5"), Decimal(0))
        assert alpaca.get_trade_balance() == balance
    for wrong in (
        {"cash": "-10.0051"},
        {"cash": "NaN"},
        {"equity": "NaN"},
        {"buying_power": "NaN"},
        {"cash": "-Infinity"},
        {"equity": "Infinity"},
        {"buying_power": "Infinity"},
        {"equity": "0"},
        {"trading_blocked": True},
        {"account_blocked": True},
    ):
        monkeypatch.setattr(alpaca, "get_account", lambda wrong=wrong: account | wrong)
        with pytest.raises(ValueError, match="cannot rebalance"):
            alpaca.get_trade_balance()
    for field in ("equity", "cash", "buying_power"):
        for faulty in (
            account | {field: "unknown"},
            {key: value for key, value in account.items() if key != field},
        ):
            monkeypatch.setattr(alpaca, "get_account", lambda faulty=faulty: faulty)
            with pytest.raises((KeyError, InvalidOperation)):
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
