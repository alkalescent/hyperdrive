import json
import sys
from contextlib import nullcontext
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from hyperdrive import Constants as C
from hyperdrive import Rebalance as module
from hyperdrive.Exchange import (
    AlpacaEx,
    AlpacaRequestError,
    TradeAsset,
    TradeBalance,
    TradeHolding,
    TradeOrder,
)
from hyperdrive.Rebalance import Rebalance, Target, _client_id
from hyperdrive.Storage import Store

D = Decimal
NOW = datetime(2026, 11, 27, 15, tzinfo=UTC)
FINDER = C.PathFinder()


@pytest.fixture(autouse=True)
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record each wait in place of sleeping."""
    seconds: list[float] = []
    monkeypatch.setattr(module, "sleep", seconds.append)
    return seconds


class Bucket(Store):
    """Support atomic writes and immutable receipts in memory."""

    def __init__(self) -> None:
        """Initialize the fake."""
        self.objects: dict[str, bytes] = {}

    def read_object(self, key: str, *, missing_ok: bool = False) -> bytes | None:
        """Read stored bytes."""
        return self.objects.get(key) if missing_ok else self.objects[key]

    def write_object(self, key: str, body: str | bytes) -> None:
        """Replace the entire object."""
        self.objects[key] = body.encode() if isinstance(body, str) else body

    def create_object(self, key: str, body: str) -> bool:
        """Keep the first write."""
        if key in self.objects:
            return False
        self.write_object(key, body)
        return True


class Broker(AlpacaEx):
    """Fill fake orders and let the test change the session and quotes."""

    def __init__(self) -> None:
        """Initialize the fake."""
        self.paper = True
        self.now = NOW
        self.session = (NOW - timedelta(minutes=30), NOW + timedelta(hours=3))
        self.holiday = False
        self.cash = D(20)
        self.positions = {"AAA": TradeHolding(D(4), D(4), D(80))}
        self.orders: dict[str, TradeOrder] = {}
        self.sent: list[tuple[str, str, dict[str, Decimal]]] = []
        self.refused: dict[str, int] = {}
        self.interrupt = False
        self.partial = False
        self.unrelated = False
        self.whole = False
        self.ask = D(30)
        self.price = self.ask
        self.market_session = Mock(
            side_effect=lambda _: None if self.holiday else self.session
        )
        self.get_trade_asset = Mock(side_effect=self.asset)
        self.get_trade_balance = Mock(
            side_effect=lambda: TradeBalance(D(100), self.cash)
        )
        self.get_trade_holdings = Mock(side_effect=lambda: self.positions.copy())
        self.get_open_trade_ids = Mock(
            side_effect=lambda: {"other"} if self.unrelated else set()
        )
        self.find_trade_order = Mock(side_effect=self.orders.get)
        self.get_trade_ask = Mock(side_effect=lambda *_: self.ask)
        self.settle_trade = Mock(side_effect=lambda order: self.orders[order.client_id])

    def market_clock(self) -> tuple[datetime, bool, datetime]:
        """Report the simulated time."""
        return self.now, self.session[0] <= self.now < self.session[1], self.session[1]

    def next_day(self) -> None:
        """Move to the same time of the next session."""
        self.now += timedelta(days=1)
        opening, close = self.session
        self.session = (opening + timedelta(days=1), close + timedelta(days=1))

    def asset(self, symbol: str) -> TradeAsset:
        """Return the fake asset constraints."""
        if symbol == "BAD":
            raise ValueError("Unknown asset")
        return TradeAsset(
            not self.whole, False, D(1) if self.whole else D("0.000000001")
        )

    def submit_trade(
        self, symbol: str, side: str, client_id: str, **size: Any
    ) -> TradeOrder:
        """Fill once and optionally stop after acceptance."""
        assert client_id not in self.orders
        amount, quantity, limit_price = map(
            size.get, ("amount", "quantity", "limit_price")
        )
        if symbol in self.refused:
            raise AlpacaRequestError(self.refused[symbol], "insufficient buying power")
        self.sent.append((symbol, side, size))
        order = TradeOrder(client_id, client_id, "filled", D(0), None)
        if side == C.SELL:
            holding = self.positions[symbol]
            assert quantity is not None and quantity <= holding.available
            qty = quantity / (2 if self.partial else 1)
            self.cash += qty * 20
            self.positions[symbol] = TradeHolding(
                holding.quantity - qty,
                holding.available - qty,
                holding.value - qty * 20,
            )
            if not self.positions[symbol].quantity:
                del self.positions[symbol]
            order = replace(
                order,
                filled_quantity=qty,
                filled_price=D(20),
                status="canceled" if self.partial else "filled",
            )
        elif limit_price is not None and self.price > limit_price:
            order = replace(order, status="canceled")
        else:
            spend = amount if amount is not None else (quantity or D(0)) * self.price
            assert spend <= self.cash
            self.cash -= spend
            qty = spend / self.price
            self.positions[symbol] = TradeHolding(qty, qty, spend)
            order = replace(order, filled_quantity=qty, filled_price=self.price)
        self.orders[client_id] = order
        if self.interrupt:
            self.interrupt = False
            raise RuntimeError("Stopped after submission")
        return order


def target(
    weights: str = '{"AAA":0,"BBB":0.8}', at: datetime = NOW, id: str = "fake"
) -> bytes:
    """Return target JSON with optional duplicate keys."""
    return f'{{"id":"{id}","time":"{at.isoformat()}","weights":{weights}}}'.encode()


@pytest.mark.parametrize(
    "body",
    [
        target('{"AAA":-0.1}'),
        target('{"AAA":true}'),
        target('{"AAA":NaN}'),
        target('{"AAA":1,"BBB":0.00000000000000000000000000001}'),
        target('{"AAA":0,"AAA":0.9}'),
        target('{"AAA":0,"BAD":0.8}'),
        target('{"BBB":0.8}'),
        target(at=NOW.replace(tzinfo=None)),
        target(at=NOW.astimezone(C.TZ)),
        target()[:-2],
    ],
)
def test_refuse_before_order(body: bytes) -> None:
    """Check schema, total, and every asset and holding before any sale."""
    store, broker = Bucket(), Broker()
    store.write_object(FINDER.get_target_path(), body)
    with pytest.raises(ValueError):
        Rebalance(store, broker).trade(NOW)
    assert not broker.sent and not store.read_object(
        FINDER.get_rebalance_path(True), missing_ok=True
    )


@pytest.mark.parametrize("age", [timedelta(days=5, seconds=1), timedelta(seconds=-1)])
def test_leave_an_untimely_target_alone(age: timedelta) -> None:
    """A target that was never traded in time does not fail each run that follows."""
    store, broker = Bucket(), Broker()
    store.write_object(FINDER.get_target_path(), target(at=NOW - age))
    Rebalance(store, broker).trade(NOW)
    assert not broker.sent


@pytest.mark.parametrize(
    "path", [FINDER.get_target_path(), FINDER.get_rebalance_path(True)]
)
def test_decide_after_a_failed_trade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """A bad target or state fails the run, after the evening's decision is saved."""
    store, broker = Bucket(), Broker()
    store.write_object(path, target()[:-2])
    broker.now = broker.session[1] - timedelta(minutes=2)

    def wait(seconds: float) -> None:
        broker.now += timedelta(seconds=seconds)

    def decide(output: Path) -> None:
        output.write_bytes(target(at=broker.now))

    monkeypatch.setattr(module, "sleep", wait)
    with pytest.raises(ValueError):
        Rebalance(store, broker).run(FINDER.get_target_file(tmp_path), decide)
    saved = store.read_object(FINDER.get_target_path())
    assert saved == target(at=broker.now) and not broker.sent


@pytest.mark.parametrize("partial", [False, True])
def test_recover_sale_before_buy(partial: bool) -> None:
    """Recover an accepted sale and use only actual proceeds before newer work."""
    store, broker = Bucket(), Broker()
    broker.partial = partial
    store.write_object(FINDER.get_target_path(), target())
    rebalance = Rebalance(store, broker)
    broker.interrupt = True
    with pytest.raises(RuntimeError, match="Stopped"):
        rebalance.trade(NOW)
    assert len(broker.sent) == 1
    broker.now += timedelta(seconds=1)
    store.write_object(
        FINDER.get_target_path(),
        target('{"AAA":0,"BBB":0,"CCC":1}', at=broker.now, id="new"),
    )
    # An order that did not fill fails the run once the allocation is recorded
    with pytest.raises(ValueError, match="fill") if partial else nullcontext():
        rebalance.trade(broker.now)
    assert broker.sent == [
        ("AAA", C.SELL, {"quantity": D(4)}),
        ("BBB", C.BUY, {"amount": D(40 if partial else 80)}),
    ]
    assert store.read_object(FINDER.get_rebalance_path(True, "fake"))
    store.write_object(FINDER.get_target_path(), target())
    broker.next_day()
    rebalance.trade(broker.now)
    assert len(broker.sent) == 2


def test_expired_recovery() -> None:
    """Retire an interrupted stale target without reusing its ID."""
    store, broker = Bucket(), Broker()
    broker.interrupt = True
    store.write_object(FINDER.get_target_path(), target())
    rebalance = Rebalance(store, broker)
    with pytest.raises(RuntimeError, match="Stopped"):
        rebalance.trade(NOW)
    days = timedelta(days=6)
    broker.now += days
    broker.session = (
        NOW - timedelta(minutes=10) + days,
        NOW + days + timedelta(hours=2),
    )
    store.write_object(FINDER.get_target_path(), target(at=broker.now))
    rebalance.trade(broker.now)
    assert len(broker.sent) == 1
    receipt = store.read_object(FINDER.get_rebalance_path(True, "fake"))
    assert receipt and json.loads(receipt)["expired"]


@pytest.mark.parametrize(
    "condition", ["gap", "closed", "near close", "unrelated", "expired"]
)
def test_order_boundary(condition: str) -> None:
    """Cap a whole-share buy and recheck the market and age before sending."""
    store, broker = Bucket(), Broker()
    broker.cash, broker.positions, broker.whole, broker.price = D(100), {}, True, D(60)
    broker.unrelated = condition == "unrelated"
    at = NOW - timedelta(days=5) if condition == "expired" else NOW
    store.write_object(FINDER.get_target_path(), target('{"BBB":1}', at=at))
    if condition in {"near close", "closed"}:
        broker.now = broker.session[1] - timedelta(
            seconds=30 if condition == "near close" else 0
        )
    if condition == "expired":
        broker.now += timedelta(seconds=1)
    refusal = {"unrelated": "unrelated open orders", "gap": "did not fill"}.get(
        condition
    )
    with pytest.raises(ValueError, match=refusal) if refusal else nullcontext():
        Rebalance(store, broker).trade(NOW)
    if condition == "gap":
        assert broker.sent == [("BBB", C.BUY, {"quantity": D(3), "limit_price": D(30)})]
    else:
        assert not broker.sent
    assert broker.cash == 100


@pytest.mark.parametrize(
    "case", ["half day", "holiday", "wait open", "no decision", "cut decision"]
)
def test_schedule(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    """Use the broker calendar, wait near a bell and publish only complete output."""
    store, broker = Bucket(), Broker()
    if case == "wait open":
        broker.now = broker.session[0] - timedelta(minutes=30)
        store.write_object(FINDER.get_target_path(), target(at=broker.now))
    else:
        broker.now = broker.session[1] - timedelta(minutes=2)
    broker.holiday = case == "holiday"
    output = FINDER.get_target_file(tmp_path)
    sleeps = []
    decisions = []

    def wait(seconds: float) -> None:
        sleeps.append(seconds)
        broker.now += timedelta(seconds=seconds)

    def decide(path: Path) -> None:
        decisions.append(broker.now)
        if case != "no decision":
            path.write_bytes(target(at=broker.now))
        if case == "cut decision":
            raise RuntimeError("Stopped while writing")

    monkeypatch.setattr(module, "sleep", wait)
    rebalance = Rebalance(store, broker)
    if case == "cut decision":
        with pytest.raises(RuntimeError, match="Stopped"):
            rebalance.run(output, decide)
        assert store.read_object(FINDER.get_target_path(), missing_ok=True) is None
    else:
        rebalance.run(output, decide)
        rebalance.run(output, decide)
    if case == "wait open":
        assert sleeps == [1801] and len(broker.sent) == 2 and not decisions
    elif case == "holiday":
        assert not sleeps and not decisions and not broker.sent
    else:
        assert sleeps == [121] and decisions == [
            broker.session[1] + timedelta(seconds=1)
        ]
        assert not broker.sent
        if case == "half day":
            assert store.read_object(FINDER.get_target_path())


@pytest.mark.parametrize("live", ["", "false", "TRUE", "true"])
def test_entrypoint(monkeypatch: pytest.MonkeyPatch, live: str) -> None:
    """Select the account only through the exact live switch."""
    from hyperdrive import Exchange, PrivateRun, Storage

    store, broker = Bucket(), Broker()
    monkeypatch.setattr(C, "TEST", False)
    monkeypatch.setattr(Storage, "Store", lambda: store)
    monkeypatch.setattr(sys, "argv", ["fixture", "rebalance"])
    for key, value in {
        "REBALANCE_LIVE": live,
        "REBALANCE_ALPACA": "fixture",
        "REBALANCE_ALPACA_SECRET": "fixture",
        "GITHUB_REF": "refs/heads/master",
        "GITHUB_EVENT_NAME": "workflow_dispatch",
    }.items():
        monkeypatch.setenv(key, value)

    def factory(*, token: str | None, secret: str | None, paper: bool) -> Broker:
        assert paper is (live != "true")
        assert (token, secret) == ((None, None) if paper else ("fixture", "fixture"))
        return broker

    def cli(task: Any) -> int:
        task()
        return 0

    monkeypatch.setattr(Exchange, "AlpacaEx", factory)
    monkeypatch.setattr(PrivateRun, "quiet_cli", cli)
    assert PrivateRun.main() == 0


def test_newer_target_before_first_order_and_id_replay() -> None:
    """Allow replacement before submission, then consume each submitted ID once."""
    store, broker = Bucket(), Broker()
    path = FINDER.get_target_path()
    store.write_object(path, target())
    broker.now = broker.session[1]
    rebalance = Rebalance(store, broker)
    rebalance.trade(broker.now)
    assert not broker.sent
    broker.now = NOW + timedelta(days=1)
    broker.session = (
        broker.now - timedelta(minutes=30),
        broker.now + timedelta(hours=3),
    )
    store.write_object(path, target('{"AAA":0,"CCC":1}', at=broker.now, id="new"))
    rebalance.trade(broker.now)
    assert [symbol for symbol, _, _ in broker.sent] == ["AAA", "CCC"]
    broker.now += timedelta(minutes=1)
    store.write_object(path, target('{"CCC":0,"BBB":1}', at=broker.now, id="new"))
    rebalance.trade(broker.now)
    assert len(broker.sent) == 2


@pytest.mark.parametrize("status", C.ORDER_REFUSALS)
def test_refused_order_holds_back_no_later_target(status: int) -> None:
    """A refused order fails its run with the reason saved, and is not sent again."""
    store, broker = Bucket(), Broker()
    path = FINDER.get_target_path()
    store.write_object(path, target('{"AAA":0,"BBB":0.4,"CCC":0.4}'))
    broker.refused = {"BBB": status}
    rebalance = Rebalance(store, broker)
    with pytest.raises(ValueError, match="fill"):
        rebalance.trade(broker.now)
    assert [symbol for symbol, _, _ in broker.sent] == ["AAA", "CCC"]
    receipt = store.read_object(FINDER.get_rebalance_path(True, "fake"))
    assert receipt and b"insufficient buying power" in receipt
    rebalance.trade(broker.now)
    assert len(broker.sent) == 2
    broker.next_day()
    broker.refused = {}
    store.write_object(path, target('{"BBB":0.5,"CCC":0.4}', at=broker.now, id="new"))
    rebalance.trade(broker.now)
    assert broker.sent[-1][0] == "BBB"


@pytest.mark.parametrize("status", [401, 429, 500])
def test_broker_failure_is_resumed(tmp_path: Path, status: int) -> None:
    """A failure that says nothing on the order leaves it to the next run."""
    store, broker = Bucket(), Broker()
    store.write_object(FINDER.get_target_path(), target())
    broker.refused = {"BBB": status}
    broker.now = broker.session[1] - timedelta(minutes=30)
    rebalance = Rebalance(store, broker)

    def close(*_: Any) -> None:
        broker.now = broker.session[1]

    decide = Mock()
    with pytest.MonkeyPatch.context() as patch, pytest.raises(AlpacaRequestError):
        patch.setattr(module, "sleep", close)
        rebalance.run(FINDER.get_target_file(tmp_path), decide)
    decide.assert_called_once()
    broker.next_day()
    broker.now = broker.session[0]
    broker.refused = {}
    rebalance.trade(broker.now)
    assert [symbol for symbol, _, _ in broker.sent] == ["AAA", "BBB"]


@pytest.mark.parametrize("late", [0, 20, 60, 61])
def test_wait_for_proceeds(
    monkeypatch: pytest.MonkeyPatch, waits: list[float], late: int
) -> None:
    """Wait a minute for the proceeds of a sale, then say that a buy fell short."""
    store, broker = Bucket(), Broker()

    def balance() -> TradeBalance:
        arrived = not broker.sent or sum(waits) >= late
        return TradeBalance(D(100), broker.cash if arrived else D(20))

    broker.get_trade_balance = Mock(side_effect=balance)
    store.write_object(FINDER.get_target_path(), target())
    failure = pytest.raises(ValueError, match="short") if late > 60 else nullcontext()
    with failure:
        Rebalance(store, broker).trade(NOW)
    assert sum(waits) == (0 if not late else 20 if late == 20 else 60)
    bought = [("BBB", C.BUY, {"amount": D(80)})] if late <= 60 else []
    assert broker.sent[1:] == bought
    assert store.read_object(FINDER.get_rebalance_path(True, "fake"))


def test_small_shortfall_is_no_reason_to_wait(waits: list[float]) -> None:
    """The last buy may lack up to 1% of the account after the prices have moved."""
    store, broker = Bucket(), Broker()
    broker.get_trade_balance = Mock(
        side_effect=lambda: TradeBalance(D(200), broker.cash)
    )
    broker.cash = D(118)
    store.write_object(FINDER.get_target_path(), target('{"AAA":0,"BBB":1}'))
    Rebalance(store, broker).trade(NOW)
    assert broker.sent[-1] == ("BBB", C.BUY, {"amount": D(198)})
    assert not waits


def test_sell_what_only_the_last_target_named() -> None:
    """A target may be decided before the one before it has bought everything."""
    store, broker = Bucket(), Broker()
    broker.ask = broker.price = D(20)
    path = FINDER.get_target_path()
    store.write_object(path, target())
    rebalance = Rebalance(store, broker)
    rebalance.trade(broker.now)
    broker.next_day()
    store.write_object(path, target('{"AAA":0,"CCC":0.5}', at=broker.now, id="new"))
    broker.now = broker.session[1] - timedelta(seconds=30)
    rebalance.trade(broker.now)
    assert len(broker.sent) == 2
    broker.next_day()
    broker.now = broker.session[0]
    rebalance.trade(broker.now)
    assert [(symbol, side) for symbol, side, _ in broker.sent[2:]] == [
        ("BBB", C.SELL),
        ("CCC", C.BUY),
    ]


def test_order_found_before_the_first_is_sent() -> None:
    """Save the state when the first order was already at the broker."""
    store, broker = Bucket(), Broker()
    sale = _client_id(Target.parse(target()), "AAA", C.SELL)
    broker.orders[sale] = TradeOrder(sale, sale, "filled", D(4), D(20))
    broker.cash = D(100)
    store.write_object(FINDER.get_target_path(), target())
    Rebalance(store, broker).trade(NOW)
    assert [symbol for symbol, _, _ in broker.sent] == ["BBB"]


@pytest.mark.parametrize(
    "reset, wait", [("1010", 10), ("900", 1), ("9999", 60), ("", 60)]
)
@pytest.mark.parametrize("refusals", [1, 3])
def test_rate_limit(
    monkeypatch: pytest.MonkeyPatch, reset: str, wait: float, refusals: int
) -> None:
    """Wait as long as the broker asks, twice at most."""
    from hyperdrive import Exchange

    answers = [Mock(ok=False, status_code=429, headers={"X-RateLimit-Reset": reset})]
    answers = answers * refusals + [Mock(ok=True, status_code=200, content=b"{}")]
    request, waits = Mock(side_effect=answers), []
    monkeypatch.setattr(Exchange.requests, "request", request)
    monkeypatch.setattr(Exchange, "sleep", waits.append)
    monkeypatch.setattr(Exchange.time, "time", lambda: 1000.0)
    for key in ("ALPACA_PAPER", "ALPACA_PAPER_SECRET"):
        monkeypatch.setenv(key, "fixture")
    exchange = AlpacaEx(paper=True)
    failure = pytest.raises(AlpacaRequestError) if refusals == 3 else nullcontext()
    with failure:
        exchange.make_request("GET", "account")
    assert waits == [wait] * min(refusals, 2)


def test_failure_leaves_its_reason_in_the_bucket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The public log says only that the run failed."""
    from hyperdrive import Exchange, PrivateRun, Storage

    store, broker = Bucket(), Broker()
    broker.market_session = Mock(side_effect=AlpacaRequestError(500, "internal error"))
    monkeypatch.setattr(Storage, "Store", lambda: store)
    monkeypatch.setattr(Exchange, "AlpacaEx", lambda **_: broker)
    monkeypatch.setattr(sys, "argv", ["fixture", "rebalance"])
    monkeypatch.setattr(PrivateRun, "quiet_cli", lambda task: task())
    with pytest.raises(AlpacaRequestError):
        PrivateRun.main()
    ((path, body),) = store.objects.items()
    path = path.replace("\\", "/")
    assert path.startswith("private/logs/20") and path.endswith("Z-rebalance.log")
    assert b"internal error" in body
