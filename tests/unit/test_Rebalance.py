import json
import sys
from contextlib import nullcontext
from dataclasses import replace
from datetime import UTC, date, datetime, time, timedelta
from decimal import ROUND_DOWN, Decimal
from pathlib import Path
from random import Random
from typing import Any
from unittest.mock import Mock
from urllib.parse import parse_qs, urlparse

import order_reference
import pytest

from hyperdrive import Constants as C
from hyperdrive import Exchange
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
            side_effect=lambda day: (
                None
                if self.holiday and day == self.now.astimezone(C.TZ).date()
                else self.session
            )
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


def test_leave_a_future_target_alone() -> None:
    """A target timestamped in the future is left for a later run."""
    store, broker = Bucket(), Broker()
    store.write_object(FINDER.get_target_path(), target(at=NOW + timedelta(seconds=1)))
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
    store.create_object(FINDER.get_decision_path("2026-11-26"), "{}")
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
    with pytest.raises(ValueError, match="expired"):
        rebalance.trade(broker.now)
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
    store.create_object(FINDER.get_decision_path("2026-11-26"), "{}")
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


@pytest.mark.parametrize(
    ("live", "test_mode"),
    [("", False), ("false", False), ("TRUE", False), ("true", False), ("true", True)],
)
def test_entrypoint(
    monkeypatch: pytest.MonkeyPatch, live: str, test_mode: bool
) -> None:
    """Select the account only through the exact live switch."""
    from hyperdrive import Exchange, PrivateRun, Storage

    store, broker = Bucket(), Broker()
    store.create_object(FINDER.get_decision_path("2026-11-26"), "{}")
    monkeypatch.setattr(C, "TEST", test_mode)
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
        assert paper is (live != "true" or test_mode)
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


@pytest.mark.parametrize("status", [401, 429, 500, 503])
def test_broker_failure_is_resumed(tmp_path: Path, status: int) -> None:
    """A failure that says nothing on the order leaves it to the next run."""
    store, broker = Bucket(), Broker()
    store.create_object(FINDER.get_decision_path("2026-11-26"), "{}")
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


FRIDAY = date(2027, 3, 12)
MONDAY = date(2027, 3, 15)
TUESDAY = date(2027, 3, 16)


def eastern(day: date, hour: int, minute: int = 0) -> datetime:
    """Return the UTC instant for the supplied Eastern market time."""
    return C.TZ.localize(datetime.combine(day, time(hour, minute))).astimezone(UTC)


class AlpacaAnswers:
    """Script the HTTP boundary while keeping the AlpacaEx adapter in use."""

    def __init__(self, patch: pytest.MonkeyPatch) -> None:
        """Use the same paper account across serialized runs."""
        self.broker = Broker()
        self.broker.price = D(20)
        self.sessions = {
            day: (eastern(day, 9, 30), eastern(day, close))
            for day, close in [
                (FRIDAY - timedelta(days=1), 16),
                (FRIDAY, 16),
                (TUESDAY, 13),
            ]
        }
        self.inactive: set[str] = set()
        self.fault: dict[str, Any] = {}
        self.post_ids: list[str] = []
        patch.setattr(Exchange.requests, "request", self.answer)
        patch.setattr(module, "sleep", self.advance)
        patch.setenv("ALPACA_PAPER", "fixture")
        patch.setenv("ALPACA_PAPER_SECRET", "fixture")
        self.exchange = AlpacaEx(paper=True)
        self.move(TUESDAY, 10)

    def move(self, day: date, hour: int, minute: int = 0) -> None:
        """Set the market clock."""
        self.broker.now = eastern(day, hour, minute)

    def advance(self, seconds: float) -> None:
        """Pass time at a bell without sleeping."""
        self.broker.now += timedelta(seconds=seconds)

    def answer(self, method: str, url: str, **kwargs: Any) -> Mock:
        """Answer requests or fail the test on an unexpected route."""
        route = urlparse(url)
        query = parse_qs(route.query)
        path = route.path.removeprefix("/v2/")
        broker = self.broker
        status = 200
        if path == "clock":
            session = self.sessions.get(broker.now.astimezone(C.TZ).date())
            body = {
                "timestamp": broker.now.isoformat(),
                "is_open": bool(session and session[0] <= broker.now < session[1]),
                "next_close": next(
                    close for _, close in self.sessions.values() if broker.now < close
                ).isoformat()
                if broker.now < self.sessions[TUESDAY][1]
                else eastern(TUESDAY + timedelta(days=1), 16).isoformat(),
            }
        elif path == "calendar":
            session = self.sessions.get(date.fromisoformat(query["start"][0]))
            body = (
                [
                    dict(
                        zip(
                            ("open", "close"),
                            [
                                bell.astimezone(C.TZ).strftime("%H:%M")
                                for bell in session
                            ],
                            strict=True,
                        )
                    )
                ]
                if session
                else []
            )
        elif path == "positions":
            body = [
                {
                    "symbol": symbol,
                    "asset_class": "us_equity",
                    "side": "long",
                    "qty": str(holding.quantity),
                    "qty_available": str(holding.available),
                    "market_value": str(holding.value),
                }
                for symbol, holding in broker.positions.items()
            ]
        elif path == "account":
            cash = str(broker.cash)
            body = {
                "equity": "100",
                "cash": cash,
                "buying_power": cash,
                "trading_blocked": False,
                "account_blocked": False,
            } | (self.fault if broker.sent else {})
        elif path.startswith("assets/"):
            symbol = path.split("/")[1]
            body = {
                "class": "us_equity",
                "status": "active",
                "tradable": symbol not in self.inactive,
                "fractionable": not broker.whole,
            }
        elif path == "orders:by_client_order_id":
            order = broker.orders.get(query["client_order_id"][0])
            if order is None:
                status, body = 404, {}
            else:
                body = self.order_body(order)
        elif path == "orders" and method == "GET":
            body = []
        elif path == "orders" and method == "POST":
            order = kwargs["json"]
            cid = order["client_order_id"]
            self.post_ids.append(cid)
            try:
                body = self.order_body(
                    broker.submit_trade(
                        order["symbol"],
                        {"buy": C.BUY, "sell": C.SELL}[order["side"]],
                        cid,
                        **{
                            key: D(order[field])
                            for key, field in [
                                ("amount", "notional"),
                                ("quantity", "qty"),
                            ]
                            if field in order
                        },
                    )
                )
            except AlpacaRequestError as error:
                status, body = error.status, {}
        else:
            raise AssertionError(f"Unexpected request: {method} {path}")
        return Mock(
            ok=status == 200,
            status_code=status,
            json=Mock(return_value=body),
            content=b"fixture",
            headers={},
            text="scripted answer",
        )

    @staticmethod
    def order_body(order: TradeOrder) -> dict[str, Any]:
        """Encode the broker order in the API's vocabulary."""
        return {
            "id": order.id,
            "client_order_id": order.client_id,
            "status": order.status,
            "filled_qty": str(order.filled_quantity),
            "filled_avg_price": str(order.filled_price) if order.filled_price else None,
        }


@pytest.fixture
def http(monkeypatch: pytest.MonkeyPatch) -> AlpacaAnswers:
    """Use scripted requests and a controllable calendar."""
    return AlpacaAnswers(monkeypatch)


@pytest.mark.parametrize(
    ("day", "hour", "minute", "trades"),
    [
        (FRIDAY + timedelta(days=1), 12, 0, False),
        (MONDAY, 10, 0, False),
        (TUESDAY, 6, 0, False),
        (TUESDAY, 8, 0, True),
        (TUESDAY, 10, 0, True),
    ],
    ids=["weekend", "holiday", "far-before-open", "wait-open", "during-session"],
)
def test_catch_up_latest_close(
    tmp_path: Path, http: AlpacaAnswers, day: date, hour: int, minute: int, trades: bool
) -> None:
    """Decide only the latest completed session and do so before its orders."""
    store = Bucket()
    http.move(day, hour, minute)
    before = http.broker.now
    runner = Rebalance(store, http.exchange)

    def publish(path: Path) -> None:
        assert not http.post_ids
        assert http.broker.now == before
        path.write_bytes(target(at=eastern(FRIDAY, 16, 1), id=str(FRIDAY)))

    decide = Mock(side_effect=publish)
    output = FINDER.get_target_file(tmp_path)
    runner.run(output, decide)
    runner.run(output, decide)
    decide.assert_called_once()
    days = [
        key
        for key in store.objects
        if key.startswith(FINDER.get_decision_path("")[:-5])
    ]
    assert days == [FINDER.get_decision_path(str(FRIDAY))]
    assert json.loads(store.objects[days[0]]) == {"session": str(FRIDAY)}
    assert len(http.post_ids) == (2 if trades else 0)


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize(
    "weights", ['{"AAA":0,"BBB":0.2,"CCC":0.8}', '{"AAA":0.5,"BBB":0.2,"CCC":0.3}']
)
@pytest.mark.parametrize("debit", ["0", "0.5", "1", "1.01"])
def test_sales_pay_back_a_small_debit(
    http: AlpacaAnswers, debit: str, weights: str, partial: bool
) -> None:
    """Reach the same holdings as without the debit, and refuse a loan."""
    store, broker = Bucket(), http.broker
    # An equity of 100 each time, at a price of 20
    value = 100 + D(debit)
    broker.cash, broker.partial = -D(debit), partial
    broker.positions = {"AAA": TradeHolding(value / 20, value / 20, value)}
    store.write_object(
        FINDER.get_target_path(), target(weights, at=eastern(FRIDAY, 16))
    )
    rebalance = Rebalance(store, http.exchange)
    if debit == "1.01":
        with pytest.raises(ValueError, match="owes a loan"):
            rebalance.trade(broker.now)
        assert not broker.sent
        return
    with pytest.raises(ValueError, match="fill") if partial else nullcontext():
        rebalance.trade(broker.now)
    held = {name: holding.quantity * 20 for name, holding in broker.positions.items()}
    assert broker.cash == 100 - sum(held.values()) == 0
    if not partial:
        wanted = json.loads(weights, parse_float=D)
        assert held == {name: 100 * w for name, w in wanted.items() if w}


@pytest.mark.parametrize(
    ("debit", "weights", "whole"),
    [("1", '{"AAA":0.97,"BBB":0.03}', True), ("0.6", '{"AAA":0.98,"BBB":0.02}', False)],
    ids=["less-than-a-share", "less-than-a-dollar"],
)
def test_debit_that_no_sale_can_pay_back(
    http: AlpacaAnswers, debit: str, weights: str, whole: bool
) -> None:
    """It stays without an error or a buy, and holds back no later target."""
    store, broker = Bucket(), http.broker
    path, rebalance = FINDER.get_target_path(), Rebalance(store, http.exchange)
    broker.cash, broker.whole = -D(debit), whole
    value = 98 + D(debit)
    broker.positions = {
        "AAA": TradeHolding(D(5), D(5), value),
        "BBB": TradeHolding(D("0.1"), D("0.1"), D(2)),
    }
    http.move(FRIDAY, 10)
    at = eastern(FRIDAY - timedelta(days=1), 16)
    store.write_object(path, target(weights, at=at))
    before = broker.now
    rebalance.trade(broker.now)
    assert not broker.sent and broker.now == before
    assert store.read_object(FINDER.get_rebalance_path(True, "fake"))
    http.move(TUESDAY, 10)
    at = eastern(FRIDAY, 16)
    store.write_object(path, target('{"AAA":0,"BBB":0.02}', at=at, id="new"))
    rebalance.trade(broker.now)
    assert broker.sent == [("AAA", C.SELL, {"quantity": D(5)})]
    assert broker.cash == 100 - D(debit)


def test_refused_sale_from_a_small_debit(http: AlpacaAnswers) -> None:
    """A buy waits a minute for cash that never comes, and a restart sends nothing."""
    store, broker = Bucket(), http.broker
    broker.cash, broker.refused = D(-1), {"AAA": 403}
    broker.positions = {"AAA": TradeHolding(D("5.05"), D("5.05"), D(101))}
    body = target('{"AAA":0.2,"BBB":0.8}', at=eastern(FRIDAY, 16))
    store.write_object(FINDER.get_target_path(), body)
    rebalance, before = Rebalance(store, http.exchange), broker.now
    with pytest.raises(ValueError, match="fill"):
        rebalance.trade(broker.now)
    assert broker.now - before == timedelta(minutes=1)
    broker.refused = {}
    rebalance.trade(broker.now)
    assert not broker.sent and len(http.post_ids) == 1


@pytest.mark.parametrize(
    "fault",
    [{"trading_blocked": True}, {"cash": "NaN"}, {"cash": "-1.01"}],
    ids=["blocked", "not-a-number", "loan"],
)
def test_account_fault_between_orders(
    http: AlpacaAnswers, fault: dict[str, Any]
) -> None:
    """No order follows it, and a later run sends only what is missing."""
    store, broker = Bucket(), http.broker
    broker.cash = D("-0.5")
    broker.positions = {
        "AAA": TradeHolding(D(3), D(3), D(60)),
        "BBB": TradeHolding(D("2.025"), D("2.025"), D("40.5")),
    }
    body = target('{"AAA":0,"BBB":0.2,"CCC":0.8}', at=eastern(FRIDAY, 16))
    store.write_object(FINDER.get_target_path(), body)
    rebalance, http.fault = Rebalance(store, http.exchange), fault
    for _ in range(2):
        with pytest.raises(ValueError, match="cannot rebalance"):
            rebalance.trade(broker.now)
        assert [symbol for symbol, _, _ in broker.sent] == ["AAA"]
    http.fault = {}
    rebalance.trade(broker.now)
    assert [symbol for symbol, _, _ in broker.sent] == ["AAA", "BBB", "CCC"]
    assert broker.cash == 0


def test_buys_follow_the_equity_of_the_moment(http: AlpacaAnswers) -> None:
    """Prices can move between two orders of a run."""
    store, broker = Bucket(), http.broker
    broker.cash, http.fault = D(-1), {"equity": "96"}
    broker.positions = {"AAA": TradeHolding(D("5.05"), D("5.05"), D(101))}
    body = target('{"AAA":0.5,"BBB":0.5}', at=eastern(FRIDAY, 16))
    store.write_object(FINDER.get_target_path(), body)
    Rebalance(store, http.exchange).trade(broker.now)
    assert broker.sent[1:] == [("BBB", C.BUY, {"amount": D(48)})]


@pytest.mark.parametrize("trade_fails", [False, True])
def test_failed_catch_up_keeps_trading_and_reports_first_error(
    tmp_path: Path, http: AlpacaAnswers, trade_fails: bool
) -> None:
    """Save the evening decision even when both earlier phases fail."""
    store = Bucket()
    http.move(TUESDAY, 12, 55)
    old_id = str(FRIDAY - timedelta(days=1))
    store.write_object(
        FINDER.get_target_path(), target(at=eastern(FRIDAY, 8), id=old_id)
    )
    http.broker.refused = {"BBB": 500} if trade_fails else {}
    calls: list[datetime] = []

    def decide(path: Path) -> None:
        calls.append(http.broker.now)
        if len(calls) == 1:
            path.write_bytes(b"incomplete")
            raise ValueError("Late decision failed")
        assert not path.exists()

    with pytest.raises(ValueError, match="Late decision failed") as failure:
        Rebalance(store, http.exchange).run(FINDER.get_target_file(tmp_path), decide)
    assert len(calls) == 2 and len(http.post_ids) == 2
    assert store.read_object(FINDER.get_decision_path(str(TUESDAY)))
    assert (
        store.read_object(FINDER.get_rebalance_path(True, old_id), missing_ok=True)
        is not None
    ) is not trade_fails
    assert (
        any(
            "AlpacaRequestError" in note
            for note in getattr(failure.value, "__notes__", [])
        )
        is trade_fails
    )


@pytest.mark.parametrize("unrelated", [False, True])
def test_carry_only_held_assets_after_merger(
    http: AlpacaAnswers, unrelated: bool
) -> None:
    """Skip inactive names that disappeared and reject an unrecognized holding."""
    store = Bucket()
    active = FINDER.get_rebalance_path(True)
    previous = target('{"OLD":0.5,"AAA":0.5}', at=eastern(FRIDAY, 10), id="previous")
    store.write_object(active, json.dumps({"target": previous.decode()}))
    store.create_object(FINDER.get_rebalance_path(True, "previous"), "{}")
    store.write_object(
        FINDER.get_target_path(), target('{"BBB":0.8}', at=eastern(FRIDAY, 16))
    )
    http.inactive.add("OLD")
    if unrelated:
        http.broker.positions["OTHER"] = TradeHolding(D(1), D(1), D(1))
    with (
        pytest.raises(ValueError, match="omits an existing holding")
        if unrelated
        else nullcontext()
    ):
        Rebalance(store, http.exchange).trade(http.broker.now)
    assert [order[:2] for order in http.broker.sent] == (
        [] if unrelated else [("AAA", C.SELL), ("BBB", C.BUY)]
    )


@pytest.mark.parametrize(
    "previous_status", ["absent", "traded", "unused", "planned", "started"]
)
def test_replacement_reports_only_a_stranded_target(
    http: AlpacaAnswers, tmp_path: Path, previous_status: str
) -> None:
    """Keep a new decision and fail only if an older target lost its chance."""
    store = Bucket()
    http.move(TUESDAY, 13, 1)
    old_id = str(FRIDAY)
    old = target(at=eastern(FRIDAY, 16, 1), id=old_id)
    if previous_status != "absent":
        store.write_object(FINDER.get_target_path(), old)
    if previous_status == "traded":
        store.create_object(FINDER.get_rebalance_path(True, old_id), "{}")
    if previous_status in {"started", "planned"}:
        store.write_object(
            FINDER.get_rebalance_path(True),
            json.dumps(
                {"target": old.decode(), "started": previous_status == "started"}
            ),
        )
    new = target(at=http.broker.now, id=str(TUESDAY))
    decide = Mock(side_effect=lambda path: path.write_bytes(new))
    runner = Rebalance(store, http.exchange)
    output = FINDER.get_target_file(tmp_path)

    with (
        pytest.raises(ValueError, match="replaced before it was traded")
        if previous_status in {"unused", "planned"}
        else nullcontext()
    ):
        runner.run(output, decide)
    runner.run(output, decide)

    decide.assert_called_once()
    assert Target.parse(store.objects[FINDER.get_target_path()]) == Target.parse(new)
    if previous_status in {"absent", "traded"}:
        assert store.objects[FINDER.get_target_path()] == new
    assert store.read_object(FINDER.get_decision_path(str(TUESDAY)))
    assert not http.post_ids


@pytest.mark.parametrize("started", [False, True])
def test_expiry_reports_once_even_when_closed(
    http: AlpacaAnswers, tmp_path: Path, started: bool
) -> None:
    """An expired allocation leaves a receipt even without a newer decision."""
    store = Bucket()
    http.move(MONDAY, 10)
    store.create_object(FINDER.get_decision_path(str(FRIDAY)), "{}")
    old = target(at=http.broker.now - timedelta(days=5, seconds=1), id="old")
    state = {
        "target": old.decode(),
        "started": True,
        "orders": {"sale": {"status": "filled"}},
    }
    store.write_object(FINDER.get_target_path(), old)
    if started:
        store.write_object(FINDER.get_rebalance_path(True), json.dumps(state))
    output = FINDER.get_target_file(tmp_path)
    decide = Mock()
    with pytest.raises(ValueError, match="expired without a trade receipt"):
        Rebalance(store, http.exchange).run(output, decide)
    Rebalance(store, http.exchange).run(output, decide)
    receipt = json.loads(store.objects[FINDER.get_rebalance_path(True, "old")])
    assert receipt == (state if started else {"target": old.decode()}) | {
        "expired": True
    }
    decide.assert_not_called()
    assert not http.post_ids


class CrashingBucket(Bucket):
    """Kill a run from either side of one atomic object write."""

    def __init__(self) -> None:
        """Start counting after the fixture has written its initial state."""
        super().__init__()
        self.writes: list[str] = []
        self.crash_at = 0
        self.after = False

    def write_object(self, key: str, body: str | bytes) -> None:
        """Interrupt before or after the selected write."""
        self.writes.append(key)
        crash = len(self.writes) == self.crash_at
        if crash and not self.after:
            raise InterruptedError("Killed at write")
        super().write_object(key, body)
        if crash:
            raise InterruptedError("Killed at write")


@pytest.mark.parametrize("after", [False, True], ids=["before", "after"])
@pytest.mark.parametrize(
    "write",
    range(1, 9),
    ids=[
        "target",
        "decision",
        "missed",
        "journal",
        "started",
        "sale",
        "buy",
        "receipt",
    ],
)
def test_restart_at_each_catch_up_write(
    tmp_path: Path, http: AlpacaAnswers, write: int, after: bool
) -> None:
    """Recover the decision, missed receipt and every order exactly once."""
    store = CrashingBucket()
    path = FINDER.get_target_path()
    old_id, new_id = "old", str(FRIDAY)
    store.write_object(path, target(at=eastern(FRIDAY, 10), id=old_id))
    store.writes.clear()
    store.crash_at, store.after = write, after
    new = target(at=eastern(FRIDAY, 16, 1), id=new_id)
    decide = Mock(side_effect=lambda output: output.write_bytes(new))
    output = FINDER.get_target_file(tmp_path)
    active = FINDER.get_rebalance_path(True)
    missed = FINDER.get_rebalance_path(True, old_id)
    receipt = FINDER.get_rebalance_path(True, new_id)
    done = FINDER.get_decision_path(new_id)
    keys = [path, done, missed, active, active, active, active, receipt]

    with pytest.raises(InterruptedError, match="Killed at write"):
        Rebalance(store, http.exchange).run(output, decide)
    assert store.writes == keys[:write]

    with (
        pytest.raises(ValueError, match="replaced before it was traded")
        if write < 3 or (write == 3 and not after)
        else nullcontext()
    ):
        Rebalance(store, http.exchange).run(output, decide)
    Rebalance(store, http.exchange).run(output, decide)
    allocation = Target.parse(new)
    assert http.post_ids == [
        _client_id(allocation, "AAA", C.SELL),
        _client_id(allocation, "BBB", C.BUY),
    ]
    assert json.loads(store.objects[missed]) == {"replaced": True}
    assert set(keys) == store.objects.keys()
    assert decide.call_count == (2 if write == 1 or (write == 2 and not after) else 1)


@pytest.mark.parametrize("after", [False, True], ids=["before", "after"])
def test_restart_at_expired_receipt(
    tmp_path: Path, http: AlpacaAnswers, after: bool
) -> None:
    """A killed expiry write is safe to retry."""
    store = CrashingBucket()
    store.create_object(FINDER.get_decision_path(str(FRIDAY)), "{}")
    store.write_object(
        FINDER.get_target_path(), target(at=http.broker.now - timedelta(days=6))
    )
    store.crash_at, store.after = len(store.writes) + 1, after
    output = FINDER.get_target_file(tmp_path)
    decide = Mock()
    with pytest.raises(InterruptedError, match="Killed at write"):
        Rebalance(store, http.exchange).run(output, decide)
    with pytest.raises(ValueError, match="expired") if not after else nullcontext():
        Rebalance(store, http.exchange).run(output, decide)
    Rebalance(store, http.exchange).run(output, decide)
    assert not http.post_ids
    assert json.loads(store.objects[FINDER.get_rebalance_path(True, "fake")])["expired"]
    decide.assert_not_called()


def test_queued_runs_wait_for_each_bell_once(
    http: AlpacaAnswers, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An opening run that trades into the close window leaves that wait to a new run."""
    store = Bucket()
    store.create_object(FINDER.get_decision_path(str(FRIDAY)), "{}")
    store.write_object(
        FINDER.get_target_path(), target(at=eastern(FRIDAY, 16, 1), id=str(FRIDAY))
    )
    http.move(TUESDAY, 8, 45)
    sleeps: list[float] = []

    def wait(seconds: float) -> None:
        sleeps.append(seconds)
        http.advance(seconds)

    def answer(method: str, url: str, **kwargs: Any) -> Mock:
        response = http.answer(method, url, **kwargs)
        if method == "POST" and kwargs["json"]["side"] == "buy":
            http.move(TUESDAY, 11, 45)
        return response

    monkeypatch.setattr(module, "sleep", wait)
    monkeypatch.setattr(Exchange.requests, "request", answer)
    output = FINDER.get_target_file(tmp_path)
    decide = Mock()
    Rebalance(store, http.exchange).run(output, decide)
    decide.assert_not_called()
    assert sleeps == [2701]
    for _ in range(3):
        Rebalance(store, http.exchange).run(output, decide)
    decide.assert_called_once()
    assert sleeps == [2701, 4501] and len(http.post_ids) == 2


def test_unreadable_trade_journal_does_not_block_publication(
    http: AlpacaAnswers, tmp_path: Path
) -> None:
    """Publish the new target while retaining evidence of a possible missed trade."""
    store = Bucket()
    active = FINDER.get_rebalance_path(True)
    store.write_object(active, b"incomplete")
    path = FINDER.get_target_path()
    old_id = str(FRIDAY)
    store.create_object(FINDER.get_decision_path(old_id), "{}")
    store.write_object(path, target(at=eastern(FRIDAY, 16, 1), id=old_id))
    http.move(TUESDAY, 12, 55)
    new = target(at=eastern(TUESDAY, 13), id=str(TUESDAY))
    decide = Mock(side_effect=lambda output: output.write_bytes(new))
    output = FINDER.get_target_file(tmp_path)
    runner = Rebalance(store, http.exchange)

    with pytest.raises(json.JSONDecodeError):
        runner.run(output, decide)
    assert Target.parse(store.objects[path]) == Target.parse(new)
    assert store.read_object(FINDER.get_decision_path(str(TUESDAY)))
    assert not store.read_object(
        FINDER.get_rebalance_path(True, old_id), missing_ok=True
    )

    del store.objects[active]
    with pytest.raises(ValueError, match="replaced before it was traded"):
        runner.run(output, decide)
    runner.run(output, decide)
    decide.assert_called_once()


def test_decision_cannot_set_replacement_evidence(
    http: AlpacaAnswers, tmp_path: Path
) -> None:
    """Only the order runner can report an earlier target as replaced."""
    store = Bucket()
    http.move(TUESDAY, 13, 1)
    body = json.loads(target(at=http.broker.now, id=str(TUESDAY)))
    body["replaces"] = ["old"]
    decide = Mock(side_effect=lambda output: output.write_text(json.dumps(body)))
    output = FINDER.get_target_file(tmp_path)
    with pytest.raises(ValueError, match="reserved target field"):
        Rebalance(store, http.exchange).run(output, decide)
    assert not store.objects


def test_same_target_id_is_not_its_own_replacement(
    http: AlpacaAnswers, tmp_path: Path
) -> None:
    """An existing ID should never get a missed receipt for replacing itself."""
    store = Bucket()
    http.move(TUESDAY, 13, 1)
    path = FINDER.get_target_path()
    store.write_object(path, target(at=eastern(TUESDAY, 13), id=str(TUESDAY)))
    new = target(at=http.broker.now, id=str(TUESDAY))
    decide = Mock(side_effect=lambda output: output.write_bytes(new))
    Rebalance(store, http.exchange).run(FINDER.get_target_file(tmp_path), decide)
    assert store.objects[path] == new
    assert not store.read_object(
        FINDER.get_rebalance_path(True, str(TUESDAY)), missing_ok=True
    )


def test_a_future_target_does_not_outrank_a_decision(
    http: AlpacaAnswers, tmp_path: Path
) -> None:
    """A saved target dated after now never trades, so the new decision replaces it."""
    store = Bucket()
    http.move(TUESDAY, 13, 1)
    path = FINDER.get_target_path()
    later = http.broker.now + timedelta(days=30)
    store.write_object(path, target(at=later, id="later"))
    new = target(at=http.broker.now, id=str(TUESDAY))
    decide = Mock(side_effect=lambda output: output.write_bytes(new))
    runner = Rebalance(store, http.exchange)
    # The run reports the target that it replaced
    with pytest.raises(ValueError, match="replaced before it was traded"):
        runner.run(FINDER.get_target_file(tmp_path), decide)
    saved = json.loads(store.objects[path])
    assert saved["id"] == str(TUESDAY)


def test_receipt_read_error_preserves_decision_and_evidence(
    http: AlpacaAnswers, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A receipt read failure cannot prevent the target or its marker from being saved."""
    store = Bucket()
    http.move(TUESDAY, 13, 1)
    path = FINDER.get_target_path()
    store.write_object(path, target(at=eastern(FRIDAY, 16, 1), id=str(FRIDAY)))
    old_receipt = FINDER.get_rebalance_path(True, str(FRIDAY))
    read = store.read_object

    def fail_read(key: str, *, missing_ok: bool = False) -> bytes | None:
        if key == old_receipt:
            raise OSError("Receipt unavailable")
        return read(key, missing_ok=missing_ok)

    new = target(at=http.broker.now, id=str(TUESDAY))
    decide = Mock(side_effect=lambda output: output.write_bytes(new))
    output = FINDER.get_target_file(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(store, "read_object", fail_read)
        with pytest.raises(OSError, match="Receipt unavailable"):
            Rebalance(store, http.exchange).run(output, decide)
    assert Target.parse(store.objects[path]) == Target.parse(new)
    assert store.read_object(FINDER.get_decision_path(str(TUESDAY)))
    with pytest.raises(ValueError, match="replaced before it was traded"):
        Rebalance(store, http.exchange).run(output, decide)
    Rebalance(store, http.exchange).run(output, decide)
    decide.assert_called_once()


@pytest.mark.parametrize("age", [timedelta(days=5), timedelta(days=5, seconds=1)])
def test_target_freshness_boundary(age: timedelta) -> None:
    """Allow the last eligible instant and retire the target just after it."""
    assert Target.parse(target(at=NOW - age)).fresh(NOW) is (age == timedelta(days=5))


def test_broker_id_separates_targets() -> None:
    """A second allocation may buy the same symbol under its own order ID."""
    store, broker = Bucket(), Broker()
    broker.positions, broker.cash = {}, D(100)
    path = FINDER.get_target_path()
    runner = Rebalance(store, broker)
    store.write_object(path, target('{"BBB":0.4}', id="first"))
    runner.trade(broker.now)
    broker.next_day()
    store.write_object(path, target('{"BBB":0.6}', at=broker.now, id="second"))
    runner.trade(broker.now)
    assert broker.sent == [
        ("BBB", C.BUY, {"amount": D(40)}),
        ("BBB", C.BUY, {"amount": D(20)}),
    ]


@pytest.mark.parametrize(
    ("weight", "side", "size"),
    [("0.9", C.BUY, {"amount": D(10)}), ("0.6", C.SELL, {"quantity": D(1)})],
)
def test_plan_uses_equity(weight: str, side: str, size: dict[str, Decimal]) -> None:
    """Plan against position dollars and the full account value."""
    store, broker = Bucket(), Broker()
    store.write_object(FINDER.get_target_path(), target(f'{{"AAA":{weight}}}'))
    Rebalance(store, broker).trade(broker.now)
    assert broker.sent == [("AAA", side, size)]


def test_sale_respects_available_and_increment() -> None:
    """Round a sale down to a lot that fits the broker's available shares."""
    store, broker = Bucket(), Broker()
    broker.positions["AAA"] = TradeHolding(D(4), D("1.19"), D(80))
    broker.get_trade_asset = Mock(return_value=TradeAsset(True, False, D("0.1")))
    store.write_object(FINDER.get_target_path(), target('{"AAA":0}'))
    Rebalance(store, broker).trade(broker.now)
    assert broker.sent == [("AAA", C.SELL, {"quantity": D("1.1")})]


@pytest.mark.parametrize(
    ("quantity", "value"), [("3", "10"), ("0.7", "10"), ("6", "1"), ("0.000007", "1")]
)
def test_full_sale_leaves_nothing(quantity: str, value: str) -> None:
    """Sell every share, though the price per share has no finite decimal."""
    store, broker = Bucket(), Broker()
    broker.positions["AAA"] = TradeHolding(D(quantity), D(quantity), D(value))
    store.write_object(FINDER.get_target_path(), target('{"AAA":0}'))
    Rebalance(store, broker).trade(broker.now)
    assert broker.sent == [("AAA", C.SELL, {"quantity": D(quantity)})]


class MadeUpBroker(Broker):
    """Fill each order of a made-up account at its value."""

    def __init__(self, account: dict[str, Any], is_open: bool, close: datetime) -> None:
        """Open the account."""
        super().__init__()
        self.assets = account["assets"]
        self.cash = D(account["cash"])
        self.unrelated = account["foreign_orders"]
        self.clock = (NOW, is_open, close)
        self.positions = {
            symbol: TradeHolding(**{key: D(value) for key, value in entry.items()})
            for symbol, entry in account["holdings"].items()
        }
        self.get_trade_balance = Mock(
            side_effect=lambda: TradeBalance(D(account["equity"]), self.cash)
        )
        self.get_trade_ask = Mock(
            side_effect=lambda symbol, *_: D(self.assets[symbol]["ask"])
        )
        self.settle_trade = Mock(side_effect=lambda order: order)

    def market_clock(self) -> tuple[datetime, bool, datetime]:
        """Report the made-up session."""
        return self.clock

    def asset(self, symbol: str) -> TradeAsset:
        """Return the made-up constraints."""
        asset = self.assets[symbol]
        return TradeAsset(
            asset["fractional"],
            asset["crypto"],
            D(asset["quantity_step"]),
            D(asset["minimum_quantity"]),
        )

    def submit_trade(
        self, symbol: str, side: str, client_id: str, **size: Any
    ) -> TradeOrder:
        """Fill the whole order."""
        self.sent.append((symbol, side, size))
        old = self.positions.pop(symbol, TradeHolding(D(0), D(0), D(0)))
        if side == C.SELL:
            quantity = -size["quantity"]
            value = quantity * old.value / old.quantity
        else:
            value = size.get("amount") or size["quantity"] * size["limit_price"]
            quantity = value / D(self.assets[symbol]["ask"])
        self.cash -= value
        if old.quantity + quantity:
            self.positions[symbol] = TradeHolding(
                old.quantity + quantity, old.available + quantity, old.value + value
            )
        order = TradeOrder(client_id, client_id, "filled", D(0), None)
        self.orders[client_id] = order
        return order


def made_up_account(random: Random) -> tuple[bytes, bool, datetime, dict[str, Any]]:
    """Return a target, whether the market is open, its close, and an account."""
    symbols = random.sample(
        ["AAA", "BBB", "CC.B", "DD", "BTC/USD", "ETH/USD"], random.randint(0, 6)
    )
    equity = D(random.choice([100, 1000, 25000])) + D(random.randint(0, 9999)) / 10000
    parts = [random.choice([0, random.randint(1, 1000)]) for _ in symbols]
    whole = D(sum(parts) or 1) / random.choice([D(1), D("0.9"), D("0.5")])
    step = D(1).scaleb(-random.choice([2, 4, 12]))
    weights = {
        symbol: (part / whole).quantize(step, ROUND_DOWN)
        for symbol, part in zip(symbols, parts, strict=True)
    }
    assets: dict[str, dict[str, Any]] = {}
    holdings: dict[str, dict[str, str]] = {}
    cash = equity
    for symbol, weight in weights.items():
        crypto = "/" in symbol
        ask = D(random.choice(["0.4321", "3.217", "57.13", "212.055", "64000.12"]))
        assets[symbol] = {
            "fractional": crypto or random.random() < 0.7,
            "crypto": crypto,
            "quantity_step": random.choice(
                ["0.000000001", "0.00001", "1"][: 3 - crypto]
            ),
            "minimum_quantity": random.choice(["0", "0.0001", "0.01"])
            if crypto
            else "0",
            "ask": str(ask),
        }
        near = equity * weight + random.choice(
            [D(1), D(-1), D("0.99"), D("-0.999"), D(0)]
        )
        far = equity * random.randint(1, 60) / 100
        value = random.choice([D(0), near, far]).quantize(D("0.0001"))
        if value > 0:
            quantity = (value / ask).quantize(D("0.000001")) or D("0.000001")
            available = quantity / random.choice([1, 1, 1, 2])
            holdings[symbol] = {
                "quantity": str(quantity),
                "available": str(available),
                "value": str(value),
            }
            cash -= value
    if random.random() < 0.06:
        holdings["OLD"] = {"quantity": "3", "available": "3", "value": "30"}
    age = random.choice(
        [timedelta(hours=18)] * 12
        + [
            timedelta(days=days, seconds=second)
            for days, second in ((5, 0), (5, 1), (0, -1))
        ]
    )
    body = target(
        "{"
        + ",".join(f'"{symbol}":{weight:f}' for symbol, weight in weights.items())
        + "}",
        NOW - age,
    )
    if random.random() < 0.05:
        body = body.replace(
            *random.choice(
                [
                    (b'"fake"', b'" "'),
                    (b'"id"', b'"weights":{},"id"'),
                    (b"+00:00", b"+01:00"),
                    (b"+00:00", b""),
                    (b'"weights":{', b'"weights":{"aa":0,'),
                    (b'"weights":{', b'"weights":{"Q":1e-40,"R":1,'),
                    (b'"weights":{', b'"weights":{"Q":-0.1,'),
                ]
            )
        )
    close = NOW + timedelta(seconds=random.choice([9000] * 12 + [60, 61]))
    account = {
        "equity": str(equity),
        "cash": str(random.choice([cash, cash, cash - equity / 100, D(0)])),
        "foreign_orders": random.random() < 0.03,
        "holdings": holdings,
        "assets": assets,
    }
    return body, random.random() > 0.04, close, account


@pytest.mark.parametrize("seed", range(4))
def test_orders_match_second_calculator(seed: int) -> None:
    """Send the orders that an independent calculator works out from the rules."""
    random, orders = Random(seed), 0
    for _ in range(1000):
        body, is_open, close, account = made_up_account(random)
        expected = order_reference.plan(body, NOW, is_open, close, account)
        store, broker = Bucket(), MadeUpBroker(account, is_open, close)
        store.write_object(FINDER.get_target_path(), body)
        failed = False
        try:
            Rebalance(store, broker).trade(NOW)
        except ValueError:
            failed = True
        assert broker.sent == expected.orders, (body, is_open, close, account)
        orders += len(broker.sent)
        if broker.sent or expected.error:
            assert failed == (expected.error is not None), (body, account)
    assert orders > 500


def test_buy_keeps_cash_reserve() -> None:
    """Round spend down after keeping the target's cash allocation."""
    store, broker = Bucket(), Broker()
    broker.positions, broker.cash = {}, D("99.755")
    store.write_object(FINDER.get_target_path(), target('{"BBB":0.8}'))
    Rebalance(store, broker).trade(broker.now)
    assert broker.sent == [("BBB", C.BUY, {"amount": D("79.75")})]


def test_recheck_after_started_write() -> None:
    """Do not send the first leg once the market closes during its journal write."""
    store, broker = Bucket(), Broker()
    active = FINDER.get_rebalance_path(True)
    write = store.write_object

    def slow_write(key: str, body: str | bytes) -> None:
        write(key, body)
        if key == active and json.loads(body).get("started"):
            broker.now = broker.session[1]

    store.write_object = Mock(side_effect=slow_write)
    store.write_object(FINDER.get_target_path(), target())
    Rebalance(store, broker).trade(broker.now)
    assert not broker.sent
    assert (
        store.read_object(FINDER.get_rebalance_path(True, "fake"), missing_ok=True)
        is None
    )


@pytest.mark.parametrize("case", ["sell", "buy dollars", "buy coin"])
def test_order_minimums(case: str) -> None:
    """Reject a size below the venue's share, dollar or coin minimum."""
    broker = Broker()
    runner = Rebalance(Bucket(), broker)
    side, symbol, asset = C.BUY, "BBB", TradeAsset(True, False)
    if case == "sell":
        side, symbol, asset = C.SELL, "AAA", TradeAsset(True, False, D("0.1"), D(2))
        broker.positions["AAA"] = TradeHolding(D(4), D(1), D(80))
    elif case == "buy dollars":
        broker.cash = D("0.99")
    else:
        broker.cash = D(20)
        asset = TradeAsset(True, True, D("0.1"), D(1))
    allocation = Target.parse(
        target(f'{{"AAA":0,"{symbol}":1}}' if symbol != "AAA" else '{"AAA":0}')
    )
    size, _ = runner._size(allocation, symbol, side, asset)
    assert size == {}


def test_eastern_session_after_utc_midnight(
    http: AlpacaAnswers, tmp_path: Path
) -> None:
    """A late Friday start asks for Friday's calendar and marks that decision."""
    http.move(FRIDAY, 22)
    store = Bucket()
    calendar = Mock(wraps=http.exchange.market_session)
    http.exchange.market_session = calendar
    decide = Mock()
    Rebalance(store, http.exchange).run(FINDER.get_target_file(tmp_path), decide)
    calendar.assert_called_once_with(FRIDAY)
    decide.assert_called_once()
    assert store.read_object(FINDER.get_decision_path(str(FRIDAY)))
    assert not http.post_ids


def test_orders_at_open(http: AlpacaAnswers, tmp_path: Path) -> None:
    """At the opening bell a clock that says open permits trades."""
    http.move(TUESDAY, 9, 30)
    store = Bucket()
    store.create_object(FINDER.get_decision_path(str(FRIDAY)), "{}")
    store.write_object(FINDER.get_target_path(), target(at=eastern(FRIDAY, 16, 1)))
    Rebalance(store, http.exchange).run(FINDER.get_target_file(tmp_path), Mock())
    assert [symbol for symbol, _, _ in http.broker.sent] == ["AAA", "BBB"]


@pytest.mark.parametrize("invalid", ["symlink", "stale"])
def test_rejects_invalid_decision_output(
    http: AlpacaAnswers, tmp_path: Path, invalid: str
) -> None:
    """An unusable decision cannot publish a target or mark its session done."""
    http.move(TUESDAY, 13, 1)
    output = FINDER.get_target_file(tmp_path)
    at = http.broker.now
    if invalid == "symlink":
        payload = tmp_path / "other.json"
        payload.write_bytes(target(at=at))
        try:
            output.symlink_to(payload)
        except OSError:
            pytest.skip("Symlink creation unavailable")
        output.unlink()
        decide = Mock(side_effect=lambda path: path.symlink_to(payload))
        message = "Decision output failed"
    else:
        decide = Mock(
            side_effect=lambda path: path.write_bytes(target(at=at - timedelta(days=6)))
        )
        message = "Decision target expired"
    store = Bucket()
    with pytest.raises(ValueError, match=message):
        Rebalance(store, http.exchange).run(output, decide)
    assert not store.objects


def test_interrupted_lookup_stops_all_phases(
    http: AlpacaAnswers, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Interrupting catch-up before publication stops before the trade phase."""
    http.move(TUESDAY, 10)
    store = Bucket()
    path = FINDER.get_target_path()
    old = target(at=eastern(FRIDAY - timedelta(days=1), 16, 1), id="old")
    store.write_object(path, old)
    read = store.read_object
    interrupted_once = False

    def interrupted(key: str, *, missing_ok: bool = False) -> bytes | None:
        nonlocal interrupted_once
        if key == FINDER.get_rebalance_path(True, "old") and not interrupted_once:
            interrupted_once = True
            raise InterruptedError
        return read(key, missing_ok=missing_ok)

    monkeypatch.setattr(store, "read_object", interrupted)
    new = target(at=eastern(FRIDAY, 16, 1), id="new")
    decide = Mock(side_effect=lambda output: output.write_bytes(new))
    with pytest.raises(InterruptedError):
        Rebalance(store, http.exchange).run(FINDER.get_target_file(tmp_path), decide)
    assert store.objects == {path: old}
    assert not http.post_ids


def test_terminal_report_is_used_in_the_receipt() -> None:
    """Journal the settled fill when the order was pending at submission."""
    store, broker = Bucket(), Broker()
    path = FINDER.get_target_path()
    body = target('{"AAA":0}')
    store.write_object(path, body)
    order_id = _client_id(Target.parse(body), "AAA", C.SELL)
    pending = TradeOrder("order", order_id, "new", D(0), None)
    filled = replace(pending, status="filled", filled_quantity=D(4), filled_price=D(20))
    broker.submit_trade = Mock(return_value=pending)
    broker.orders[order_id] = filled
    broker.find_trade_order = Mock(return_value=None)
    Rebalance(store, broker).trade(broker.now)
    receipt = json.loads(store.objects[FINDER.get_rebalance_path(True, "fake")])
    assert receipt["orders"][order_id]["filled_quantity"] == "4"
    assert receipt["orders"][order_id]["status"] == "filled"


def test_same_time_different_id_cannot_replay() -> None:
    """A different ID with the same timestamp cannot undo a finished allocation."""
    store, broker = Bucket(), Broker()
    path = FINDER.get_target_path()
    runner = Rebalance(store, broker)
    store.write_object(path, target())
    runner.trade(broker.now)
    store.write_object(path, target('{"BBB":0}', id="different"))
    runner.trade(broker.now)
    assert [side for _, side, _ in broker.sent] == [C.SELL, C.BUY]
