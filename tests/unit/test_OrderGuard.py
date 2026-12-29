"""Unit tests for OrderGuard, with S3 from moto and an exchange in memory."""

import json
from collections.abc import Callable, Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import boto3
import pytest
from moto import mock_aws

from hyperdrive import Constants as C
from hyperdrive import OrderGuard as module
from hyperdrive.OrderGuard import OrderGuard

DATE = "2026-12-24"
ID = f"hd-{DATE}"
# Keys keep their slashes on Windows too
ALERTS = "data/api/alerts.json"
RECORD = f"models/latest/orders/{DATE}.json"


class FakeExchange:
    """An exchange that keeps orders by client ID.

    A test sets what happens before it sizes an order, before it has the order, and
    before it answers.
    """

    def __init__(self) -> None:
        """Start without orders."""
        self.orders: dict[str, dict[str, str]] = {}
        self.sent = 0
        self.before_size: Callable[[], Any] = lambda: None
        self.before_arrival: Callable[[], Any] = lambda: None
        self.before_answer: Callable[[], Any] = lambda: None
        # Lookups that miss an order which the exchange already holds
        self.unseen = 0

    def create_pair(self, base: str, quote: str) -> str:
        """Join the two currencies."""
        return base + quote

    def build_order(
        self, base: str, quote: str, side: str, client_id: str
    ) -> dict[str, str]:
        """Give back what the order was asked to be."""
        self.before_size()
        return {"pair": base + quote, "side": side, "id": client_id}

    def place_order(self, order: dict[str, str]) -> dict[str, str]:
        """Keep the order."""
        self.sent += 1
        self.before_arrival()
        self.orders[order["id"]] = order
        self.before_answer()
        return order

    def find_order(self, client_id: str, pair: str) -> dict[str, str] | None:
        """Look the order up."""
        order = self.orders.get(client_id)
        assert order is None or order["pair"] == pair
        if order and self.unseen:
            self.unseen -= 1
            return None
        return order


@pytest.fixture
def bucket(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Generator[Any, None, None]:
    """Create the bucket that a live run reads and writes."""
    # Keys download to relative paths, which must not land in the checkout.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(C, "DEV", False)
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "testing")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "testing")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    with mock_aws():
        bucket = boto3.resource("s3").Bucket("test-bucket")
        bucket.create()
        yield bucket


class Clock:
    """The time that OrderGuard reads, which moves only when it sleeps."""

    def __init__(self) -> None:
        """Start now, before any wait."""
        self.now = datetime.now(UTC)
        self.waits: list[float] = []
        self.on_wait: Callable[[], Any] = lambda: None

    def sleep(self, seconds: float) -> None:
        """Move on without waiting."""
        self.waits.append(seconds)
        self.now += timedelta(seconds=seconds)
        self.on_wait()


@pytest.fixture(autouse=True)
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    """Let tests wait for minutes in no time."""
    clock = Clock()

    class FakeDatetime(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> Any:
            return clock.now

    monkeypatch.setattr(module, "sleep", clock.sleep)
    monkeypatch.setattr(module, "datetime", FakeDatetime)
    return clock


@pytest.fixture
def exchange() -> Any:
    """Create an exchange without orders."""
    return FakeExchange()


def alert_record(side: str = C.BUY, date: str = DATE, minutes: float = 1) -> str:
    """Write what the bucket holds some minutes after a signal's alerts."""
    sent = module.datetime.now(UTC) - timedelta(minutes=minutes)
    return json.dumps(
        {"Date": date, "Signal": side, "Sent": f"{sent:%Y-%m-%dT%H:%M:%SZ}"}
    )


def order(exchange: Any, minutes: float = 0) -> dict[str, Any]:
    """Do what a run does for a BUY signal saved some minutes ago."""
    saved = module.datetime.now(UTC) - timedelta(minutes=minutes)
    return OrderGuard().order_once(exchange, DATE, "BTC", "USD", C.BUY, saved)


class TestOrderGuard:
    """Unit tests for OrderGuard class."""

    def test_second_run_finds_the_order(self, bucket: Any, exchange: Any) -> None:
        """Give a signal one order, however late another run is."""
        bucket.put_object(Key=ALERTS, Body=alert_record())
        placed = order(exchange)
        assert placed == {"pair": "BTCUSD", "side": C.BUY, "id": ID}

        assert order(exchange) == placed
        bucket.put_object(Key=ALERTS, Body=alert_record(minutes=300))
        assert order(exchange) == placed

        assert exchange.sent == 1
        record = bucket.Object(RECORD).get()["Body"].read()
        assert json.loads(record).items() >= {"Date": DATE, "Signal": C.BUY}.items()

    def test_two_runs_at_once_send_one_order(self, bucket: Any, exchange: Any) -> None:
        """Let the other run order while this one still sizes its order."""
        bucket.put_object(Key=ALERTS, Body=alert_record())

        def other_run() -> None:
            exchange.before_size = lambda: None
            order(exchange)

        exchange.before_size = other_run
        assert order(exchange)["id"] == ID
        assert exchange.sent == 1

    def test_order_whose_answer_was_lost_is_found(
        self, bucket: Any, exchange: Any
    ) -> None:
        """Ask the exchange, since an order without an answer may have arrived."""
        bucket.put_object(Key=ALERTS, Body=alert_record())
        exchange.before_answer = MagicMock(side_effect=ConnectionError)

        assert order(exchange)["id"] == ID
        assert exchange.sent == 1

    def test_refused_order_is_not_sent_again(
        self, bucket: Any, exchange: Any, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Fail with the reason, and in a later run with the earlier one."""
        bucket.put_object(Key=ALERTS, Body=alert_record())
        exchange.before_arrival = MagicMock(side_effect=Exception("Insufficient funds"))
        with pytest.raises(Exception, match="Insufficient funds"):
            order(exchange)
        assert capsys.readouterr().out == f"No order {ID} was found\n"

        exchange.before_arrival = lambda: None
        with pytest.raises(
            RuntimeError, match=f"earlier run took the order for {DATE}"
        ):
            order(exchange)
        assert exchange.sent == 1

    def test_failed_reading_leaves_the_date_to_the_next_run(
        self, bucket: Any, exchange: Any
    ) -> None:
        """Record the date only when the order is ready to leave."""
        bucket.put_object(Key=ALERTS, Body=alert_record())
        exchange.before_size = MagicMock(side_effect=TimeoutError)
        with pytest.raises(TimeoutError):
            order(exchange)
        assert exchange.sent == 0

        exchange.before_size = lambda: None
        assert order(exchange)["id"] == ID

    def test_order_waits_for_the_alerts(
        self, bucket: Any, exchange: Any, clock: Clock
    ) -> None:
        """Order as soon as the alerts are out, within ten minutes of the signal."""

        def send_alerts() -> None:
            if len(clock.waits) == 2:
                bucket.put_object(Key=ALERTS, Body=alert_record(minutes=0))

        clock.on_wait = send_alerts
        assert order(exchange)["id"] == ID
        assert clock.waits == [C.ALERT_POLL_DELAY] * 2
        assert exchange.sent == 1

    @pytest.mark.parametrize(
        "record",
        [None, {"date": "2026-12-23"}, {"side": C.SELL}, "unreadable"],
        ids=["no record", "earlier signal", "other side", "unreadable"],
    )
    def test_missing_alerts_never_block_the_order(
        self, bucket: Any, exchange: Any, clock: Clock, record: Any
    ) -> None:
        """Wait ten minutes after the signal was saved at most, then order."""
        if record == "unreadable":
            bucket.put_object(Key=ALERTS, Body="{")
        elif record is not None:
            bucket.put_object(Key=ALERTS, Body=alert_record(**record))
        # A copy on disk does not count.
        Path(ALERTS).parent.mkdir(parents=True)
        Path(ALERTS).write_text(alert_record())

        assert order(exchange, minutes=2)["id"] == ID
        assert sum(clock.waits) == C.ALERT_WAIT - 120
        assert exchange.sent == 1

    def test_late_run_orders_without_waiting(
        self, bucket: Any, exchange: Any, clock: Clock
    ) -> None:
        """A run long after the signal orders at once, if no run has."""
        assert order(exchange, minutes=23 * 60)["id"] == ID
        assert not clock.waits and exchange.sent == 1

    def test_run_after_the_order_does_not_wait(
        self, bucket: Any, exchange: Any, clock: Clock
    ) -> None:
        """A repeat finds the order without waiting for alerts that never came."""
        placed = order(exchange, minutes=20)
        assert order(exchange) == placed
        assert not clock.waits and exchange.sent == 1

    def test_order_that_shows_late_is_found(
        self, bucket: Any, exchange: Any, clock: Clock
    ) -> None:
        """Look again for an order whose answer was lost, and never send another."""
        bucket.put_object(Key=ALERTS, Body=alert_record())
        exchange.before_answer = MagicMock(side_effect=ConnectionError)
        exchange.unseen = C.ORDER_LOOKUPS - 1

        assert order(exchange)["id"] == ID
        assert clock.waits == [C.ORDER_LOOKUP_DELAY] * (C.ORDER_LOOKUPS - 1)
        assert exchange.sent == 1
        # The next run neither waits nor sends.
        assert order(exchange)["id"] == ID and exchange.sent == 1

    def test_failed_lookup_is_asked_again(
        self, bucket: Any, exchange: Any, clock: Clock
    ) -> None:
        """A lookup that fails after a lost answer is not the last word."""
        bucket.put_object(Key=ALERTS, Body=alert_record())
        exchange.before_answer = MagicMock(side_effect=ConnectionError)
        found = {"pair": "BTCUSD", "side": C.BUY, "id": ID}
        exchange.find_order = MagicMock(side_effect=[ConnectionError(), found])

        assert order(exchange)["id"] == ID
        assert exchange.sent == 1

    def test_alert_wait_stops_between_ticks(
        self, bucket: Any, exchange: Any, clock: Clock
    ) -> None:
        """An alert deadline between polling ticks still bounds the wait."""
        remaining = C.ALERT_POLL_DELAY / 2
        assert order(exchange, minutes=(C.ALERT_WAIT - remaining) / 60)["id"] == ID
        assert clock.waits == [remaining]
