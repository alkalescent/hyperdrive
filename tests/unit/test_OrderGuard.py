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


@pytest.fixture
def exchange() -> Any:
    """Create an exchange without orders."""
    return FakeExchange()


def alert_record(side: str = C.BUY, date: str = DATE, minutes: float = 1) -> str:
    """Write what the bucket holds some minutes after a signal's alerts."""
    sent = datetime.now(UTC) - timedelta(minutes=minutes)
    return json.dumps(
        {"Date": date, "Signal": side, "Sent": f"{sent:%Y-%m-%dT%H:%M:%SZ}"}
    )


def order(exchange: Any) -> dict[str, Any]:
    """Do what a run does for a BUY signal, with a guard of its own."""
    return OrderGuard().order_once(exchange, DATE, "BTC", "USD", C.BUY)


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
        assert capsys.readouterr().out == f"The exchange has no order {ID}\n"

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

    @pytest.mark.parametrize(
        ("record", "reason"),
        [
            (None, "are not out"),
            ({"date": "2026-12-23"}, "are not out"),
            ({"side": C.SELL}, "are not out"),
            ({"minutes": 31}, "more than 30 minutes ago"),
        ],
        ids=["no record", "earlier signal", "other side", "late"],
    )
    def test_no_order_leaves_without_recent_alerts(
        self, bucket: Any, exchange: Any, record: dict[str, Any] | None, reason: str
    ) -> None:
        """Refuse, and leave the date to a run that sends the alerts."""
        if record is not None:
            bucket.put_object(Key=ALERTS, Body=alert_record(**record))
        # A copy on disk does not count.
        Path(ALERTS).parent.mkdir(parents=True)
        Path(ALERTS).write_text(alert_record())

        with pytest.raises(RuntimeError, match=reason):
            order(exchange)
        assert exchange.sent == 0

        bucket.put_object(Key=ALERTS, Body=alert_record(minutes=29))
        assert order(exchange)["id"] == ID
