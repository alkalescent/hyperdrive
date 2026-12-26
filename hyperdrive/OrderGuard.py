"""One order for each signal, and none before its alerts are out."""

import json
from datetime import UTC, datetime
from typing import Any

from . import Constants as C
from .Constants import PathFinder
from .Exchange import Binance, Kraken
from .FileOps import FileReader
from .Storage import Store


class OrderGuard:
    """Places a signal's order at most once, after the signal's alerts.

    Attributes:
        finder: PathFinder instance for path operations.
        reader: FileReader instance for the alert record.
        store: Store instance for the order records.
    """

    def __init__(self) -> None:
        """Initialize the OrderGuard with its file and storage utilities."""
        self.finder = PathFinder()
        self.reader = FileReader()
        self.store = Store()

    def check_alerts(self, date: str, side: str) -> None:
        """Stop unless a signal's alerts went out within MAX_ALERT_AGE.

        Args:
            date: Date of the signal (YYYY-MM-DD).
            side: BUY or SELL.

        Raises:
            RuntimeError: If the alerts are not out, or went out too long ago.
        """
        path = self.finder.get_api_path("alerts")
        # Downloaded each time, because a copy on disk can be of an earlier signal
        found = self.store.key_exists(path, download=True)
        record = self.reader.load_json(path) if found else {}
        if (record.get("Date"), record.get("Signal")) != (date, side):
            raise RuntimeError("The alerts for the last signal are not out")
        age = datetime.now(UTC) - datetime.fromisoformat(record["Sent"])
        if age.total_seconds() > C.MAX_ALERT_AGE:
            minutes = C.MAX_ALERT_AGE // 60
            raise RuntimeError(f"The alerts went out more than {minutes} minutes ago")

    def claim(self, date: str, side: str) -> None:
        """Record that this run places a signal's order.

        Args:
            date: Date of the signal (YYYY-MM-DD).
            side: BUY or SELL.

        Raises:
            RuntimeError: If an earlier run has recorded it.
        """
        claimed = f"{datetime.now(UTC):%Y-%m-%dT%H:%M:%SZ}"
        record = {"Date": date, "Signal": side, "Claimed": claimed}
        path = self.finder.get_order_record_path(date)
        if not self.store.create_object(path, json.dumps(record)):
            raise RuntimeError(f"An earlier run took the order for {date}")

    def order_once(
        self, exchange: Binance | Kraken, date: str, base: str, quote: str, side: str
    ) -> dict[str, Any]:
        """Place a signal's order, unless the exchange has it already.

        Args:
            exchange: Client of the exchange.
            date: Date of the signal (YYYY-MM-DD).
            base: Base currency.
            quote: Quote currency.
            side: BUY or SELL.

        Returns:
            The exchange's answer to the order, or what it finds of an earlier one.

        Raises:
            Exception: The reason why there is no order.
        """
        # Kraken takes up to 18 characters
        client_id = f"hd-{date}"
        try:
            self.check_alerts(date, side)
            order = exchange.build_order(base, quote, side, client_id=client_id)
            # Recorded last, so a failed reading leaves the date to the next run
            self.claim(date, side)
            return exchange.place_order(order)
        except Exception:
            # An earlier run may have placed it, or this one without an answer
            placed = exchange.find_order(client_id, exchange.create_pair(base, quote))
            if placed:
                return placed
            print(f"The exchange has no order {client_id}")
            raise
