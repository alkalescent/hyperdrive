"""One order for each signal, after its alerts or ten minutes, whichever is first."""

import json
from datetime import UTC, datetime, timedelta
from time import sleep
from typing import Any

from . import Constants as C
from .Constants import PathFinder
from .Exchange import Binance, Kraken
from .FileOps import FileReader
from .Storage import Store


class OrderGuard:
    """Places a signal's order at most once, after its alerts or ALERT_WAIT.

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

    def await_alerts(self, date: str, side: str, saved: datetime) -> bool:
        """Wait for a signal's alerts, until ALERT_WAIT after the signal was saved.

        A failed update never blocks an order, so this only waits and tells.

        Args:
            date: Date of the signal (YYYY-MM-DD).
            side: BUY or SELL.
            saved: When the signal was saved, with its time zone.

        Returns:
            Whether the alerts are out.
        """
        path = self.finder.get_api_path("alerts")
        deadline = saved + timedelta(seconds=C.ALERT_WAIT)
        while True:
            try:
                # Downloaded each time: a copy on disk can be of an earlier signal
                found = self.store.key_exists(path, download=True)
                record = self.reader.load_json(path) if found else {}
                if (record.get("Date"), record.get("Signal")) == (date, side):
                    return True
            except Exception as error:
                print(f"The alerts could not be read: {error}")
            left = (deadline - datetime.now(UTC)).total_seconds()
            if left <= 0:
                print("The alerts for the last signal are not out. Ordering anyway.")
                return False
            sleep(min(C.ALERT_POLL_DELAY, left))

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
        self,
        exchange: Binance | Kraken,
        date: str,
        base: str,
        quote: str,
        side: str,
        saved: datetime,
    ) -> dict[str, Any]:
        """Place a signal's order, unless the exchange has it already.

        Args:
            exchange: Client of the exchange.
            date: Date of the signal (YYYY-MM-DD).
            base: Base currency.
            quote: Quote currency.
            side: BUY or SELL.
            saved: When the signal was saved, with its time zone.

        Returns:
            The exchange's answer to the order, or what it finds of an earlier one.

        Raises:
            Exception: The reason why there is no order.
        """
        # Kraken takes up to 18 characters
        client_id = f"hd-{date}"
        pair = exchange.create_pair(base, quote)
        sent = False
        try:
            # A run that finds the order claimed has nothing to wait for
            if not self.store.key_exists(self.finder.get_order_record_path(date)):
                self.await_alerts(date, side, saved)
            order = exchange.build_order(base, quote, side, client_id=client_id)
            # Recorded last, so a failed reading leaves the date to the next run.
            # The record alone keeps a second order out: both exchanges take an ID
            # again once its order has closed.
            self.claim(date, side)
            sent = True
            return exchange.place_order(order)
        except Exception:
            # An earlier run may have placed it, or this one without an answer.
            # An order whose answer was lost can show at the exchange late.
            for lookup in range(C.ORDER_LOOKUPS if sent else 1):
                if lookup:
                    sleep(C.ORDER_LOOKUP_DELAY)
                try:
                    placed = exchange.find_order(client_id, pair)
                except Exception as error:
                    print(f"Order {client_id} could not be looked up: {error}")
                    continue
                if placed:
                    return placed
            print(f"The exchange has no order {client_id}")
            raise
