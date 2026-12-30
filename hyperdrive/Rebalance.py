"""Publish complete targets and reconcile Alpaca orders across workflow runs."""

import json
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from decimal import ROUND_DOWN, Decimal
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from time import sleep
from typing import Any

from . import Constants as C
from .Exchange import AlpacaEx, AlpacaRequestError, TradeAsset, TradeHolding
from .Storage import Store


@dataclass(frozen=True)
class Target:
    """A long-only target, where any unallocated weight stays in cash."""

    id: str
    time: datetime
    weights: dict[str, Decimal]

    @classmethod
    def parse(cls, body: str | bytes) -> "Target":
        """Reject malformed, ambiguous or leveraged allocations."""

        def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("Duplicate target key")
                result[key] = value
            return result

        try:
            data = json.loads(
                body, object_pairs_hook=unique, parse_float=Decimal, parse_int=Decimal
            )
            target_id = data[C.TARGET_ID]
            created = datetime.fromisoformat(data[C.TARGET_TIME])
            weights = data[C.TARGET_WEIGHTS]
            if (
                not isinstance(target_id, str)
                or not target_id.strip()
                or created.utcoffset() != timedelta()
            ):
                raise ValueError("Invalid target identity or time")
            if not isinstance(weights, dict) or any(
                not re.fullmatch(r"[A-Z0-9][A-Z0-9.-]*(?:/USD)?", symbol)
                or not isinstance(weight, Decimal)
                or not weight.is_finite()
                or not 0 <= weight <= 1
                for symbol, weight in weights.items()
            ):
                raise ValueError("Invalid target weights")
            if sum(map(Fraction, weights.values())) > 1:
                raise ValueError("Invalid target total")
        except (KeyError, TypeError, ArithmeticError, ValueError):
            raise ValueError("Target validation failed") from None
        return cls(target_id, created, weights)

    def fresh(self, now: datetime) -> bool:
        """Require a current target before submitting any order."""
        return timedelta() <= now - self.time <= timedelta(days=C.TARGET_MAX_AGE_DAYS)


def _client_id(target: Target, symbol: str, side: str) -> str:
    return (
        "hd-" + sha256(json.dumps([target.id, symbol, side]).encode()).hexdigest()[:45]
    )


class Rebalance:
    """Run the market phases with one serialized writer per account."""

    def __init__(self, store: Store, exchange: AlpacaEx) -> None:
        """Use the supplied bucket and broker for the whole run."""
        self.store = store
        self.exchange = exchange
        self.finder = C.PathFinder()
        self.active = self.finder.get_rebalance_path(exchange.paper)

    def run(self, output: Path, decide: Callable[[Path], None]) -> None:
        """Catch up the last close, trade, then decide at today's close."""
        started, _, _ = self.exchange.market_clock()
        day = started.astimezone(C.TZ).date()
        session = self.exchange.market_session(day)
        wait = timedelta(minutes=C.STRATEGY_WAIT_MINUTES)
        failures: list[Exception] = []

        def attempt(phase: Callable[[], None]) -> None:
            try:
                phase()
            except InterruptedError:
                raise
            except Exception as error:
                failures.append(error)

        attempt(lambda: self._retire_targets(started))
        if session is None or started < session[1]:

            def catch_up() -> None:
                previous = day - timedelta(days=1)
                while not self.exchange.market_session(previous):
                    previous -= timedelta(days=1)
                self._decide(previous, output, decide)

            attempt(catch_up)

        if session:
            opening, close = session

            def trade_session() -> None:
                now, is_open, _ = self.exchange.market_clock()
                if now < opening and opening - started <= wait:
                    sleep((opening - now).total_seconds() + 1)
                    now, is_open, _ = self.exchange.market_clock()
                if is_open and opening <= now < close:
                    self.trade(now)

            def decide_at_close() -> None:
                now, is_open, _ = self.exchange.market_clock()
                if now < close and close - started <= wait:
                    sleep((close - now).total_seconds() + 1)
                    now, is_open, _ = self.exchange.market_clock()
                if not is_open and now >= close:
                    self._decide(day, output, decide)

            if started < close:
                attempt(trade_session)
            attempt(decide_at_close)

        if failures:
            first, *later = failures
            for error in later:
                first.add_note(f"{type(error).__name__}: {error}")
            raise first

    def _decide(self, day: date, output: Path, decide: Callable[[Path], None]) -> None:
        """Publish a complete decision for a session that has closed."""
        session = day.isoformat()
        done = self.finder.get_decision_path(session)
        if self.store.read_object(done, missing_ok=True) is not None:
            return
        output.unlink(missing_ok=True)
        decide(output)
        if output.is_symlink() or (output.exists() and not output.is_file()):
            raise ValueError("Decision output failed")
        published = None
        receipt_error = None
        if output.is_file():
            body = output.read_bytes()
            target = Target.parse(body)
            if "replaces" in json.loads(body):
                raise ValueError("Decision uses a reserved target field")
            now = self.exchange.market_clock()[0]
            if not target.fresh(now):
                raise ValueError("Decision target expired")
            path = self.finder.get_target_path()
            previous = self.store.read_object(path, missing_ok=True)
            try:
                saved = Target.parse(previous) if previous is not None else None
            except ValueError:
                saved = None
            # A target dated after now never trades, and it would outrank every decision.
            if saved is None or target.time > saved.time or saved.time > now:
                if saved and previous:
                    candidates = self._replacement_ids(previous)
                    if saved.id != target.id:
                        candidates.append(saved.id)
                    try:
                        candidates = [
                            candidate
                            for candidate in candidates
                            if self._receipt(candidate) is None
                        ]
                    except InterruptedError:
                        raise
                    except Exception as error:
                        # Preserve the evidence and finish publishing before failing.
                        receipt_error = error
                    if candidates:
                        # Keep the decision's exact JSON weight numbers.
                        body = (
                            body.rstrip()[:-1]
                            + b',"replaces":'
                            + json.dumps(candidates).encode()
                            + b"}"
                        )
                self.store.write_object(path, body)
                published = body
        self.store.create_object(done, json.dumps({"session": session}))
        if receipt_error:
            raise receipt_error
        if published:
            self._report_replacements(published)

    def _pending(self) -> tuple[dict[str, Any] | None, Target | None]:
        raw = self.store.read_object(self.active, missing_ok=True)
        state = json.loads(raw) if raw else None
        return state, Target.parse(state["target"]) if state else None

    def _retire_targets(self, now: datetime) -> None:
        """Record missed allocations even if this run cannot trade."""
        state, pending = self._pending()
        if state and pending:
            self._expire(pending, state, now)
        body = self.store.read_object(self.finder.get_target_path(), missing_ok=True)
        if body is not None:
            try:
                target = Target.parse(body)
            except ValueError:
                # Trading validates it; the next decision can replace it.
                return
            self._report_replacements(body)
            self._expire(target, {"target": body.decode()}, now)

    @staticmethod
    def _replacement_ids(body: bytes) -> list[str]:
        candidates = json.loads(body).get("replaces", [])
        return (
            [item for item in candidates if isinstance(item, str)]
            if isinstance(candidates, list)
            else []
        )

    def _report_replacements(self, body: bytes) -> None:
        for missed in self._replacement_ids(body):
            if self._receipt(missed) is not None:
                continue
            state, pending = self._pending()
            if state and pending and pending.id == missed and state.get("started"):
                continue
            path = self.finder.get_rebalance_path(self.exchange.paper, missed)
            if self.store.create_object(path, '{"replaced": true}'):
                raise ValueError("Target was replaced before it was traded")

    def _expire(self, target: Target, state: dict[str, Any], now: datetime) -> None:
        if (
            now - target.time > timedelta(days=C.TARGET_MAX_AGE_DAYS)
            and self._receipt(target.id) is None
        ):
            path = self.finder.get_rebalance_path(self.exchange.paper, target.id)
            if self.store.create_object(path, json.dumps(state | {"expired": True})):
                raise ValueError("Target expired without a trade receipt")

    def trade(self, now: datetime) -> None:
        """Resume an unfinished allocation before accepting a newer target."""
        state, pending = self._pending()
        if state and pending and self._receipt(pending.id) is None:
            self._expire(pending, state, now)
            if pending.fresh(now) and state.get("started"):
                self._apply(pending, state)
                return
        body = self.store.read_object(self.finder.get_target_path(), missing_ok=True)
        if body is None:
            return
        target = Target.parse(body)
        if self._receipt(target.id) is not None:
            return
        self._expire(target, {"target": body.decode()}, now)
        if not target.fresh(now) or (
            pending and target.time <= pending.time and target.id != pending.id
        ):
            return
        if pending and (omitted := pending.weights.keys() - target.weights.keys()):
            # Carry over assets bought for the last target and still held today.
            held = omitted & self.exchange.get_trade_holdings().keys()
            if held:
                data = json.loads(body)
                data[C.TARGET_WEIGHTS] = dict.fromkeys(held, 0) | data[C.TARGET_WEIGHTS]
                body = json.dumps(data).encode()
                target = Target.parse(body)
        self._apply(target, {"target": body.decode(), "legs": None, "orders": {}})

    def _receipt(self, target_id: str) -> bytes | None:
        path = self.finder.get_rebalance_path(self.exchange.paper, target_id)
        return self.store.read_object(path, missing_ok=True)

    def _holdings(self, target: Target) -> dict[str, TradeHolding]:
        holdings = self.exchange.get_trade_holdings()
        if holdings.keys() - target.weights.keys():
            raise ValueError("Target omits an existing holding")
        return holdings

    def _may_order(self, target: Target) -> bool:
        now, is_open, close = self.exchange.market_clock()
        return (
            is_open
            and close - now > timedelta(seconds=2 * C.API_TIMEOUT)
            and target.fresh(now)
        )

    def _apply(self, target: Target, state: dict[str, Any]) -> None:
        holdings = self._holdings(target)
        exchange = self.exchange
        assets = {symbol: exchange.get_trade_asset(symbol) for symbol in target.weights}
        balance = exchange.get_trade_balance()
        if state["legs"] is None:
            deltas = {
                symbol: balance.equity * weight
                - (holdings[symbol].value if symbol in holdings else 0)
                for symbol, weight in target.weights.items()
            }
            state["legs"] = [
                (symbol, side)
                for side, direction in ((C.SELL, -1), (C.BUY, 1))
                for symbol, delta in sorted(deltas.items())
                if direction * delta >= C.ALPACA_MIN_ORDER
            ]
        ids = {_client_id(target, symbol, side) for symbol, side in state["legs"]}
        if exchange.get_open_trade_ids() - ids:
            raise ValueError("Account has unrelated open orders")
        self.store.write_object(self.active, json.dumps(state))
        for symbol, side in state["legs"]:
            client_id = _client_id(target, symbol, side)
            if client_id in state["orders"]:
                continue
            order = exchange.find_trade_order(client_id)
            if order is None:
                size, short = self._size(target, symbol, side, assets[symbol])
                state["short"] = state.get("short") or short
                if size:
                    if not self._may_order(target):
                        return
                    if not state.get("started"):
                        state["started"] = True
                        self.store.write_object(
                            self.active, json.dumps(state, default=str)
                        )
                        if not self._may_order(target):
                            return
                    try:
                        order = exchange.submit_trade(symbol, side, client_id, **size)
                    except AlpacaRequestError as error:
                        if error.status not in C.ORDER_REFUSALS:
                            raise
                        # Refused for good, so it holds back no later target
                        state["orders"][client_id] = {
                            "symbol": symbol,
                            "side": side,
                            "status": "rejected",
                            "reason": str(error),
                        }
                        self.store.write_object(
                            self.active, json.dumps(state, default=str)
                        )
                        continue
            state["orders"][client_id] = (
                {"symbol": symbol, "side": side, **asdict(exchange.settle_trade(order))}
                if order
                else None
            )
            self.store.write_object(self.active, json.dumps(state, default=str))
        self.store.create_object(
            self.finder.get_rebalance_path(exchange.paper, target.id),
            json.dumps(state, default=str),
        )
        # After the record, so that this fails one run and holds back no later target
        if any(
            order and order["status"] != "filled" for order in state["orders"].values()
        ):
            raise ValueError("An order did not fill")
        if state.get("short"):
            raise ValueError("Buying power cut a buy short")

    def _size(
        self, target: Target, symbol: str, side: str, asset: TradeAsset
    ) -> tuple[dict[str, Decimal], bool]:
        """Size an order, and say whether buying power cuts it short."""
        exchange = self.exchange
        balance = exchange.get_trade_balance()
        holding = self._holdings(target).get(symbol)
        value = holding.value if holding else Decimal(0)
        desired = balance.equity * target.weights[symbol]
        if side == C.SELL:
            if not holding or value <= desired:
                return {}, False
            # No rounded price: it left a tiny rest of a full sale behind
            excess = holding.quantity * (value - desired) / value
            units = min(holding.available, excess) / asset.quantity_step
            qty = units.to_integral_value(rounding=ROUND_DOWN) * asset.quantity_step
            worth = qty * value / holding.quantity
            if qty >= asset.minimum_quantity and worth >= C.ALPACA_MIN_ORDER:
                return {"quantity": qty}, False
            return {}, False

        for wait in (*C.BUYING_POWER_WAITS, 0):
            desired = balance.equity * target.weights[symbol]
            reserve = balance.equity * (1 - sum(target.weights.values()))
            amount = min(desired - value, balance.cash - reserve)
            short = desired - value - amount > max(
                Decimal(C.ALPACA_MIN_ORDER),
                balance.equity * Decimal(C.REBALANCE_TOLERANCE),
            )
            if not short or not wait:
                break
            sleep(wait)
            balance = exchange.get_trade_balance()
        amount = amount.quantize(Decimal("0.01"), ROUND_DOWN)
        if amount < C.ALPACA_MIN_ORDER:
            return {}, short
        if asset.fractional:
            if (
                asset.crypto
                and amount
                < asset.minimum_quantity * exchange.get_trade_ask(symbol, asset)
            ):
                return {}, short
            return {"amount": amount}, short

        ask = exchange.get_trade_ask(symbol, asset)
        limit = ask.quantize(
            Decimal("0.01") if ask >= 1 else Decimal("0.0001"), ROUND_DOWN
        )
        if limit:
            qty = (amount / limit).to_integral_value(rounding=ROUND_DOWN)
            if qty * limit >= C.ALPACA_MIN_ORDER:
                return {"quantity": qty, "limit_price": limit}, short
        return {}, short
