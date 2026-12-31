"""A second calculator for the orders of `Rebalance.py`.

An AI model wrote it from the rules in words, without seeing the code, and it counts in exact
fractions. It shares no code with the package. See "Order Code Changes" in AGENTS.md before
changing it.
"""

import json
import re
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from typing import Any, NamedTuple

SYMBOL = re.compile(r"[A-Z0-9][A-Z0-9.-]*(?:/USD)?", re.ASCII)
CENT = Fraction(1, 100)
SUBCENT = Fraction(1, 10000)
ONE = Fraction(1)
ZERO = Fraction(0)
MAX_TARGET_AGE = timedelta(days=5)
CLOSE_BUFFER = timedelta(seconds=60)


class Plan(NamedTuple):
    """The orders to send, in order, and why the run ends with an error."""

    orders: list[tuple[str, str, dict[str, Fraction]]]
    error: str | None = None


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate key: {key!r}")
        result[key] = value
    return result


def _refuse(value: str) -> Any:
    raise ValueError(f"Number without a finite value: {value}")


def _floor(value: Fraction, step: Fraction) -> Fraction:
    return (value // step) * step


def read_target(body: bytes) -> tuple[datetime, dict[str, Fraction]]:
    """Return a target's time and weights, or raise ValueError."""
    data = json.loads(
        body,
        parse_float=Fraction,
        parse_int=Fraction,
        parse_constant=_refuse,
        object_pairs_hook=_unique,
    )
    if not isinstance(data, dict) or not {"id", "time", "weights"} <= data.keys():
        raise ValueError("Target misses a field")
    if not isinstance(data["id"], str) or not data["id"].strip():
        raise ValueError("Invalid id")
    if not isinstance(data["time"], str):
        raise ValueError("Invalid time")
    time = datetime.fromisoformat(data["time"])
    if time.tzinfo is None or time.utcoffset() != timedelta(0):
        raise ValueError("Time is not in UTC")
    weights = data["weights"]
    if not isinstance(weights, dict):
        raise ValueError("Invalid weights")
    for symbol, weight in weights.items():
        if not SYMBOL.fullmatch(symbol):
            raise ValueError(f"Invalid symbol: {symbol!r}")
        if type(weight) is not Fraction or not ZERO <= weight <= ONE:
            raise ValueError(f"Invalid weight for {symbol!r}")
    if sum(weights.values(), ZERO) > ONE:
        raise ValueError("Weights add up to more than 1")
    return time.astimezone(UTC), weights


def may_order(time: datetime, now: datetime, is_open: bool, close: datetime) -> bool:
    """Say whether orders may go out for a target of this time."""
    return (
        is_open
        and close - now > CLOSE_BUFFER
        and timedelta(0) <= now - time <= MAX_TARGET_AGE
    )


def plan(
    body: bytes, now: datetime, is_open: bool, close: datetime, account: dict[str, Any]
) -> Plan:
    """Work out the orders for one account, when every order fills at its value.

    `account` holds `equity`, `cash`, `foreign_orders`, `holdings` (symbol to `quantity`,
    `available`, `value`) and `assets` (symbol to `fractional`, `crypto`, `quantity_step`,
    `minimum_quantity`, `ask`).
    """
    try:
        time, weights = read_target(body)
    except ValueError:
        return Plan([], "refused target")
    if not may_order(time, now, is_open, close):
        return Plan([])
    holdings = {
        symbol: {key: Fraction(value) for key, value in entry.items()}
        for symbol, entry in account["holdings"].items()
    }
    if holdings.keys() - weights.keys():
        return Plan([], "unnamed holding")
    if account["foreign_orders"]:
        return Plan([], "foreign order")

    equity, cash = Fraction(account["equity"]), Fraction(account["cash"])
    assets = account["assets"]
    wanted = {symbol: equity * weight for symbol, weight in weights.items()}
    held = {symbol: holdings[symbol]["value"] for symbol in holdings}
    missing = {symbol: wanted[symbol] - held.get(symbol, ZERO) for symbol in weights}
    orders: list[tuple[str, str, dict[str, Fraction]]] = []

    for symbol in sorted(symbol for symbol in weights if missing[symbol] <= -ONE):
        holding, asset = holdings[symbol], assets[symbol]
        price = holding["value"] / holding["quantity"]
        quantity = _floor(
            min(holding["available"], -missing[symbol] / price),
            Fraction(asset["quantity_step"]),
        )
        if quantity < Fraction(asset["minimum_quantity"]) or quantity * price < ONE:
            continue
        orders.append((symbol, "SELL", {"quantity": quantity}))
        cash += quantity * price

    reserve = equity * (ONE - sum(weights.values(), ZERO))
    tolerance = max(ONE, equity * CENT)
    short = False
    for symbol in sorted(symbol for symbol in weights if missing[symbol] >= ONE):
        asset, ask = assets[symbol], Fraction(assets[symbol]["ask"])
        amount = min(missing[symbol], cash - reserve)
        short = short or missing[symbol] - amount > tolerance
        amount = _floor(amount, CENT)
        if amount < ONE:
            continue
        if asset["fractional"]:
            if asset["crypto"] and amount < Fraction(asset["minimum_quantity"]) * ask:
                continue
            orders.append((symbol, "BUY", {"amount": amount}))
            cash -= amount
            continue
        limit = _floor(ask, SUBCENT if ask < ONE else CENT)
        if not limit:
            continue
        quantity = _floor(amount / limit, ONE)
        if quantity * limit < ONE:
            continue
        orders.append((symbol, "BUY", {"quantity": quantity, "limit_price": limit}))
        cash -= quantity * limit
    return Plan(orders, "short of cash" if short else None)
