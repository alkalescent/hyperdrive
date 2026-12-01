"""Report whether the US stock market is open with time left to place orders.

Reads Alpaca's market clock with the keys in ALPACA and ALPACA_SECRET and writes
open=true or open=false to the file named by GITHUB_OUTPUT, so a workflow can
skip its trading steps on a closed day or a late start. Any error reading the
clock exits nonzero, so the step fails and the steps after it never run.
"""

import os
from datetime import datetime, timedelta
from typing import Any

from hyperdrive.Exchange import AlpacaEx

# Time the run needs before the close, read from the jobs API on 2026-12-01.
# The longest span from the end of "Install dependencies" to the end of
# "Optimize portfolio" in the 39 Optimize Portfolio runs from 2026-06-01 to
# 2026-11-07 that have step timings was 376 s (run 41336545214). The seven runs
# that timed out at the 300 s live fill wait (33976739799, 34044956396,
# 34150859630, 37139977814, 37221065892, 41336545214, 41536183007) took 330 to
# 376 s, and the other 32 took 247 s or less. 376 s plus 10 minutes is 16.3
# minutes, rounded up to a multiple of 5 minutes.
MARGIN = timedelta(minutes=20)


def time_left(clock: dict[str, Any]) -> timedelta:
    """Measure the time from the clock's timestamp to its next close.

    Args:
        clock: Alpaca's market clock. The two times carry their UTC offsets, so
            the difference is exact across daylight saving changes.

    Returns:
        Time from timestamp to next_close, negative when next_close is earlier.
    """
    return datetime.fromisoformat(clock["next_close"]) - datetime.fromisoformat(
        clock["timestamp"]
    )


def open_with_margin(clock: dict[str, Any], margin: timedelta = MARGIN) -> bool:
    """Decide whether the market is open with at least the margin before the close.

    Args:
        clock: Alpaca's market clock, with timestamp, is_open, next_open, and
            next_close.
        margin: Time that must remain before next_close.

    Returns:
        True when is_open is true and next_close is at least the margin after
        timestamp, else False.

    Raises:
        KeyError: If the clock has no is_open, timestamp, or next_close.
        ValueError: If is_open is not a boolean or a time cannot be parsed.
        TypeError: If only one of the two times carries a UTC offset.
    """
    if not isinstance(clock["is_open"], bool):
        raise ValueError(f"is_open is not a boolean: {clock['is_open']!r}")
    # Parsed even when the market is closed, so a malformed clock always raises.
    left = time_left(clock)
    return clock["is_open"] and left >= margin


def describe(clock: dict[str, Any], decision: bool, margin: timedelta = MARGIN) -> str:
    """Format the decision and the clock's times as one log line.

    Args:
        clock: Alpaca's market clock.
        decision: The result of open_with_margin for this clock.
        margin: The margin the decision used.

    Returns:
        One line with the decision, the clock's fields, and the seconds left.
    """
    return (
        f"open={str(decision).lower()} is_open={str(clock['is_open']).lower()} "
        f"timestamp={clock['timestamp']} next_open={clock['next_open']} "
        f"next_close={clock['next_close']} "
        f"left={int(time_left(clock).total_seconds())}s "
        f"margin={int(margin.total_seconds())}s"
    )


def write_output(decision: bool, path: str | None) -> None:
    """Append the decision to the GitHub output file.

    Args:
        decision: True to write open=true, False to write open=false.
        path: The file GITHUB_OUTPUT names. Nothing is written when it is unset,
            as when the script runs outside a workflow.
    """
    if path:
        with open(path, "a", encoding="utf-8") as file:
            file.write(f"open={str(decision).lower()}\n")


def main() -> None:
    """Read the clock, print the decision, and write it to GITHUB_OUTPUT."""
    alpaca = AlpacaEx(os.environ.get("ALPACA"), os.environ.get("ALPACA_SECRET"))
    clock = alpaca.get_clock()
    decision = open_with_margin(clock)
    print(describe(clock, decision))
    write_output(decision, os.environ.get("GITHUB_OUTPUT"))


if __name__ == "__main__":
    main()
