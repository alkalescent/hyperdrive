"""Made-up market data that several test files share."""

from datetime import UTC, datetime
from types import SimpleNamespace

import pandas as pd

from hyperdrive import Constants as C

# Timestamps in milliseconds for Polygon API mock
SAMPLE_OHLC_TIMESTAMPS = [
    1704067200000,  # 2024-01-01 00:00:00 UTC
    1704153600000,  # 2024-01-02 00:00:00 UTC
    1704240000000,  # 2024-01-03 00:00:00 UTC
]


SAMPLE_OHLC = pd.DataFrame(
    {
        C.TIME: ["2024-01-01", "2024-01-02", "2024-01-03"],
        C.OPEN: [100.0, 102.0, 101.0],
        C.HIGH: [105.0, 106.0, 104.0],
        C.LOW: [99.0, 101.0, 100.0],
        C.CLOSE: [103.0, 104.0, 102.0],
        C.VOL: [1000000, 1100000, 900000],
        C.AVG: [102.0, 103.5, 102.0],
    }
)


SAMPLE_DIVIDENDS = pd.DataFrame(
    {
        C.EX: ["2024-01-15", "2024-04-15", "2024-07-15"],
        C.PAY: ["2024-01-30", "2024-04-30", "2024-07-30"],
        C.DEC: ["2024-01-01", "2024-04-01", "2024-07-01"],
        C.DIV: [0.25, 0.25, 0.26],
    }
)


SAMPLE_SPLITS = pd.DataFrame(
    {
        C.EX: ["2022-07-18", "2020-08-31"],
        C.DEC: ["2022-07-01", "2020-08-01"],
        C.RATIO: [0.25, 0.2],  # 4:1 split = 0.25, 5:1 split = 0.2
    }
)


SAMPLE_SOPR = pd.DataFrame(
    {
        C.TIME: pd.date_range("2020-01-01", periods=100, freq="D"),
        C.SOPR: [1.0] * 100,
    }
)


def polygon_bar(utc_time: str) -> SimpleNamespace:
    """Build one bar as the Polygon client returns it."""
    start = datetime.fromisoformat(utc_time).replace(tzinfo=UTC)
    return SimpleNamespace(
        timestamp=int(start.timestamp() * 1000),
        open=100.0,
        high=105.0,
        low=99.0,
        close=103.0,
        volume=1000000.0,
        vwap=102.0,
        transactions=500,
    )
