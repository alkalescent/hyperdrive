"""Update recent stock split data from Polygon."""

import os

from hyperdrive import Constants as C
from hyperdrive.Constants import PathFinder
from hyperdrive.DataSource import Polygon


def main() -> int:
    """Update recent splits, and fail when too many symbols are missed."""
    polygon = Polygon()
    symbols = polygon.get_symbols()
    updated = stored = 0
    for symbol in symbols:
        try:
            if polygon.save_splits(
                symbol=symbol,
                timeframe="3m",
                retries=1 if C.TEST else C.DEFAULT_RETRIES,
            ):
                stored += 1
            updated += 1
        except Exception as error:
            print(f"Polygon.io split update failed for {symbol}.")
            print(error)
        finally:
            filename = PathFinder().get_splits_path(
                symbol=symbol, provider=polygon.provider
            )
            if C.CI and os.path.exists(filename):
                os.remove(filename)
    print(f"Stored {stored} files for {len(symbols)} symbols.")
    # A quarter can pass without a split, so storing none is no failure.
    if symbols:
        return 0 if updated / len(symbols) >= C.SCRIPT_FAILURE_THRESHOLD else 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
