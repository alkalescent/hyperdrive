"""Update recent stock split data from Polygon."""

import os

from hyperdrive import Constants as C
from hyperdrive.Constants import PathFinder
from hyperdrive.DataSource import Polygon


def main() -> int:
    """Update recent splits, and fail when too many symbols are missed."""
    polygon = Polygon()
    symbols = polygon.get_symbols()
    updated = 0
    for symbol in symbols:
        try:
            polygon.save_splits(
                symbol=symbol,
                timeframe="3m",
                retries=1 if C.TEST else C.DEFAULT_RETRIES,
            )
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
    if symbols:
        return 0 if updated / len(symbols) >= C.SCRIPT_FAILURE_THRESHOLD else 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
