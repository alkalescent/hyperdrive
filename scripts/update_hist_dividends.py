"""Update historical stock dividend data from Polygon."""

import os

from hyperdrive import Constants as C
from hyperdrive.Constants import PathFinder
from hyperdrive.DataSource import Polygon


def main() -> int:
    """Store all dividends of every symbol, and fail when too many are missed."""
    polygon = Polygon()
    symbols = polygon.get_symbols()
    updated = stored = 0
    for symbol in symbols:
        filename = PathFinder().get_dividends_path(
            symbol=symbol,
            provider=polygon.provider,
        )
        try:
            if polygon.save_dividends(symbol=symbol, timeframe="max"):
                stored += 1
            updated += 1
        except Exception as error:
            print(f"Polygon.io dividend update failed for {symbol}.")
            print(error)
        finally:
            if C.CI and os.path.exists(filename):
                os.remove(filename)
    print(f"Stored {stored} files for {len(symbols)} symbols.")
    # Some symbols have paid before, so a run without any got no data.
    if stored:
        return 0 if updated / len(symbols) >= C.SCRIPT_FAILURE_THRESHOLD else 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
