"""Update recent intraday stock and crypto data from Polygon."""

import os

from hyperdrive import Constants as C
from hyperdrive.DataSource import Polygon


def main() -> int:
    """Update recent minute bars, and fail when too many symbols are missed."""
    polygon = Polygon(os.environ["POLYGON"])
    symbols = polygon.get_symbols() + C.POLY_CRYPTO_SYMBOLS
    updated = stored = 0
    for symbol in symbols:
        filenames: list[str] = []
        try:
            filenames = polygon.save_intraday(symbol=symbol, timeframe=C.FEW_DAYS)
            stored += len(filenames)
            updated += 1
        except Exception as error:
            print(f"Polygon.io intraday update failed for {symbol}.")
            print(error)
        finally:
            if C.CI:
                for filename in filenames:
                    if os.path.exists(filename):
                        os.remove(filename)
    print(f"Stored {stored} files for {len(symbols)} symbols.")
    # Coins trade every day, so a run without any bar got no data.
    if stored:
        return 0 if updated / len(symbols) >= C.SCRIPT_FAILURE_THRESHOLD else 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
