"""Update historical OHLC data from Alpaca."""

import os

from hyperdrive import Constants as C
from hyperdrive.Constants import PathFinder
from hyperdrive.DataSource import AlpacaData

TIMEFRAME = "10y"


def main() -> int:
    """Store years of daily prices, and fail when too many symbols are missed."""
    alpaca = AlpacaData(paper=C.TEST)
    symbols = sorted({*alpaca.get_symbols(), *alpaca.get_ndx()[C.SYMBOL]})
    updated = 0
    for symbol in symbols:
        filename = PathFinder().get_ohlc_path(
            symbol=symbol,
            provider=alpaca.provider,
        )
        try:
            alpaca.save_ohlc(symbol=symbol, timeframe=TIMEFRAME)
            updated += 1
        except Exception as error:
            print(f"Alpaca OHLC update failed for {symbol}.")
            print(error)
        finally:
            if C.CI and os.path.exists(filename):
                os.remove(filename)
    if symbols:
        return 0 if updated / len(symbols) >= C.SCRIPT_FAILURE_THRESHOLD else 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
