"""Store each day's news articles on all stocks and coins from one provider."""

import os
import sys

from hyperdrive import Constants as C
from hyperdrive.Constants import PathFinder
from hyperdrive.DataSource import AlpacaData, Edgar, Polygon


def main(provider: str, since: str = "") -> int:
    """Store the last days' articles, or those of each missing day since a date.

    A second run with the same date goes on where the first one stopped. The provider
    sec gives press releases on earnings, and sec-all those on every item of an 8-K.
    """
    sources = {
        "polygon": Polygon,
        "alpaca": lambda: AlpacaData(paper=True),
        "sec": Edgar,
        "sec-all": lambda: Edgar(every_item=True),
    }
    source = sources[provider]()
    days = source.get_news_days(since)
    asked = stored = missed = in_a_row = 0
    for day in days:
        filename = PathFinder().get_news_path(day, source.provider)
        try:
            # A filing never changes, so the SEC is asked for each day once
            once = since or provider.startswith("sec")
            if once and source.writer.store.key_exists(filename):
                continue
            asked += 1
            if source.save_market_news(day):
                stored += 1
            in_a_row = 0
        except Exception as error:
            # Anyone can read this log, and an error's text can quote an article
            status = [arg for arg in error.args if isinstance(arg, int)]
            print(f"{provider} news failed for {day}:", type(error).__name__, *status)
            missed += 1
            in_a_row += 1
            if in_a_row == C.FEW:
                print("Stopped after several failures in a row.")
                return 1
        finally:
            if C.CI and os.path.exists(filename):
                os.remove(filename)
    print(f"Stored {stored} files for {asked} of {len(days)} days.")
    if not asked:
        return 0
    # One day can be without news, but not all of them
    if not stored and asked == len(days):
        return 1
    return 0 if (asked - missed) / asked >= C.SCRIPT_FAILURE_THRESHOLD else 1


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
