"""Temporary: find the definitions that come closest to the stored series.

Prints relative differences, dates, and row counts. Prints no stored value.
"""

import time

import numpy as np
import pandas as pd

from hyperdrive import Constants as C
from hyperdrive.Bitcoin import (
    HALVING_BLOCKS,
    RETARGET_BLOCKS,
    HeaderClient,
    get_difficulty,
    get_supply,
)
from hyperdrive.DataSource import BitcoinData, MarketData

RECENT = "2019-01-13"
WINDOWS = [1, 7, 10, 14, 28, 30, 60, 90, 120, 180, 200, 360, 365, 366, 463, 730]


def compare(ours: pd.Series, stored: pd.Series, relative: bool) -> dict[str, object]:
    """Summarize the difference between two dated series."""
    both = pd.concat({"ours": ours, "stored": stored}, axis=1, join="inner").dropna()
    both = both[np.isfinite(both["ours"])]
    scale = 1.0
    if relative:
        both = both[both["stored"] != 0]
        ratio = both["ours"] / both["stored"]
        scale = ratio[ratio.index >= RECENT].median()
        gap = (ratio / scale - 1).abs()
    else:
        gap = (both["ours"] - both["stored"]).abs()
    recent = gap[gap.index >= RECENT]
    return {
        "rows": len(gap),
        "scale": scale,
        "median": gap.median(),
        "largest": gap.max(),
        "on": gap.idxmax().date() if len(gap) else None,
        "recent median": recent.median(),
        "recent p99": recent.quantile(0.99),
        "recent largest": recent.max(),
        "recent on": recent.idxmax().date() if len(recent) else None,
    }


def rank(
    name: str,
    stored: pd.Series,
    candidates: dict[str, pd.Series],
    relative: bool = True,
    top: int = 6,
) -> None:
    """Print the candidates that come closest to a stored column."""
    table = pd.DataFrame(
        {label: compare(ours, stored, relative) for label, ours in candidates.items()}
    ).T.sort_values(["recent median", "recent p99"])
    print(f"\n{name}: {'relative' if relative else 'absolute'} difference")
    print(table.head(top).to_string(float_format="{:.5g}".format))
    best = table.index[0]
    report(f"{name} by year, {best}", candidates[best], stored, relative)


def report(name: str, ours: pd.Series, stored: pd.Series, relative: bool) -> None:
    """Print how the difference changes over the years and on which days it peaks."""
    both = pd.concat({"ours": ours, "stored": stored}, axis=1, join="inner").dropna()
    both = both[np.isfinite(both["ours"])]
    if relative:
        both = both[both["stored"] != 0]
        ratio = both["ours"] / both["stored"]
        gap = ratio / ratio[ratio.index >= RECENT].median() - 1
    else:
        gap = both["ours"] - both["stored"]
    years = gap.groupby(gap.index.year).agg(
        median=lambda year: year.median(),
        spread=lambda year: year.abs().median(),
        largest=lambda year: year.abs().max(),
        exact=lambda year: (year.abs() < 1e-9).mean(),
    )
    print(f"{name}\n{years.to_string(float_format='{:.3g}'.format)}")
    recent = gap[gap.index >= RECENT].abs().nlargest(8).index.sort_values()
    print("Days furthest off since 2019:", *recent.date)
    changes = both[both.index >= RECENT].pct_change().replace(np.inf, np.nan).dropna()
    print(f"Correlation of daily changes since 2019: {changes.corr().iloc[0, 1]:.4f}")


def shifted(candidates: dict[str, pd.Series]) -> dict[str, pd.Series]:
    """Add each candidate one day earlier and one day later."""
    return {
        f"{label}, shift {days}": series.shift(days)
        for label, series in candidates.items()
        for days in (-1, 0, 1)
    }


def describe(name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Print the extent of a stored file and return it by date."""
    if df.empty:
        print(f"\n{name}: no stored file")
        return df
    df = df.assign(**{C.TIME: pd.to_datetime(df[C.TIME])}).set_index(C.TIME)
    index = df.index
    missing = pd.date_range(index.min(), index.max()).difference(index)
    print(
        f"\n{name}: {len(df)} rows, {index.min().date()} to {index.max().date()},"
        f" {len(missing)} days missing, {index.duplicated().sum()} repeated,"
        f" columns {sorted(df.columns)}, zeros"
        f" {(df == 0).sum().to_dict()}, whole numbers"
        f" {((df % 1) == 0).mean().round(3).to_dict()}"
    )
    return df[~index.duplicated()].sort_index()


def main() -> int:
    """Compare every candidate with the stored files."""
    market = MarketData()
    s2f = describe("S2F", market.reader.load_csv(market.finder.get_s2f_path()))
    ribbon = describe(
        "Ribbon", market.reader.load_csv(market.finder.get_diff_ribbon_path())
    )
    describe("SOPR", market.reader.load_csv(market.finder.get_sopr_path()))

    client = HeaderClient()
    ask_node = client.ask_node
    for address in list(client.find_nodes())[:12]:
        start = time.monotonic()
        try:
            outcome = f"block {ask_node(address, client.load()).height}"
        except Exception as e:
            outcome = f"{type(e).__name__}: {e}"
        print(f"Node: {outcome} in {time.monotonic() - start:.1f}s")
    start = time.monotonic()
    chain = client.ask_rpc(client.load())
    print(f"Fallback: block {chain.height} in {time.monotonic() - start:.1f}s")
    start = time.monotonic()
    days = client.get_days().set_index(C.TIME)
    print(f"Sync: {len(days)} days in {time.monotonic() - start:.1f}s")

    source = BitcoinData()
    source.client = client
    for name, stored, ours in [
        ("S2F", s2f, source.get_s2f_ratio()),
        ("Ribbon", ribbon, source.get_diff_ribbon()),
    ]:
        if stored.empty:
            continue
        ours = ours.set_index(C.TIME)
        rows = {
            column: compare(ours[column], stored[column], column != C.HALVING)
            for column in ours
        }
        print(f"\n{name} as the class computes it")
        print(pd.DataFrame(rows).T.to_string(float_format="{:.5g}".format))

    blocks = days[C.BLOCKS]
    supply = get_supply(blocks)
    mined = supply.diff()
    subsidy = 50 / 2.0 ** ((blocks - 1) // HALVING_BLOCKS)

    if not s2f.empty:
        ratios = {"scheduled flow": supply / (subsidy * 144 * 365)}
        for window in WINDOWS:
            flow = supply.diff(window) / window * 365
            ratios[f"flow over {window}d"] = supply / flow
            ratios[f"stock before flow {window}d"] = supply.shift(window) / flow
            daily = (supply / (mined * 365)).replace(np.inf, np.nan)
            ratios[f"mean daily ratio {window}d"] = daily.rolling(window).mean()
            ratios[f"median daily ratio {window}d"] = daily.rolling(window).median()
        rank("S2F Ratio", s2f[C.RATIO], shifted(ratios), top=12)

        left = HALVING_BLOCKS - blocks % HALVING_BLOCKS
        halvings = blocks.index[(blocks // HALVING_BLOCKS).diff() > 0]
        following = halvings.searchsorted(blocks.index, side="right")
        known = following < len(halvings)
        dates = pd.Series(pd.NaT, index=blocks.index, dtype="datetime64[ns]")
        dates[known] = halvings[following[known]]
        until = (dates - blocks.index.to_series()).dt.days.astype(float)
        waits = {"days to the actual halving": until, "blocks left / 144": left / 144}
        for window in (1, 7, 14, 30, 90, 180, 200, 365):
            pace = blocks.diff(window) / window
            waits[f"blocks left / pace over {window}d"] = left / pace
        started = pd.Series(blocks.index, index=blocks.index).where(
            (blocks // HALVING_BLOCKS).diff() > 0
        )
        started.iloc[0] = blocks.index[0]
        since = (blocks.index.to_series() - started.ffill()).dt.days
        waits["1,460 days a period"] = 1460 - since
        rounded = {}
        for label, series in waits.items():
            rounded[label] = series
            rounded[f"floor {label}"] = np.floor(series)
            rounded[f"ceil {label}"] = np.ceil(series)
            rounded[f"round {label}"] = series.round()
        rank("Halving", s2f[C.HALVING], shifted(rounded), relative=False, top=12)

    if not ribbon.empty:
        last = days[C.BITS].map(get_difficulty)
        before = blocks.shift(fill_value=0)
        retarget = (blocks - 1) // RETARGET_BLOCKS * RETARGET_BLOCKS
        new = (blocks - retarget).where(retarget >= before, blocks - before)
        share = (new / (blocks - before)).where(blocks > before, 1)
        mean = last * share + last.shift(fill_value=1) * (1 - share)
        for column in C.MAs:
            window = int(column[2:])
            averages = {}
            for label, series in {"last": last, "mean": mean}.items():
                averages[f"SMA of {label}"] = series.rolling(window).mean()
                averages[f"EMA of {label}"] = series.ewm(
                    span=window, adjust=False
                ).mean()
            rank(column, ribbon[column], shifted(averages), top=3)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
