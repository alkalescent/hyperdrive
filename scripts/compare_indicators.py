"""Temporary: measure how far the computed series are from the stored ones.

Prints differences, dates, and row counts. Prints no stored value.
"""

import numpy as np
import pandas as pd

from hyperdrive import Constants as C
from hyperdrive.Bitcoin import HALVING_BLOCKS, get_supply
from hyperdrive.DataSource import Glassnode, MarketData

RECENT = "2019-01-13"


def pair(ours: pd.Series, stored: pd.Series) -> pd.DataFrame:
    """Join two dated series on the days both have."""
    both = pd.concat({"ours": ours, "stored": stored}, axis=1, join="inner").dropna()
    return both[np.isfinite(both["ours"])]


def get_gap(ours: pd.Series, stored: pd.Series, relative: bool) -> pd.Series:
    """Get the unscaled difference by day, relative or absolute."""
    both = pair(ours, stored)
    if relative:
        both = both[both["stored"] != 0]
        return both["ours"] / both["stored"] - 1
    return both["ours"] - both["stored"]


def summarize(gap: pd.Series) -> dict[str, object]:
    """Reduce a difference by day to a few numbers."""
    size = gap.abs()
    recent = size[size.index >= RECENT]
    return {
        "rows": len(gap),
        "bias": gap.median(),
        "median": size.median(),
        "p99": size.quantile(0.99),
        "largest": size.max(),
        "on": size.idxmax().date() if len(size) else None,
        "recent median": recent.median(),
        "recent p99": recent.quantile(0.99),
        "recent largest": recent.max(),
    }


def rank(name: str, gaps: dict[str, pd.Series], top: int = 8) -> None:
    """Print the candidates that come closest to a stored column."""
    table = pd.DataFrame({key: summarize(gap) for key, gap in gaps.items()}).T
    table = table.sort_values(["median", "p99"]).head(top)
    print(f"\n{name}\n{table.to_string(float_format='{:.4g}'.format)}")


def by_year(name: str, gap: pd.Series) -> None:
    """Print how the difference changes over the years."""
    years = gap.groupby(gap.index.year).agg(
        median=lambda year: year.abs().median(),
        p99=lambda year: year.abs().quantile(0.99),
        largest=lambda year: year.abs().max(),
        rows="size",
    )
    print(f"\n{name} by year\n{years.to_string(float_format='{:.3g}'.format)}")


def main() -> int:
    """Compare the class with the stored files, then the open definitions."""
    market, source = MarketData(), Glassnode(use_cookies=True)
    pairs = {
        "S2F": (market.finder.get_s2f_path(), source.get_s2f_ratio()),
        "Ribbon": (market.finder.get_diff_ribbon_path(), source.get_diff_ribbon()),
        "SOPR": (market.finder.get_sopr_path(), None),
    }
    stored, gaps = {}, {}
    for name, (path, ours) in pairs.items():
        file = market.reader.load_csv(path)
        file[C.TIME] = pd.to_datetime(file[C.TIME])
        stored[name] = file.set_index(C.TIME).sort_index()
        # get_sopr merges the stored rows, so take the new ones alone.
        if ours is None:
            source.bitview.finder.get_sopr_path = lambda: "data/none.csv"
            ours = source.get_sopr()
        ours = ours.set_index(C.TIME)
        first, last = ours.index.min().date(), ours.index.max().date()
        print(f"{name}: {len(ours)} rows, {first} to {last}")
        for column in ours:
            relative = column != C.HALVING
            gaps[column] = get_gap(ours[column], stored[name][column], relative)
        pairs[name] = (path, ours)
    rank("The class against the stored rows, unscaled", gaps, top=20)
    for column in (C.RATIO, C.HALVING, C.SOPR):
        by_year(column, gaps[column])

    ours, theirs = pairs["SOPR"][1][C.SOPR], stored["SOPR"][C.SOPR]
    shifts = {f"SOPR, shift {n}": get_gap(ours.shift(n), theirs, True) for n in (-1, 1)}
    rank("SOPR one day off", shifts)
    recent = pair(ours, theirs)[RECENT:]
    print("Correlation of SOPR since 2019:", round(recent.corr().iloc[0, 1], 5))
    sides = (recent["ours"] > 1) == (recent["stored"] > 1)
    print("Days on the same side of 1 since 2019:", round(sides.mean(), 5))

    days = source.client.get_days().set_index(C.TIME)
    blocks = days[C.BLOCKS]
    ratios = {}
    for window in (364, 365, 366):
        for coins, supply in {
            "supply": get_supply(blocks),
            "supply less the genesis coins": get_supply(blocks) - 50,
        }.items():
            model = np.exp(-1.84) * ((supply - 1e6) / supply.diff(window)) ** 3.36
            for shift in (-1, 0, 1):
                key = f"{coins}, {window}d, shift {shift}"
                ratios[key] = get_gap(model.shift(shift), stored["S2F"][C.RATIO], True)
    rank("Ratio by definition", ratios)

    # An earlier run may have saved its own rows over the stored history. The
    # rows after the last finished day can only be the stored forecast.
    file, last = stored["S2F"], blocks.index[-1]
    supply = get_supply(blocks)
    past = file[RECENT:last]
    left = HALVING_BLOCKS - blocks % HALVING_BLOCKS
    earlier = pd.DataFrame(
        {C.HALVING: np.ceil(left / 144), C.RATIO: supply / supply.diff(365)}
    ).reindex(past.index)
    same = np.isclose(past[earlier.columns], earlier, rtol=1e-9, atol=0).mean(axis=0)
    print("Share of stored rows an earlier run of this branch wrote:", same.round(4))

    ahead = file[last + pd.Timedelta(days=1) :]
    print(f"Forecast: {len(ahead)} rows, {(ahead == 0).sum().to_dict()} zeros")
    halving = pd.Timestamp("2028-04-20")
    wait = pd.to_timedelta(ahead[C.HALVING] + 1, unit="D")
    day = ahead.index.to_series() + wait
    offset = (day - halving).dt.days
    runs = offset.groupby((offset.diff() != 0).cumsum())
    print(f"Halving day implied by the forecast: {offset.nunique()} different")
    for _, run in list(runs)[:12]:
        first, until = run.index[0].date(), run.index[-1].date()
        print(f"  {first} to {until}: {run.iloc[0]} days from four years after")

    guesses = {}
    for start in ("2026-08-23", "2026-08-24", str(last.date())):
        for pace in (140, 142, 143, 144, 144.5, 145, 145.83, 146, 147, 148, 150):
            dates = pd.date_range(start, ahead.index[-1])
            chain = blocks[start] + pace * np.arange(len(dates))
            mined = get_supply(pd.Series(np.floor(chain).astype("int64"), index=dates))
            whole = pd.concat([supply[supply.index < start], mined])
            flow = whole.diff(365)
            model = np.exp(-1.84) * ((whole - 1e6) / flow) ** 3.36
            key = f"{pace} blocks a day from {start}"
            guesses[key] = get_gap(model, ahead[C.RATIO], True)[:"2028-02-29"]
    rank("Forecast ratio up to 2028-02, by assumed pace", guesses, top=6)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
