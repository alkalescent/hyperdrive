"""Tests for the metrics worked out from Bitcoin's block headers."""

from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from hyperdrive import Constants as C
from hyperdrive.Bitcoin import HeaderError

# 144 blocks a day. Block 840,000, which halves the reward, is the last of the
# 500th day, and the difficulty doubles for the last ten.
SAMPLE_BITCOIN_DAYS = pd.DataFrame(
    {
        C.TIME: pd.date_range("2022-12-08", periods=600, freq="D"),
        C.BLOCKS: [840_001 + 144 * day for day in range(-499, 101)],
        C.BITS: [0x1800FFFF] * 590 + [0x177FFF80] * 10,
    }
)


@pytest.fixture
def bitcoin(mock_file_ops: dict[str, MagicMock]) -> Any:
    """Create BitcoinData instance with made-up days and no network."""
    from hyperdrive.DataSource import BitcoinData

    source = BitcoinData()
    source.reader = mock_file_ops["reader"]
    source.reader.data_in_timeframe.side_effect = lambda df, col, tf: df
    source.writer = mock_file_ops["writer"]
    source.client = MagicMock()
    source.client.get_days.side_effect = SAMPLE_BITCOIN_DAYS.copy
    return source


class TestBitcoinData:
    """Unit tests for BitcoinData class."""

    def test_init(self) -> None:
        """Test BitcoinData initialization, which contacts nobody."""
        from hyperdrive.DataSource import BitcoinData

        source = BitcoinData()
        assert source.provider == "bitcoin"
        assert source.client.chain is None

    def test_get_s2f_ratio(self, bitcoin: Any) -> None:
        """Raise the stock over the flow of 365 days to the model's power."""
        df = bitcoin.get_s2f_ratio()
        assert list(df.columns) == [C.TIME, C.HALVING, C.RATIO]
        # The first day has no year behind it before the 366th.
        assert len(df) == len(SAMPLE_BITCOIN_DAYS) - 365
        assert df[C.TIME].iloc[0] == SAMPLE_BITCOIN_DAYS[C.TIME].iloc[365]

        # 100 days before the halving, every block of the year paid 6.25.
        stock = 19_687_500 - 14_399 * 6.25 - 1_000_000
        price = np.exp(-1.84) * (stock / (365 * 144 * 6.25)) ** 3.36
        assert df[C.RATIO].iloc[-201] == pytest.approx(price)

        # 100 days after it, 14,401 blocks of the year paid half of that.
        stock = 19_687_500 + 14_401 * 3.125 - 1_000_000
        flow = (365 * 144 - 14_401) * 6.25 + 14_401 * 3.125
        price = np.exp(-1.84) * (stock / flow) ** 3.36
        assert df[C.RATIO].iloc[-1] == pytest.approx(price)

    def test_get_halving(self, bitcoin: Any) -> None:
        """Count the days from the end of each day to the next halving's day."""
        df = bitcoin.get_s2f_ratio()
        waits = df.set_index(C.TIME)[C.HALVING]
        assert waits["2024-01-11"] == 99
        assert waits["2024-04-18"] == 1
        assert waits["2024-04-19"] == 0
        # The 195,600 blocks after the last day take 1,358.3 days at 144 a day.
        assert waits["2024-07-29"] == 1358
        assert waits["2024-04-20"] == 1458
        assert (waits["2024-04-20":].diff().dropna() == -1).all()

    def test_halving_pace(self, bitcoin: Any) -> None:
        """Expect the next halving at the pace of the last 365 days."""
        days = SAMPLE_BITCOIN_DAYS.copy()
        days.loc[days.index[-1], C.BLOCKS] += 2 * 365
        bitcoin.client.get_days.side_effect = days.copy
        # The 194,870 blocks left take 1,334.7 days at 146 a day.
        assert bitcoin.get_s2f_ratio()[C.HALVING].iloc[-1] == 1334

    def test_halving_eve(self, bitcoin: Any) -> None:
        """Count a day that ends one block short of the halving as the eve."""
        days = SAMPLE_BITCOIN_DAYS.copy()
        days[C.BLOCKS] -= 1
        bitcoin.client.get_days.side_effect = days.copy
        waits = bitcoin.get_s2f_ratio().set_index(C.TIME)[C.HALVING]
        assert waits["2024-04-20"] == 0
        assert waits["2024-04-21"] == 1457

    def test_get_diff_ribbon(self, bitcoin: Any) -> None:
        """Average the difficulty of the days up to each one."""
        df = bitcoin.get_diff_ribbon()
        assert list(df.columns) == [C.TIME, *C.MAs]
        # The longest average has no value before the 200th day.
        assert len(df) == len(SAMPLE_BITCOIN_DAYS) - 199
        assert df[C.TIME].iloc[0] == SAMPLE_BITCOIN_DAYS[C.TIME].iloc[199]

        # The difficulty doubles for the last ten days. A block takes 2 ** 32
        # hashes for each unit of it.
        difficulty = 2.0**40 * 2**32
        last = df.iloc[-1]
        assert last["MA9"] == 2 * difficulty
        assert last["MA14"] == pytest.approx(difficulty * (4 + 10 * 2) / 14)
        assert last["MA200"] == pytest.approx(difficulty * (190 + 10 * 2) / 200)
        assert (df[C.MAs].iloc[0] == difficulty).all()

    def test_timeframe(self, bitcoin: Any, mock_file_ops: dict[str, MagicMock]) -> None:
        """Leave the choice of rows to the reader."""
        for get_metric in (bitcoin.get_s2f_ratio, bitcoin.get_diff_ribbon):
            get_metric(timeframe="1m")
            args = mock_file_ops["reader"].data_in_timeframe.call_args.args
            assert args[1:] == (C.TIME, "1m")

    def test_retry(self, bitcoin: Any) -> None:
        """Ask the network again after a failure, then give up."""
        with patch("hyperdrive.DataSource.sleep"):
            bitcoin.client.get_days.side_effect = [
                HeaderError("too old"),
                SAMPLE_BITCOIN_DAYS.copy(),
            ]
            assert not bitcoin.get_s2f_ratio().empty
            bitcoin.client.get_days.side_effect = HeaderError("too old")
            with pytest.raises(HeaderError, match="too old"):
                bitcoin.get_diff_ribbon(retries=1)
