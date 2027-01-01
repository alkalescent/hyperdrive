"""Integration tests for DataSource module.

These tests make real API calls to external services.
Run with: pytest tests/integration/ -m integration -v
"""

from datetime import UTC, datetime, timedelta

import pytest

from hyperdrive import Constants as C

pytestmark = pytest.mark.integration


class TestPolygonIntegration:
    """Integration tests for Polygon API."""

    def test_polygon_live_dividends(self) -> None:
        """Test real Polygon dividend data."""
        from hyperdrive.DataSource import Polygon

        poly = Polygon()
        df = poly.get_dividends(symbol="AAPL", timeframe="5y")
        assert {C.EX, C.PAY, C.DEC, C.DIV}.issubset(df.columns)
        assert len(df) > 0

    def test_polygon_live_splits(self) -> None:
        """Test real Polygon splits data."""
        from hyperdrive.DataSource import Polygon

        poly = Polygon()
        df = poly.get_splits(symbol="AAPL")
        assert {C.EX, C.DEC, C.RATIO}.issubset(df.columns)

    def test_polygon_live_ohlc(self) -> None:
        """Test real Polygon OHLC data."""
        from hyperdrive.DataSource import Polygon

        poly = Polygon()
        df = poly.get_ohlc(symbol="AAPL", timeframe="1m")
        assert {C.TIME, C.OPEN, C.HIGH, C.LOW, C.CLOSE, C.VOL}.issubset(df.columns)
        assert len(df) > 10


class TestAlpacaIntegration:
    """Integration tests for Alpaca API."""

    def test_alpaca_live_ohlc(self) -> None:
        """Test real Alpaca OHLC data."""
        from hyperdrive.DataSource import AlpacaData

        alpc = AlpacaData(paper=True)
        df = alpc.get_ohlc(symbol="AAPL", timeframe="1m")
        assert {C.TIME, C.OPEN, C.HIGH, C.LOW, C.CLOSE, C.VOL}.issubset(df.columns)
        assert len(df) > 0


class TestLaborStatsIntegration:
    """Integration tests for Bureau of Labor Statistics API."""

    def test_bls_live_unemployment(self) -> None:
        """Test real BLS unemployment data."""
        from hyperdrive.DataSource import LaborStats

        bls = LaborStats()
        df = bls.get_unemployment_rate(timeframe="1y")
        assert {C.TIME, C.UN_RATE}.issubset(df.columns)
        assert len(df) > 0


class TestBitcoinIntegration:
    """Integration tests for the Bitcoin network."""

    def test_bitcoin_live_s2f(self) -> None:
        """Test the S2F ratio computed from real block headers."""
        from hyperdrive.DataSource import BitcoinData

        bitcoin = BitcoinData()
        df = bitcoin.get_s2f_ratio(timeframe="1y")
        assert {C.TIME, C.HALVING, C.RATIO}.issubset(df.columns)
        yesterday = datetime.now(UTC).date() - timedelta(days=1)
        assert df[C.TIME].iloc[-1].date() == yesterday

    def test_bitcoin_live_fallback(self) -> None:
        """Test that the fallback node serves the headers other nodes do."""
        from hyperdrive.Bitcoin import HeaderClient

        client = HeaderClient()
        chain = client.ask_rpc(client.load())
        assert chain.is_current()


class TestBitviewIntegration:
    """Integration tests for the Bitview API."""

    def test_bitview_live_sopr(self) -> None:
        """Test real SOPR data."""
        from hyperdrive.DataSource import Bitview

        bitview = Bitview()
        df = bitview.get_sopr(timeframe="1y")
        assert {C.TIME, C.SOPR}.issubset(df.columns)
        yesterday = datetime.now(UTC).date() - timedelta(days=1)
        assert df[C.TIME].iloc[-1].date() == yesterday


class TestWikimediaIntegration:
    """Integration tests for Wikimedia's page views API."""

    def test_wikimedia_live_page_views(self) -> None:
        """Test real page views of an article whose title needs escaping."""
        from hyperdrive.DataSource import Wikimedia

        df = Wikimedia().get_page_views("AT&T", start="2026-12-01", end="2026-12-07")
        assert list(df.columns) == [C.TIME, C.VIEWS]
        assert len(df) == 7
        assert (df[C.VIEWS] > 0).all()


class TestAlternativeMeIntegration:
    """Integration tests for alternative.me's index."""

    def test_alternative_me_live_fear_greed(self) -> None:
        """Test the real index from its first day."""
        from hyperdrive.DataSource import AlternativeMe

        df = AlternativeMe().get_fear_greed()
        assert list(df.columns) == [C.TIME, C.FEAR_GREED]
        assert df[C.TIME].iloc[0].date().isoformat() == "2018-02-01"
        assert df[C.FEAR_GREED].between(0, 100).all()
