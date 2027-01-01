"""Tests for the earlier name of the indicators' source."""

from unittest.mock import patch

from market_samples import SAMPLE_SOPR


def test_earlier_name() -> None:
    """Answer the scripts that ask for Glassnode, without a login."""
    from hyperdrive.DataSource import BitcoinData, Bitview, Glassnode

    with patch("hyperdrive.Bitcoin.socket.create_connection") as connect:
        glass = Glassnode(use_cookies=True)
    connect.assert_not_called()
    assert isinstance(glass, BitcoinData)
    assert type(glass).get_s2f_ratio is BitcoinData.get_s2f_ratio
    assert type(glass).get_diff_ribbon is BitcoinData.get_diff_ribbon
    assert glass.bitview.client is glass.client
    with patch.object(Bitview, "get_sopr", return_value=SAMPLE_SOPR) as get_sopr:
        assert glass.get_sopr(timeframe="1m", retries=1) is SAMPLE_SOPR
    get_sopr.assert_called_once_with(timeframe="1m", retries=1)


# These two belong to the Glassnode client that sources/Glassnode.py comments out.
# @pytest.fixture
# def mock_glassnode_api(
#     mock_env_vars: None,
# ) -> Generator[responses.RequestsMock, None, None]:
#     """Mock Glassnode API."""
#     with responses.RequestsMock(assert_all_requests_are_fired=False) as rsps:
#         base = "https://api.glassnode.com/v1"
#
#         # Mock S2F endpoint
#         rsps.add(
#             responses.GET,
#             f"{base}/metrics/indicators/stock_to_flow_ratio",
#             json=[{"t": 1609459200, "v": 50.0}] * 100,
#         )
#
#         # Mock difficulty ribbon
#         rsps.add(
#             responses.GET,
#             f"{base}/metrics/indicators/difficulty_ribbon",
#             json=[{"t": 1609459200, "o": dict.fromkeys(C.MAs, 100.0)}] * 100,
#         )
#
#         # Mock SOPR
#         rsps.add(
#             responses.GET,
#             f"{base}/metrics/indicators/sopr",
#             json=[{"t": 1609459200, "v": 1.0}] * 100,
#         )
#
#         yield rsps
#
#
# @pytest.fixture
# def glassnode(
#     mock_file_ops: dict[str, MagicMock], mock_glassnode_api: responses.RequestsMock
# ) -> Any:
#     """Create Glassnode instance with mocked dependencies."""
#     from hyperdrive.DataSource import Glassnode
#
#     glass = Glassnode()
#     glass.reader = mock_file_ops["reader"]
#     glass.writer = mock_file_ops["writer"]
#     return glass


# These belong to the Glassnode client that sources/Glassnode.py comments out.
# class TestGlassnode:
#     """Unit tests for Glassnode class."""
#
#     def test_init(self, glassnode: Any) -> None:
#         """Test Glassnode initialization."""
#         assert hasattr(glassnode, "base")
#         assert hasattr(glassnode, "version")
#         assert hasattr(glassnode, "token")
#         assert hasattr(glassnode, "provider")
#
#     def test_make_request(
#         self, glassnode: Any, mock_glassnode_api: responses.RequestsMock
#     ) -> None:
#         """Test making API request."""
#         url = "https://api.glassnode.com/v1/metrics/indicators/stock_to_flow_ratio"
#         response = glassnode.make_request(url)
#         assert response.ok
#
#     def test_make_request_uses_request_timeout(self, glassnode: Any) -> None:
#         """Bound Glassnode requests so a stalled connection cannot hang the job."""
#         url = "https://api.glassnode.com/v1/metrics/indicators/stock_to_flow_ratio"
#         with (
#             patch("hyperdrive.sources.Glassnode.requests.get") as get,
#             patch("hyperdrive.sources.Glassnode.sleep"),
#         ):
#             glassnode.make_request(url)
#
#         assert get.call_args.kwargs["timeout"] == C.API_TIMEOUT
#
#     def test_get_s2f_ratio(
#         self,
#         glassnode: Any,
#         mock_glassnode_api: responses.RequestsMock,
#         mock_file_ops: dict[str, MagicMock],
#     ) -> None:
#         """Test getting S2F ratio from Glassnode API."""
#         mock_file_ops["reader"].data_in_timeframe.side_effect = lambda df, col, tf: df
#         df = glassnode.get_s2f_ratio(timeframe="1y")
#         # Returns data from the mock
#         assert isinstance(df, pd.DataFrame)
#
#     def test_get_diff_ribbon(
#         self,
#         glassnode: Any,
#         mock_glassnode_api: responses.RequestsMock,
#         mock_file_ops: dict[str, MagicMock],
#     ) -> None:
#         """Test getting difficulty ribbon from Glassnode API."""
#         mock_file_ops["reader"].data_in_timeframe.side_effect = lambda df, col, tf: df
#         df = glassnode.get_diff_ribbon(timeframe="1y")
#         assert isinstance(df, pd.DataFrame)
#
#     def test_get_sopr(
#         self,
#         glassnode: Any,
#         mock_glassnode_api: responses.RequestsMock,
#         mock_file_ops: dict[str, MagicMock],
#     ) -> None:
#         """Test getting SOPR from Glassnode API."""
#         mock_file_ops["reader"].data_in_timeframe.side_effect = lambda df, col, tf: df
#         df = glassnode.get_sopr(timeframe="1y")
#         assert isinstance(df, pd.DataFrame)
