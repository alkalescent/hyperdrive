"""Tests for the entry points in scripts/, and for util/keepalive.py."""

import importlib
import runpy
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from botocore.exceptions import ClientError

from hyperdrive import Constants as C
from hyperdrive.TimeMachine import TimeTraveller
from hyperdrive.Workflow import Flow

RECENT = {"timeframe": "3m", "retries": C.DEFAULT_RETRIES}

# Script, provider, method and its options, and how many of 100 symbols the
# stored list holds. The last one can be a coin or a member of the Nasdaq 100.
UPDATE_SCRIPTS = [
    ("update_dividends", "Polygon", "save_dividends", RECENT, 100),
    ("update_splits", "Polygon", "save_splits", RECENT, 100),
    ("update_intraday", "Polygon", "save_intraday", {"timeframe": "3d"}, 99),
    ("update_hist_dividends", "Polygon", "save_dividends", {"timeframe": "max"}, 100),
    ("update_hist_splits", "Polygon", "save_splits", {"timeframe": "max"}, 100),
    ("update_hist_intraday", "Polygon", "save_intraday", {"timeframe": "30d"}, 99),
    ("update_hist_ohlc", "AlpacaData", "save_ohlc", {"timeframe": "10y"}, 99),
]


class Counter:
    """Minimal shared-counter replacement for direct worker tests."""

    def __init__(self) -> None:
        """Initialize the counter."""
        self.value = 0

    def get_lock(self) -> nullcontext[None]:
        """Return a no-op context manager."""
        return nullcontext()


def load_script(name: str) -> ModuleType:
    """Import a script module without executing its guarded entry point."""
    return importlib.import_module(name)


@pytest.mark.parametrize("name", [*(case[0] for case in UPDATE_SCRIPTS), "update_ohlc"])
def test_script_import_has_no_runtime_state(name: str) -> None:
    """Keep clients, symbol scopes, counters, and processes out of imports."""
    module = load_script(f"scripts.{name}")

    for runtime_name in ("alpc", "counter", "p1", "p2", "poly", "symbols"):
        assert runtime_name not in vars(module)


@pytest.mark.parametrize(
    ("name", "provider_name", "save_name", "options", "stocks"), UPDATE_SCRIPTS
)
@pytest.mark.parametrize(("missed", "exit_code"), [(5, 0), (6, 1), (100, 1)])
def test_update_fails_when_symbols_are_missed(
    name: str,
    provider_name: str,
    save_name: str,
    options: dict[str, str | int],
    stocks: int,
    missed: int,
    exit_code: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Try every symbol, and fail a run that updates less than 95% of them."""
    module = load_script(f"scripts.{name}")
    symbols = [f"S{index:02}" for index in range(100)]
    monkeypatch.setenv("POLYGON", "token")
    monkeypatch.setattr(C, "CI", False)
    monkeypatch.setattr(C, "TEST", False)
    monkeypatch.setattr(C, "POLY_CRYPTO_SYMBOLS", symbols[99:])
    clock = MagicMock()
    clock.now.return_value.hour = 12
    monkeypatch.setattr(module, "datetime", clock, raising=False)
    provider = MagicMock(provider="polygon")
    provider.get_symbols.return_value = symbols[:stocks]
    provider.get_ndx.return_value = pd.DataFrame({C.SYMBOL: symbols[98:]})
    save = getattr(provider, save_name)
    save.side_effect = [ConnectionError()] * missed + [["file"]] * (100 - missed)

    with patch.object(module, provider_name, return_value=provider):
        assert module.main() == exit_code

    assert [call.kwargs for call in save.call_args_list] == [
        {"symbol": symbol} | options for symbol in symbols
    ]


@pytest.mark.parametrize(
    ("name", "save_name", "exit_code"),
    [
        ("update_dividends", "save_dividends", 1),
        ("update_hist_dividends", "save_dividends", 1),
        ("update_hist_splits", "save_splits", 1),
        ("update_intraday", "save_intraday", 1),
        ("update_hist_intraday", "save_intraday", 1),
        # A quarter without a single split is normal.
        ("update_splits", "save_splits", 0),
    ],
)
def test_update_fails_when_nothing_is_stored(
    name: str,
    save_name: str,
    exit_code: int,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A source that answers every symbol with nothing must not pass as a success."""
    module = load_script(f"scripts.{name}")
    monkeypatch.setenv("POLYGON", "token")
    clock = MagicMock()
    clock.now.return_value.hour = 12
    monkeypatch.setattr(module, "datetime", clock, raising=False)
    provider = MagicMock(provider="polygon")
    provider.get_symbols.return_value = ["AAPL", "MSFT"]
    getattr(provider, save_name).return_value = []

    with patch.object(module, "Polygon", return_value=provider):
        assert module.main() == exit_code

    assert "Stored 0 " in capsys.readouterr().out


def test_ohlc_worker_uses_timeframe_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use the workflow timeframe when updating OHLC data."""
    module = load_script("scripts.update_ohlc")
    monkeypatch.setenv("OHLC_TIMEFRAME", "1m")
    monkeypatch.setattr(module.C, "CI", False)
    provider = MagicMock(provider="alpaca")
    counter = Counter()

    module._update_symbol(provider, "AAPL", "AAPL", 1, 1, counter)

    provider.save_ohlc.assert_called_once_with(symbol="AAPL", timeframe="1m", retries=1)
    assert counter.value == 1


@pytest.mark.parametrize(
    ("run_date", "last_trading_day"),
    [
        ("2026-06-22", "2026-06-18"),  # a Monday, after a holiday on Friday
        ("2026-09-08", "2026-09-04"),  # a Tuesday, after a holiday on Monday
        ("2012-10-31", "2012-10-26"),  # a Wednesday, after a storm closed two days
    ],
)
def test_ohlc_window_reaches_past_a_long_weekend(
    run_date: str, last_trading_day: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ask for a trading day on the first run after three or four without one."""
    module = load_script("scripts.update_ohlc")
    monkeypatch.delenv("OHLC_TIMEFRAME", raising=False)
    monkeypatch.setattr(module.C, "CI", False)
    provider = MagicMock(provider="alpaca")

    module._update_symbol(provider, "AAPL", "AAPL", 1, 1, Counter())

    timeframe = provider.save_ohlc.call_args.kwargs["timeframe"]
    started = datetime.fromisoformat(f"{run_date}T17:00:00+00:00")
    with patch("hyperdrive.TimeMachine.datetime") as clock:
        clock.now.side_effect = started.astimezone
        assert last_trading_day in TimeTraveller().dates_in_range(timeframe)


def test_ohlc_worker_replaces_coin_prices_stored_a_day_early(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Leave one row per UTC day in a coin's file, with the price of that day."""
    module = load_script("scripts.update_ohlc")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OHLC_TIMEFRAME", raising=False)
    monkeypatch.setattr(module.C, "CI", False)
    monkeypatch.setattr(module.C, "TEST", False)
    monkeypatch.setenv("ALPACA", "test_alpaca_key")
    monkeypatch.setenv("ALPACA_SECRET", "test_alpaca_secret")
    today = pd.Timestamp.now("UTC").tz_localize(None).normalize()
    prices = pd.Series(range(1000), index=pd.date_range(end=today, periods=1000))
    requested = []

    def request_bars(url: str, params: dict[str, str], **kwargs: object) -> MagicMock:
        requested.append(params["start"])
        bars = [
            {"t": f"{day:%Y-%m-%d}T00:00:00Z", "o": price, "h": price, "l": price}
            | {"c": price}
            for day, price in prices[params["start"] :].items()
        ]
        response = MagicMock(ok=True)
        response.json.return_value = {"bars": {"BTC/USD": bars}}
        return response

    def download(key: str) -> None:
        Path(key).parent.mkdir(parents=True, exist_ok=True)
        rows = [
            f"{day:%Y-%m-%d}" + f",{price}" * 4
            for day, price in prices.shift(-1).dropna()[-120:].items()
            for _ in range(3)
        ]
        header = ",".join([C.TIME, C.OPEN, C.HIGH, C.LOW, C.CLOSE])
        Path(key).write_text("\n".join([header, *rows]))

    with (
        patch("hyperdrive.FileOps.Store") as store,
        patch("hyperdrive.DataSource.requests.get", side_effect=request_bars),
    ):
        store.return_value.download_file.side_effect = download
        store.return_value.finder = C.PathFinder()
        module.update_alpc_ohlc([], ["BTC/USD"], Counter())

    saved = pd.read_csv(C.PathFinder().get_ohlc_path("X%3ABTCUSD", "alpaca"))
    expected = prices[requested[0] :]
    assert saved[C.TIME].tolist() == [f"{day:%Y-%m-%d}" for day in expected.index]
    assert saved[C.CLOSE].tolist() == expected.tolist()


def write_stored_ohlc(key: str) -> None:
    """Write a stored OHLC history in place of an S3 download."""
    path = Path(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{C.TIME},{C.CLOSE}\n2026-11-20,272.9\n")


@pytest.mark.parametrize(
    ("fetch", "error"),
    [
        # Alpaca returns no bars, and the fetch raises on the missing date.
        ("no bars", "'date'"),
        # A fetch that returns an empty frame reaches the merge instead.
        ("empty frame", f"'{C.TIME}'"),
    ],
)
def test_ohlc_worker_counts_an_empty_fetch_as_failed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    fetch: str,
    error: str,
) -> None:
    """Count a symbol whose fetch returns no rows as failed, and save nothing."""
    module = load_script("scripts.update_ohlc")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OHLC_TIMEFRAME", raising=False)
    monkeypatch.setattr(module.C, "CI", False)
    monkeypatch.setenv("ALPACA_PAPER", "test_alpaca_key")
    monkeypatch.setenv("ALPACA_PAPER_SECRET", "test_alpaca_secret")
    alpaca = module.AlpacaData(paper=True)
    alpaca.reader.store.download_file = MagicMock(side_effect=write_stored_ohlc)
    alpaca.writer = MagicMock()
    if fetch == "empty frame":
        monkeypatch.setattr(alpaca, "get_ohlc", MagicMock(return_value=pd.DataFrame()))
    response = MagicMock(ok=True)
    response.json.return_value = {"bars": {}, "next_page_token": None}
    counter = Counter()

    with patch("hyperdrive.DataSource.requests.get", return_value=response):
        module._update_symbol(alpaca, "AAPL", "AAPL", 1, 1, counter)

    result = capsys.readouterr().out.splitlines()[-1]
    assert counter.value == 0
    assert result.startswith("[alpaca 1/1] AAPL: failed after ")
    assert result.endswith(f"s: {error}")
    alpaca.writer.update_csv.assert_not_called()


@pytest.mark.parametrize(
    ("args", "time"), [([], "00:00"), ([""], "00:00"), (["14:30"], "14:30")]
)
def test_sleep_waits_for_midnight_unless_told_otherwise(
    monkeypatch: pytest.MonkeyPatch, args: list[str], time: str
) -> None:
    """Wait for the given time, for as long as an on-time prediction run has to."""
    monkeypatch.setattr("sys.argv", ["sleep.py", *args])
    with patch.object(TimeTraveller, "sleep_until") as sleep_until:
        runpy.run_path("scripts/sleep.py")

    sleep_until.assert_called_once()
    assert sleep_until.call_args.args == (time,)
    latest = (
        Flow().get_workflow_start_time("predict")
        + sleep_until.call_args.kwargs["max_wait"]
    )
    assert f"{latest:%H:%M}" == "00:00"


@pytest.mark.parametrize(
    ("last_save", "saved"),
    [("2026-12-24 23:59:59", "false"), ("2026-12-25 00:00:35", "true")],
)
def test_check_signal_finds_a_save_since_midnight(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, last_save: str, saved: str
) -> None:
    """Tell a later start of the same day that the first one saved the signal."""
    module = load_script("scripts.check_signal")
    output = tmp_path / "output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    now = datetime(2026, 12, 25, 0, 2, tzinfo=UTC)

    with (
        patch.object(module, "datetime") as clock,
        patch.object(module.Store, "last_modified") as last_modified,
    ):
        clock.now.side_effect = now.astimezone
        last_modified.return_value = datetime.fromisoformat(f"{last_save}+00:00")
        module.main()

    last_modified.assert_called_once_with(C.PathFinder().get_signals_path())
    assert output.read_text() == f"saved={saved}\n"


def test_check_signal_gives_no_answer_when_s3_refuses(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Fail the step and leave no output, so the run goes on and predicts."""
    module = load_script("scripts.check_signal")
    output = tmp_path / "output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    refusal = ClientError({"Error": {"Code": "403"}}, "HeadObject")

    with (
        patch.object(module.Store, "last_modified", side_effect=refusal),
        pytest.raises(ClientError),
    ):
        module.main()

    assert not output.exists()


@pytest.mark.parametrize("refused", [False, True])
def test_keepalive_leaves_off_what_a_person_switched_off(
    monkeypatch: pytest.MonkeyPatch, refused: bool
) -> None:
    """Enable the active and paused workflows, and fail when GitHub refuses one."""
    # PyGithub answers a refusal with False and raises nothing.
    calls = {
        state: MagicMock(return_value=not refused)
        for state in ("active", "disabled_inactivity", "disabled_manually")
    }
    monkeypatch.setenv("GITHUB", "test-token")
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    failure = pytest.raises(SystemExit, match="active, disabled_inactivity")

    with patch("github.Github") as client, failure if refused else nullcontext():
        client.return_value.get_repo.return_value.get_workflows.return_value = [
            SimpleNamespace(name=state, state=state, enable=call)
            for state, call in calls.items()
        ]
        runpy.run_path("util/keepalive.py")

    enabled = [state for state, call in calls.items() if call.called]
    assert enabled == ["active", "disabled_inactivity"]


def test_update_api_import_has_no_runtime_state() -> None:
    """Build the API clients and read the signals only when main runs."""
    module = load_script("scripts.update_api")

    for runtime_name in ("df", "hist", "kr", "md", "signals", "symbol"):
        assert runtime_name not in vars(module)


@pytest.mark.parametrize(
    ("times", "dropped"),
    [
        (pd.date_range("2026-01-01", periods=30, freq="D"), 7),
        (pd.bdate_range("2026-01-01", periods=30), 5),
    ],
)
def test_update_api_preview_ends_a_week_early(
    times: pd.DatetimeIndex, dropped: int
) -> None:
    """Cut the preview by date for daily (crypto) and trading-day (stock) rows."""
    module = load_script("scripts.update_api")
    df = pd.DataFrame({C.TIME: times})

    delayed = module.delay_preview(df)

    assert delayed[C.TIME].max() == times[-1] - pd.Timedelta(days=7)
    assert len(delayed) == len(times) - dropped


def test_update_api_main_saves_delayed_previews(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Save USD and BTC previews that end one week before the latest row."""
    module = load_script("scripts.update_api")
    monkeypatch.setenv("SYMBOL", "BTC")
    times = pd.date_range("2026-01-01", periods=40, freq="D")
    market = MagicMock()
    market.get_ohlc.return_value = pd.DataFrame(
        {C.TIME: times, C.CLOSE: [100.0 + day for day in range(40)]}
    )
    market.reader.load_csv.return_value = pd.DataFrame(
        {C.TIME: times.strftime("%Y-%m-%d"), C.SIG: [day % 10 < 5 for day in range(40)]}
    )

    with (
        patch.object(module, "MarketData", return_value=market),
        patch.object(module, "Kraken") as kraken,
    ):
        kraken.return_value.get_fee.return_value = 0.26
        assert module.main() == 0

    _, preview = market.writer.save_json.call_args.args
    last = (times[-1] - pd.Timedelta(days=7)).strftime("%m/%d/%Y")
    for currency in ("BTC", "USD"):
        assert preview[currency]["data"][-1][C.TIME] == last
        assert len(preview[currency]["data"]) == 2 * (40 - 7)


RELEASE_FILES = ["hyperdrive-1.6.0.tar.gz", "hyperdrive-1.6.0-py3-none-any.whl"]
UNTAGGED_FILES = [
    "hyperdrive-1.5.1.dev3+g0123abc.tar.gz",
    "hyperdrive-1.5.1.dev3+g0123abc-py3-none-any.whl",
]


@pytest.mark.parametrize(
    ("files", "code"),
    [
        ([*RELEASE_FILES, ".gitignore"], 0),
        (UNTAGGED_FILES, 1),
        (RELEASE_FILES[:1], 1),
        ([*RELEASE_FILES, "hyperdrive-1.5.0.tar.gz"], 1),
        ([], 1),
    ],
    ids=["release", "untagged", "no-wheel", "stale-sdist", "empty"],
)
def test_check_dist_accepts_only_the_release_files(
    tmp_path: Path, files: list[str], code: int
) -> None:
    """Pass a build of the release version and refuse any other build."""
    module = load_script("scripts.check_dist")
    for name in files:
        (tmp_path / name).write_bytes(b"")

    assert module.main(["1.6.0", str(tmp_path)]) == code


def test_check_dist_refuses_missing_dir(tmp_path: Path) -> None:
    """Refuse a build directory that does not exist."""
    module = load_script("scripts.check_dist")

    assert module.main(["1.6.0", str(tmp_path / "dist")]) == 1
