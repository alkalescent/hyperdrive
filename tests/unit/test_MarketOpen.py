"""Tests for the market clock guard and its place in the Optimize Portfolio workflow.

Nothing here reaches Alpaca: the clock comes from stubs or a mocked HTTP layer.
"""

import re
import runpy
from datetime import UTC, datetime, time, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import requests
import responses
import yaml
from pytz import timezone

from hyperdrive import Constants as C
from util import market_open
from util.market_open import (
    MARGIN,
    describe,
    main,
    open_with_margin,
    time_left,
    write_output,
)

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "util" / "market_open.py"
WORKFLOW = ROOT / ".github" / "workflows" / "optimize.yml"

LIVE_KEY = "live-key-for-tests"
LIVE_SECRET = "live-secret-for-tests"


def make_clock(
    timestamp: str,
    is_open: Any = True,
    next_close: str = "2026-12-01T16:00:00-05:00",
) -> dict[str, Any]:
    """Build a clock body with the fields Alpaca documents."""
    return {
        "timestamp": timestamp,
        "is_open": is_open,
        "next_open": "2026-12-02T09:30:00-05:00",
        "next_close": next_close,
    }


OPEN_CLOCK = make_clock("2026-12-01T10:45:12-05:00")
CLOSED_CLOCK = make_clock("2026-12-01T07:00:00-05:00", is_open=False)


class TestOpenWithMargin:
    """Tests for the pure decision."""

    @pytest.mark.parametrize(
        ("clock", "expected"),
        [
            pytest.param(CLOSED_CLOCK, False, id="closed before the open"),
            pytest.param(
                make_clock(
                    "2026-12-01T17:00:00-05:00",
                    is_open=False,
                    next_close="2026-12-02T16:00:00-05:00",
                ),
                False,
                id="closed after the close",
            ),
            pytest.param(
                make_clock(
                    "2026-12-05T11:00:00-05:00",
                    is_open=False,
                    next_close="2026-12-07T16:00:00-05:00",
                ),
                False,
                id="closed on a Saturday",
            ),
            pytest.param(OPEN_CLOCK, True, id="open with hours to spare"),
            pytest.param(
                make_clock("2026-12-01T15:40:00-05:00"),
                True,
                id="open with exactly the margin left",
            ),
            pytest.param(
                make_clock("2026-12-01T15:40:01-05:00"),
                False,
                id="open one second inside the margin",
            ),
            pytest.param(
                make_clock("2026-12-01T15:59:30-05:00"),
                False,
                id="open in the last minute",
            ),
            pytest.param(
                make_clock("2026-12-01T16:30:00-05:00"),
                False,
                id="open with next_close already past",
            ),
            pytest.param(
                make_clock(
                    "2026-11-27T10:00:00-05:00", next_close="2026-11-27T13:00:00-05:00"
                ),
                True,
                id="early close with hours to spare",
            ),
            pytest.param(
                make_clock(
                    "2026-11-27T12:45:00-05:00", next_close="2026-11-27T13:00:00-05:00"
                ),
                False,
                id="early close inside the margin",
            ),
            pytest.param(
                make_clock(
                    "2026-06-01T10:45:00-04:00", next_close="2026-06-01T16:00:00-04:00"
                ),
                True,
                id="daylight time with hours to spare",
            ),
            pytest.param(
                make_clock(
                    "2026-06-01T15:45:00-04:00", next_close="2026-06-01T16:00:00-04:00"
                ),
                False,
                id="daylight time inside the margin",
            ),
        ],
    )
    def test_decision(self, clock: dict[str, Any], expected: bool) -> None:
        """Test the market opens the run only with the margin left."""
        assert open_with_margin(clock) is expected

    @pytest.mark.parametrize(
        ("timestamp", "next_close", "expected"),
        [
            pytest.param(
                "2026-12-01T20:30:00Z",
                "2026-12-01T16:00:00-05:00",
                True,
                id="UTC timestamp with 30 minutes left",
            ),
            pytest.param(
                "2026-12-01T20:41:00Z",
                "2026-12-01T16:00:00-05:00",
                False,
                id="UTC timestamp with 19 minutes left",
            ),
            pytest.param(
                "2026-12-01T15:30:00-05:00",
                "2026-12-01T21:00:00+00:00",
                True,
                id="close in UTC, 30 minutes left",
            ),
            pytest.param(
                "2026-12-01T15:45:00-05:00",
                "2026-12-01T21:00:00+00:00",
                False,
                id="close in UTC, 15 minutes left",
            ),
            pytest.param(
                "2026-12-01T10:45:12.512793421-05:00",
                "2026-12-01T16:00:00-05:00",
                True,
                id="nanosecond fraction",
            ),
            pytest.param(
                "2026-12-01T15:40:00.5-05:00",
                "2026-12-01T16:00:00-05:00",
                False,
                id="fraction pushes it inside the margin",
            ),
        ],
    )
    def test_offsets_are_respected(
        self, timestamp: str, next_close: str, expected: bool
    ) -> None:
        """Test the times compare as instants, whatever their UTC offsets."""
        assert (
            open_with_margin(make_clock(timestamp, next_close=next_close)) is expected
        )

    def test_margin_argument(self) -> None:
        """Test the margin is an argument with MARGIN as its default."""
        clock = make_clock("2026-12-01T15:30:00-05:00")
        assert open_with_margin(clock) is True
        assert open_with_margin(clock, timedelta(minutes=45)) is False
        assert open_with_margin(clock, margin=timedelta(minutes=30)) is True

    @pytest.mark.parametrize("is_open", ["true", "false", "", 1, 0, None, [True]])
    def test_is_open_must_be_a_boolean(self, is_open: Any) -> None:
        """Test a clock that does not say true or false is an error, not closed."""
        with pytest.raises(ValueError, match="is_open is not a boolean"):
            open_with_margin(make_clock("2026-12-01T10:45:12-05:00", is_open=is_open))

    @pytest.mark.parametrize("field", ["is_open", "timestamp", "next_close"])
    def test_missing_field(self, field: str) -> None:
        """Test a clock without a field the decision needs raises."""
        clock = dict(OPEN_CLOCK)
        del clock[field]
        with pytest.raises(KeyError, match=field):
            open_with_margin(clock)

    @pytest.mark.parametrize("field", ["timestamp", "next_close"])
    @pytest.mark.parametrize("is_open", [True, False])
    def test_unparseable_time(self, field: str, is_open: bool) -> None:
        """Test a bad time raises whether or not the market is open."""
        clock = make_clock("2026-12-01T10:45:12-05:00", is_open=is_open)
        clock[field] = "soon"
        with pytest.raises(ValueError, match="soon"):
            open_with_margin(clock)

    def test_time_without_offset(self) -> None:
        """Test one time without a UTC offset raises rather than guessing."""
        clock = make_clock(
            "2026-12-01T10:45:12", next_close="2026-12-01T16:00:00-05:00"
        )
        with pytest.raises(TypeError):
            open_with_margin(clock)

    @pytest.mark.parametrize("clock", [None, [], "open"])
    def test_not_a_clock(self, clock: Any) -> None:
        """Test an empty or odd response body raises."""
        with pytest.raises(TypeError):
            open_with_margin(clock)

    def test_time_left_across_a_daylight_saving_change(self) -> None:
        """Test the difference is exact when the two offsets differ."""
        # Friday 15:00 EST and Monday 16:00 EDT are the same time of day in UTC.
        clock = make_clock(
            "2026-03-06T15:00:00-05:00", next_close="2026-03-09T16:00:00-04:00"
        )
        assert time_left(clock) == timedelta(days=3)

    def test_margin_value(self) -> None:
        """Test the margin is 376 s plus 10 minutes, rounded up to 5 minutes."""
        assert MARGIN == timedelta(minutes=20)

    def test_margin_covers_the_live_fill_wait(self) -> None:
        """Test a longer live fill wait forces a new margin."""
        assert MARGIN >= timedelta(seconds=C.ORDER_FILL_TIMEOUT) + timedelta(minutes=10)


class TestDescribe:
    """Tests for the log line."""

    def test_open(self) -> None:
        """Test the line carries the decision, the clock's times, and the margin."""
        assert describe(OPEN_CLOCK, True) == (
            "open=true is_open=true timestamp=2026-12-01T10:45:12-05:00 "
            "next_open=2026-12-02T09:30:00-05:00 "
            "next_close=2026-12-01T16:00:00-05:00 left=18888s margin=1200s"
        )

    def test_closed(self) -> None:
        """Test a closed clock reads open=false and is_open=false."""
        assert describe(CLOSED_CLOCK, False) == (
            "open=false is_open=false timestamp=2026-12-01T07:00:00-05:00 "
            "next_open=2026-12-02T09:30:00-05:00 "
            "next_close=2026-12-01T16:00:00-05:00 left=32400s margin=1200s"
        )

    def test_open_inside_the_margin(self) -> None:
        """Test the line tells an open market apart from an open decision."""
        clock = make_clock("2026-12-01T15:50:00-05:00")
        line = describe(clock, open_with_margin(clock))
        assert line.startswith("open=false is_open=true ")
        assert line.endswith("left=600s margin=1200s")

    def test_margin_argument(self) -> None:
        """Test the line reports the margin the decision used."""
        assert describe(OPEN_CLOCK, True, timedelta(minutes=5)).endswith("margin=300s")

    def test_one_line(self) -> None:
        """Test the line has no line break, so the log shows one decision."""
        assert "\n" not in describe(OPEN_CLOCK, True)


class TestWriteOutput:
    """Tests for the GITHUB_OUTPUT file."""

    @pytest.mark.parametrize(
        ("decision", "line"), [(True, "open=true\n"), (False, "open=false\n")]
    )
    def test_writes_the_decision(
        self, tmp_path: Path, decision: bool, line: str
    ) -> None:
        """Test the file gets one open=true or open=false line."""
        path = tmp_path / "output"
        write_output(decision, str(path))
        assert path.read_text(encoding="utf-8") == line

    def test_appends(self, tmp_path: Path) -> None:
        """Test an earlier step's outputs stay in the file."""
        path = tmp_path / "output"
        path.write_text("earlier=1\n", encoding="utf-8")
        write_output(True, str(path))
        assert path.read_text(encoding="utf-8") == "earlier=1\nopen=true\n"

    @pytest.mark.parametrize("path", [None, ""])
    def test_without_a_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str | None
    ) -> None:
        """Test running outside a workflow writes nothing."""
        monkeypatch.chdir(tmp_path)
        write_output(True, path)
        assert list(tmp_path.iterdir()) == []


@pytest.fixture
def output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point GITHUB_OUTPUT at a file that holds an earlier output, with live keys."""
    path = tmp_path / "github_output"
    path.write_text("earlier=1\n", encoding="utf-8")
    monkeypatch.setenv("GITHUB_OUTPUT", str(path))
    monkeypatch.setenv("ALPACA", LIVE_KEY)
    monkeypatch.setenv("ALPACA_SECRET", LIVE_SECRET)
    return path


class TestMain:
    """Tests for the script's entry point."""

    @pytest.mark.parametrize(
        ("clock", "decision"),
        [
            pytest.param(OPEN_CLOCK, True, id="open"),
            pytest.param(CLOSED_CLOCK, False, id="closed"),
            pytest.param(make_clock("2026-12-01T15:50:00-05:00"), False, id="late"),
        ],
    )
    def test_writes_and_prints_the_decision(
        self,
        output: Path,
        capsys: pytest.CaptureFixture[str],
        clock: dict[str, Any],
        decision: bool,
    ) -> None:
        """Test the decision reaches GITHUB_OUTPUT and the log, with no key."""
        with patch.object(market_open, "AlpacaEx") as alpaca_class:
            alpaca_class.return_value.get_clock.return_value = clock
            main()

        alpaca_class.assert_called_once_with(LIVE_KEY, LIVE_SECRET)
        alpaca_class.return_value.get_clock.assert_called_once_with()
        word = str(decision).lower()
        assert output.read_text(encoding="utf-8") == f"earlier=1\nopen={word}\n"
        printed = capsys.readouterr().out
        assert printed == describe(clock, decision) + "\n"
        assert LIVE_KEY not in printed
        assert LIVE_SECRET not in printed

    @pytest.mark.parametrize(
        ("clock", "error"),
        [
            pytest.param(None, TypeError, id="empty body"),
            pytest.param([], TypeError, id="not a clock"),
            pytest.param(
                make_clock("2026-12-01T10:45:12-05:00", is_open="yes"),
                ValueError,
                id="odd is_open",
            ),
            pytest.param(
                make_clock("2026-12-01T10:45:12"), TypeError, id="time without offset"
            ),
        ],
    )
    def test_unreadable_clock_leaves_no_decision(
        self,
        output: Path,
        capsys: pytest.CaptureFixture[str],
        clock: Any,
        error: type[Exception],
    ) -> None:
        """Test a clock the decision cannot read raises, so the step fails."""
        with patch.object(market_open, "AlpacaEx") as alpaca_class:
            alpaca_class.return_value.get_clock.return_value = clock
            with pytest.raises(error):
                main()

        assert output.read_text(encoding="utf-8") == "earlier=1\n"
        assert "open=" not in capsys.readouterr().out

    @pytest.mark.parametrize(
        "failure",
        [
            pytest.param(RuntimeError("clock refused"), id="error status"),
            pytest.param(requests.exceptions.ConnectionError("down"), id="no network"),
            pytest.param(requests.exceptions.Timeout("slow"), id="timeout"),
        ],
    )
    def test_request_error_leaves_no_decision(
        self,
        output: Path,
        capsys: pytest.CaptureFixture[str],
        failure: Exception,
    ) -> None:
        """Test a failed clock request raises, so the step fails."""
        with patch.object(market_open, "AlpacaEx") as alpaca_class:
            alpaca_class.return_value.get_clock.side_effect = failure
            with pytest.raises(type(failure)):
                main()

        assert output.read_text(encoding="utf-8") == "earlier=1\n"
        assert "open=" not in capsys.readouterr().out

    def test_missing_keys(self, output: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Test a step without the Alpaca keys fails before any request."""
        monkeypatch.delenv("ALPACA")
        monkeypatch.delenv("ALPACA_SECRET")
        monkeypatch.delenv("ALPACA_PAPER", raising=False)
        monkeypatch.delenv("ALPACA_PAPER_SECRET", raising=False)

        with responses.RequestsMock() as rsps:
            with pytest.raises(Exception, match="missing Alpaca credentials"):
                main()
            assert len(rsps.calls) == 0

        assert output.read_text(encoding="utf-8") == "earlier=1\n"

    def test_reads_the_live_clock_over_http(
        self,
        output: Path,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Test the whole path from the step's env to GITHUB_OUTPUT."""
        # C.TEST is read at import, and AlpacaEx trades on paper whenever it is set.
        monkeypatch.setattr(C, "TEST", False)
        with responses.RequestsMock() as rsps:
            route = rsps.add(
                responses.GET,
                "https://api.alpaca.markets/v2/clock",
                json=OPEN_CLOCK,
            )
            main()

        assert route.call_count == 1
        headers = route.calls[0].request.headers
        assert headers is not None
        assert headers["APCA-API-KEY-ID"] == LIVE_KEY
        assert headers["APCA-API-SECRET-KEY"] == LIVE_SECRET
        assert output.read_text(encoding="utf-8") == "earlier=1\nopen=true\n"
        printed = capsys.readouterr().out
        assert printed.startswith("open=true is_open=true timestamp=")
        assert LIVE_KEY not in printed
        assert LIVE_SECRET not in printed

    @pytest.mark.parametrize("status", [401, 403, 429, 500, 503])
    def test_error_status_over_http(
        self,
        output: Path,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
        status: int,
    ) -> None:
        """Test a refused clock request fails the step and writes no decision."""
        monkeypatch.setattr(C, "TEST", False)
        with responses.RequestsMock() as rsps:
            rsps.add(
                responses.GET,
                "https://api.alpaca.markets/v2/clock",
                json={"message": "clock refused"},
                status=status,
            )
            with pytest.raises(RuntimeError, match="clock refused") as raised:
                main()

        assert LIVE_KEY not in str(raised.value)
        assert LIVE_SECRET not in str(raised.value)
        assert output.read_text(encoding="utf-8") == "earlier=1\n"
        assert "open=" not in capsys.readouterr().out

    def test_runs_main_only_as_a_script(self, output: Path) -> None:
        """Test importing the file reads no clock, and running it does."""
        with patch("hyperdrive.Exchange.AlpacaEx") as alpaca_class:
            alpaca_class.return_value.get_clock.return_value = OPEN_CLOCK

            runpy.run_path(str(SCRIPT), run_name="imported")
            assert alpaca_class.call_count == 0
            assert output.read_text(encoding="utf-8") == "earlier=1\n"

            runpy.run_path(str(SCRIPT), run_name="__main__")
            assert alpaca_class.call_count == 1

        assert output.read_text(encoding="utf-8") == "earlier=1\nopen=true\n"

    def test_script_error_escapes(self, output: Path) -> None:
        """Test an error in the script is not caught, so the process exits nonzero."""
        with patch("hyperdrive.Exchange.AlpacaEx") as alpaca_class:
            alpaca_class.return_value.get_clock.side_effect = RuntimeError("down")
            with pytest.raises(RuntimeError, match="down"):
                runpy.run_path(str(SCRIPT), run_name="__main__")

        assert output.read_text(encoding="utf-8") == "earlier=1\n"


def load_workflow() -> dict[Any, Any]:
    """Parse optimize.yml."""
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def load_steps() -> dict[str, dict[str, Any]]:
    """Map each step of optimize.yml's job to its definition, in file order."""
    return {step["name"]: step for step in load_workflow()["jobs"]["build"]["steps"]}


class TestOptimizeWorkflow:
    """Tests for the guard's place in optimize.yml."""

    def test_step_order(self) -> None:
        """Test the guard follows the install and comes before the trading steps."""
        assert list(load_steps()) == [
            "Checkout repo",
            "Set up Python",
            "Install uv",
            "Install dependencies",
            "Check market clock",
            "Decrypt script",
            "Optimize portfolio",
        ]

    def test_guard_step(self) -> None:
        """Test the guard runs the script with the Alpaca keys and nothing else."""
        guard = load_steps()["Check market clock"]
        assert guard["id"] == "clock"
        assert guard["env"] == {
            "ALPACA": "${{ secrets.ALPACA }}",
            "ALPACA_SECRET": "${{ secrets.ALPACA_SECRET }}",
        }
        assert guard["run"] == "uv run --frozen --no-dev python util/market_open.py"

    def test_guard_can_fail_the_run(self) -> None:
        """Test no step ignores its own failure, so a failed guard stops the job."""
        for name, step in load_steps().items():
            assert "continue-on-error" not in step, name

    def test_trading_steps_wait_for_the_guard(self) -> None:
        """Test both trading steps run only when the guard wrote open=true."""
        steps = load_steps()
        condition = "steps.clock.outputs.open == 'true'"
        assert steps["Decrypt script"]["if"] == condition
        assert steps["Optimize portfolio"]["if"] == condition
        # The install and the guard itself always run.
        conditional = [name for name, step in steps.items() if "if" in step]
        assert conditional == ["Decrypt script", "Optimize portfolio"]

    def test_cron(self) -> None:
        """Test the schedule keeps days 1 to 7 and moves to 14:45 UTC."""
        workflow = load_workflow()
        # PyYAML reads the key `on` as the boolean True.
        triggers = workflow.get("on", workflow.get(True))
        assert triggers["schedule"] == [{"cron": "45 14 1-7 * *"}]
        assert "workflow_dispatch" in triggers

    def test_cron_comment(self) -> None:
        """Test the comment under the cron translates it to Eastern time."""
        text = WORKFLOW.read_text(encoding="utf-8")
        assert re.search(
            r'- cron: "45 14 1-7 \* \*"\n\s+# 10:45am EDT, 9:45am EST\n', text
        )

    @pytest.mark.parametrize(
        "day",
        [
            pytest.param(datetime(2026, 12, 1), id="standard time"),
            pytest.param(datetime(2026, 7, 1), id="daylight time"),
        ],
    )
    def test_cron_starts_after_the_open(self, day: datetime) -> None:
        """Test an on-time start is past the 09:30 Eastern open in both seasons."""
        workflow = load_workflow()
        triggers = workflow.get("on", workflow.get(True))
        minute, hour, days, month, weekday = triggers["schedule"][0]["cron"].split()
        # A weekday field beside the day range would add every weekday of the month.
        assert (days, month, weekday) == ("1-7", "*", "*")
        start = day.replace(hour=int(hour), minute=int(minute), tzinfo=UTC)
        assert start.astimezone(timezone("America/New_York")).time() >= time(9, 30)

    def test_permissions_and_pins_are_kept(self) -> None:
        """Test the read-only token and the commit-pinned actions are unchanged."""
        assert load_workflow()["permissions"] == {"contents": "read"}
        pinned = [step["uses"] for step in load_steps().values() if "uses" in step]
        assert len(pinned) == 3
        for uses in pinned:
            assert re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", uses), uses
