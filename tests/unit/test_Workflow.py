"""Tests for the Workflow module."""

import ast
import os
import re
import runpy
import shutil
import subprocess
import sys
import tomllib
from datetime import UTC, datetime, timedelta
from importlib.metadata import packages_distributions
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import yaml

from hyperdrive.TimeMachine import TimeTraveller
from hyperdrive.Workflow import Flow

flow = Flow()

WORKFLOWS = {
    path.stem: yaml.safe_load(path.read_text(encoding="utf-8"))
    for path in sorted(Path(".github/workflows").glob("*.yml"))
}
# PyYAML reads the key `on` as the boolean True.
SCHEDULED = [
    name for name, workflow in WORKFLOWS.items() if "schedule" in workflow[True]
]


@pytest.mark.parametrize("name", [*SCHEDULED, "release"])
def test_runs_never_overlap(name: str) -> None:
    """A late or manual run waits for the one in progress, and cancels nothing.

    Two runs would place the same orders, share one API rate limit, or write the
    same files. Two releases could give the older commit the higher version.
    """
    concurrency = WORKFLOWS[name]["concurrency"]
    # Either way, one group for the whole workflow
    assert concurrency["group"] in {"${{ github.workflow }}", name}
    assert concurrency["cancel-in-progress"] is False


@pytest.mark.parametrize("name", ["predict", "rebalance", "release"])
def test_every_waiting_run_is_kept(name: str) -> None:
    """By default a newer run replaces the waiting one.

    The newer release may publish nothing, and the waiting prediction may be one
    that a person started.
    """
    assert WORKFLOWS[name]["concurrency"]["queue"] == "max"


def test_rebalance_runs_hourly_across_utc_midnight() -> None:
    """Include the Eastern weekday evening in both daylight and standard time."""
    workflow = WORKFLOWS["rebalance"]
    assert [entry["cron"] for entry in workflow[True]["schedule"]] == [
        *(f"19 {hour} * * 1-5" for hour in range(11, 24)),
        *(f"19 {hour} * * 1-6" for hour in range(4)),
        *(f"19 {hour} * * 0" for hour in range(15, 24)),
    ]
    assert workflow["jobs"]["build"]["timeout-minutes"] == 240


def test_jobs_with_one_polygon_key_take_turns() -> None:
    """Each planned start comes after the time limit of the one before it."""
    slots = []
    for name in ("dividends", "splits", "ohlc", "intraday", "news"):
        (schedule,) = WORKFLOWS[name][True]["schedule"]
        minute, hour, *_ = schedule["cron"].split()
        start = int(hour) * 60 + int(minute)
        (job,) = (
            job
            for job in WORKFLOWS[name]["jobs"].values()
            if "secrets.POLYGON }" in str(job)
        )
        slots.append((start, start + job["timeout-minutes"]))
    slots.sort()
    starts = [start for start, _ in slots] + [slots[0][0] + 24 * 60]
    ends = [end for _, end in slots]
    assert all(end <= later for end, later in zip(ends, starts[1:], strict=True))


def test_news_jobs_get_the_keys_of_their_provider_only() -> None:
    """The paper account reads the news, and the date reaches no shell code."""
    jobs = WORKFLOWS["news"]["jobs"]
    keys = {
        "polygon": {"POLYGON"},
        "alpaca": {"ALPACA_PAPER", "ALPACA_PAPER_SECRET"},
        "sec": {"EDGAR_IDENTITY"},
    }
    assert jobs.keys() == keys.keys()
    for provider, job in jobs.items():
        run = job["steps"][-1]
        secrets = set(re.findall(r"secrets\.(\w+)", str(job)))
        assert {key for key in secrets if "AWS" not in key} == {
            "S3_BUCKET",
            *keys[provider],
        }
        assert run["env"]["SINCE"] == "${{ inputs.since }}"
        source = "sec-all" if provider == "sec" else provider
        assert run["run"].endswith(f'scripts/update_news.py {source} "$SINCE"')


@pytest.mark.parametrize("opens", [timedelta(hours=14.5), timedelta(hours=13.5)])
def test_a_late_start_reaches_every_session(opens: timedelta) -> None:
    """A delay that all planned starts share leaves one in each day's session.

    The open is 14:30 UTC in winter and 13:30 in summer, and a start waits 90
    minutes for it. Monday needs starts on Sunday.
    """
    week = timedelta(days=7)
    planned = []
    for schedule in WORKFLOWS["rebalance"][True]["schedule"]:
        minute, hour, *_, days = schedule["cron"].split()
        first, last = (int(day) for day in (days[0], days[-1]))
        planned += [
            timedelta(days=day, hours=int(hour), minutes=int(minute))
            for day in range(first, last + 1)
        ]
    for day in range(1, 6):
        start = timedelta(days=day) + opens - timedelta(minutes=90)
        close = timedelta(days=day) + opens + timedelta(hours=6.5)
        for delay in range(24):
            starts = [plan + timedelta(hours=delay) for plan in planned]
            assert any(
                start <= late < close or start <= late - week < close for late in starts
            ), (day, delay)


@pytest.fixture(scope="module")
def longest_wait() -> timedelta:
    """Run scripts/sleep.py without the wait, and read how long it can take."""
    with patch.object(TimeTraveller, "sleep_until") as sleep_until:
        runpy.run_path("scripts/sleep.py")
    return sleep_until.call_args.kwargs["max_wait"]


def test_a_prediction_waits_for_midnight_however_late_github_is(
    longest_wait: timedelta,
) -> None:
    """A delay that all planned starts share leaves one in reach of midnight."""
    planned = []
    for schedule in WORKFLOWS["predict"][True]["schedule"]:
        # One hour to a line: a line that names several skips some when it is late.
        minute, hour, *days = schedule["cron"].split()
        planned.append(timedelta(hours=int(hour), minutes=int(minute)))
        assert days == ["*", "*", "*"]
        assert int(minute), "GitHub is busiest at the start of an hour"

    for minutes in range(24 * 60):
        delay = timedelta(minutes=minutes)
        assert (
            min(-(start + delay) % timedelta(days=1) for start in planned)
            <= longest_wait
        )


def test_a_prediction_that_waits_ends_in_time(longest_wait: timedelta) -> None:
    """Keep half an hour of the job for the setup, the signal, and the order."""
    limit = timedelta(minutes=WORKFLOWS["predict"]["jobs"]["build"]["timeout-minutes"])
    assert limit <= timedelta(hours=6), "GitHub ends every job then"
    assert longest_wait + timedelta(minutes=30) <= limit


def test_a_saved_signal_ends_a_planned_run() -> None:
    """Look once the wait is over, and then neither predict, alert, nor order."""
    steps = WORKFLOWS["predict"]["jobs"]["build"]["steps"]
    *_, sleep, check, predict, order, _, _ = steps
    assert "scripts/sleep.py" in sleep["run"]
    assert "scripts/check_signal.py" in check["run"]
    assert "encrypted/predict_signal.py" in predict["run"]
    assert "scripts/execute_order.py" in order["run"]
    assert predict["if"] == f"steps.{check['id']}.outputs.saved != 'true'"
    # A prediction that failed may have sent its alerts, which the order waits for.
    predicted = f"steps.{predict['id']}.outcome != 'skipped'"
    assert order["if"] == f"${{{{ !cancelled() && {predicted} }}}}"

    # A re-run by hand never looks, and a start by hand only if it asks to.
    planned = "(github.event_name == 'schedule' || inputs.planned)"
    assert check["if"] == f"{planned} && github.run_attempt == 1"
    choice = WORKFLOWS["predict"][True]["workflow_dispatch"]["inputs"]["planned"]
    assert (choice["type"], choice["default"]) == ("boolean", False)
    # It looks where the prediction saves, and gets none of the other secrets.
    names = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_DEFAULT_REGION")
    assert check["env"] == {
        name: predict["env"][name] for name in (*names, "S3_BUCKET")
    }


def test_a_failed_check_fails_the_run_after_the_order() -> None:
    """An error leaves no answer, so the run predicts and orders without one."""
    *_, check, _, _, _, report = WORKFLOWS["predict"]["jobs"]["build"]["steps"]
    assert check["continue-on-error"] is True
    # A failed private record before it hides neither its error nor its exit code.
    failed = f"steps.{check['id']}.outcome == 'failure'"
    assert report["if"] == f"${{{{ !cancelled() && {failed} }}}}"
    assert report["run"].splitlines()[-1] == "exit 1"


SWITCHED = {
    "model": "create_model",
    "optimize": "optimize_portfolio",
    "predict": "predict_signal",
}
APP = {"RENOVATE_APP_ID", "RENOVATE_APP_PRIVATE_KEY"}


@pytest.mark.parametrize(("workflow", "script"), SWITCHED.items())
def test_a_job_has_its_own_switch(workflow: str, script: str) -> None:
    """One job runs the private code, and the others keep the encrypted scripts."""
    job = WORKFLOWS[workflow]["jobs"]["build"]
    switch = f"contains(vars.PRIVATE_JOBS, '{script}')"
    assert job["env"] == {"PRIVATE": f"${{{{ {switch} }}}}"}
    (decrypt,) = [step for step in job["steps"] if step.get("name") == "Decrypt script"]
    assert decrypt["if"].endswith("env.PRIVATE != 'true'")
    (run,) = [step for step in job["steps"] if f"{script}'" in step.get("run", "")]
    private = f"exec .venv/bin/python scripts/run_private.py {script}"
    plain = f"uv run --frozen --all-extras --no-dev python encrypted/{script}.py"
    on = "env.PRIVATE == 'true' &&"
    assert run["run"] == f"${{{{ {on} '{private}' || '{plain}' }}}}"
    # The encrypted script never sees the key that reads other repositories.
    for name in {"PRIVATE_CODE", *APP}:
        assert run["env"][name] == f"${{{{ {on} secrets.{name} || '' }}}}"


def test_a_model_job_names_every_extra() -> None:
    """Ray gives its workers the options of the job's `uv run`, for a new install."""
    text = "".join(str(workflow) for workflow in WORKFLOWS.values())
    runs = re.findall(r"uv run ([^']*)python (?:encrypted/|scripts/visualize)", text)
    assert len(runs) == 8
    assert all("--all-extras" in options for options in runs)


def get_imports(path: Path, node: ast.AST) -> list[str]:
    """Name what a node of a file imports: modules, and what it takes from one."""
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if not isinstance(node, ast.ImportFrom):
        return []
    package = path.parts[: -node.level] if node.level else ()
    module = ".".join([*package, *filter(None, [node.module])])
    return [module, *(f"{module}.{alias.name}" for alias in node.names)]


def get_libraries(script: str) -> set[str]:
    """List what a script imports, also through the modules of this repository.

    An import inside a function counts if one of these files uses its name.
    """
    paths, seen = [Path(script)], set()
    used: set[str | None] = {None, "__init__"}
    libraries = set()
    while paths:
        path = paths.pop()
        if path in seen or not path.exists():
            continue
        seen.add(path)
        function = {}
        # An inner function comes after the one around it.
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.FunctionDef):
                function |= dict.fromkeys(ast.walk(node), node.name)
            used.add(getattr(node, "attr", getattr(node, "id", None)))
            for name in get_imports(path, node):
                libraries.add((name.split(".")[0], function.get(node)))
                paths.append(Path(*name.split(".")).with_suffix(".py"))
    return {library for library, name in libraries if name in used}


def get_extras_by_library() -> dict[str, set[str]]:
    """Map each installed library to the extras that hold its package."""

    def normalize(package: str) -> str:
        return re.sub(r"[-_.]+", "-", re.split(r"[^\w.-]", package)[0]).lower()

    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    extras = {
        extra: set(map(normalize, packages))
        for extra, packages in project["project"]["optional-dependencies"].items()
        if extra != "all"
    }
    return {
        library: {name for name in extras if extras[name] & set(map(normalize, names))}
        for library, names in packages_distributions().items()
    }


LIGHT = [
    (f"{workflow}/{name}", job["steps"], match[1].strip('"').split())
    for workflow, content in WORKFLOWS.items()
    for name, job in content["jobs"].items()
    for step in job.get("steps", [])
    if (match := re.fullmatch(r"make ci EXTRAS=(.*)", step.get("run", "")))
]


@pytest.mark.parametrize(
    ("steps", "extras"), [job[1:] for job in LIGHT], ids=[job[0] for job in LIGHT]
)
def test_a_light_job_installs_the_extras_of_its_script(
    steps: list[dict[str, Any]], extras: list[str]
) -> None:
    """Without one, the job would stop at its import on the next scheduled run."""
    runs = " ".join(step.get("run", "") for step in steps)
    scripts = re.findall(r"scripts/\w+\.py", runs)
    assert scripts
    libraries = set().union(*map(get_libraries, scripts))
    needs = {
        library: names
        for library, names in get_extras_by_library().items()
        if library in libraries and names
    }
    missing = {library for library in needs if not needs[library] & set(extras)}
    assert missing == set()
    assert set(extras) <= set().union(*needs.values())


@pytest.mark.skipif(not shutil.which("make"), reason="make is not installed")
@pytest.mark.parametrize(
    ("argument", "options"),
    [
        (None, ["--all-extras"]),
        ("EXTRAS=", []),
        ("EXTRAS=trade backtest", ["--extra", "trade", "--extra", "backtest"]),
    ],
)
def test_make_ci_installs_the_named_extras(
    argument: str | None, options: list[str]
) -> None:
    """Every extra is the default, which the jobs with a model rely on."""
    command = ["make", "-n", "ci", *([argument] if argument else [])]
    # `make cov` runs this test, and would pass its own options on.
    env = {name: value for name, value in os.environ.items() if "MAKE" not in name}
    output = subprocess.run(
        command, check=True, capture_output=True, text=True, env=env
    )
    assert output.stdout.split() == ["uv", "sync", "--frozen", *options, "--no-dev"]


def test_no_switch_turns_on_another() -> None:
    """The variable is searched for each name, so none may be part of another."""
    text = "".join(str(workflow) for workflow in WORKFLOWS.values())
    names = set(re.findall(r"contains\(vars\.PRIVATE_JOBS, '(\w+)'\)", text))
    assert names == {*SWITCHED.values(), "forward", "rebalance"}
    assert not [(a, b) for a in names for b in names if a != b and a in b]


def test_a_pull_request_leaves_the_rebalanced_account_alone() -> None:
    """Its job cancels open orders and sells holdings that it does not know."""
    trading = [
        job
        for job in WORKFLOWS["pr"]["jobs"].values()
        if "encrypted/optimize_portfolio.py" in str(job.get("steps"))
    ]
    assert len(trading) == 1
    assert "!contains(vars.PRIVATE_JOBS, 'rebalance')" in trading[0]["if"]


def test_the_private_record_cannot_hold_up_the_signal() -> None:
    """It comes after the order, for a short time, and its error shows on the run."""
    *_, order, record, _ = WORKFLOWS["predict"]["jobs"]["build"]["steps"]
    assert "scripts/execute_order.py" in order["run"]
    assert "scripts/run_private.py forward" in record["run"]
    assert not record.get("continue-on-error")
    # Inside the half hour that the wait for midnight leaves
    assert record["timeout-minutes"] <= 15
    # It gets the paper account alone.
    assert {name for name in record["env"] if "AWS" not in name} == {
        "S3_BUCKET",
        "ALPACA_PAPER",
        "ALPACA_PAPER_SECRET",
        "PRIVATE_CODE",
        *APP,
    }


def test_a_run_that_waits_keeps_the_private_record_first(
    longest_wait: timedelta,
) -> None:
    """A run that starts in the evening would otherwise leave its day without one."""
    steps = WORKFLOWS["predict"]["jobs"]["build"]["steps"]
    *_, early, sleep, _, _, _, record, _ = steps
    assert "scripts/sleep.py" in sleep["run"]
    assert record["run"] in early["run"]
    assert early["env"] == record["env"]
    assert early["if"] in record["if"]

    # Every start that can wait is covered, and no other is held up.
    first = re.search(r"date -u \+%H%M\)\" -ge (\d\d)(\d\d) ]", early["run"])
    assert first
    start = timedelta(hours=int(first[1]), minutes=int(first[2]))
    spare = timedelta(days=1) - longest_wait - start
    assert timedelta(0) <= spare <= timedelta(minutes=30)
    # Its error stops neither the signal nor the record at the end.
    assert early["continue-on-error"] is True
    assert early["timeout-minutes"] <= 5


@pytest.mark.parametrize("name", SCHEDULED)
def test_scheduled_minutes_are_in_range(name: str) -> None:
    """GitHub accepts a step like */90 and starts the job every hour instead."""
    for schedule in WORKFLOWS[name][True]["schedule"]:
        minutes = schedule["cron"].split()[0]
        assert all(int(number) < 60 for number in re.findall(r"\d+", minutes))


def test_a_job_that_hangs_ends() -> None:
    """GitHub's own limit is six hours, and a waiting run waits as long."""
    endless = [
        (workflow, name)
        for workflow, content in WORKFLOWS.items()
        for name, job in content["jobs"].items()
        # A job that calls another workflow has no limit of its own.
        if "runs-on" in job and "timeout-minutes" not in job
    ]
    assert endless == []


def test_a_token_that_can_write_stays_off_the_disk() -> None:
    """Checkout leaves it in a file, which each installed package can read."""
    kept = [
        (workflow, name)
        for workflow, content in WORKFLOWS.items()
        for name, job in content["jobs"].items()
        if "write" in job.get("permissions", {}).values()
        for step in job.get("steps", [])
        if step.get("uses", "").startswith("actions/checkout@")
        and step.get("with", {}).get("persist-credentials") is not False
    ]
    assert kept == []


def test_actions_are_pinned_to_a_commit() -> None:
    """A tag can move to other code, so only this repository's actions have no hash."""
    files = Path(".github").glob("*/**/*.yml")
    text = "\n".join(path.read_text(encoding="utf-8") for path in files)
    uses = set(re.findall(r"uses: (\S+)", text))
    pinned = {name for name in uses if re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", name)}
    assert uses - pinned == {"./.github/actions/setup", "./.github/workflows/test.yml"}
    # Only the setup action names this one, so its file was read too.
    assert "astral-sh/setup-uv" in {name.split("@")[0] for name in pinned}


@pytest.mark.skipif(sys.platform == "win32", reason="The job runs on Ubuntu")
@pytest.mark.parametrize("refused", [False, True])
def test_keepalive_enables_workflows_with_its_own_token(
    tmp_path: Path, refused: bool
) -> None:
    """The job installs nothing, tries every workflow and fails when one is refused."""
    (job,) = WORKFLOWS["keepalive"]["jobs"].values()
    (step,) = job["steps"]
    assert step["env"] == {"GH_TOKEN": "${{ github.token }}"}
    assert job["permissions"] == {"actions": "write"}

    log = tmp_path / "calls"
    gh = tmp_path / "gh"
    gh.write_text(
        '#!/bin/bash\nif [ "$2" = --paginate ]; then printf "1\\n2\\n"; exit; fi\n'
        f'echo "$4" >> "{log}"\n'
        + ('[ "${4%/1/enable}" = "$4" ]\n' if refused else ""),
        encoding="utf-8",
    )
    gh.chmod(0o755)
    env = {
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "GITHUB_REPOSITORY": "owner/repo",
    }
    run = subprocess.run(
        ["bash", "-e", "-c", step["run"]], env=env, capture_output=True, text=True
    )
    path = "repos/owner/repo/actions/workflows"
    assert log.read_text().split() == [f"{path}/1/enable", f"{path}/2/enable"]
    assert run.returncode == refused
    assert ("workflows 1\n" in run.stdout) == refused


def test_paused_coin_order_does_not_contact_exchanges() -> None:
    """A changed signal must leave the coin exchanges untouched while paused."""
    from hyperdrive import Constants as C

    with (
        patch("hyperdrive.DataSource.MarketData") as market,
        patch("hyperdrive.Exchange.Binance") as binance,
        patch("hyperdrive.Exchange.Kraken") as kraken,
        patch("hyperdrive.OrderGuard.OrderGuard") as guard,
    ):
        market.return_value.reader.load_csv.return_value = pd.DataFrame(
            {C.TIME: ["2026-12-30", "2026-12-31"], C.SIG: [False, True]}
        )
        runpy.run_path("scripts/execute_order.py")
    binance.assert_not_called()
    kraken.assert_not_called()
    guard.assert_not_called()


def test_the_order_step_holds_exchange_keys_only_while_it_trades() -> None:
    """Paused trading needs no key, and trading again needs them back."""
    script = Path("scripts/execute_order.py").read_text(encoding="utf-8")
    trading = "\nshould_order = False" not in script
    keys = re.compile(r"(BINANCE|KRAKEN)\w*_(KEY|SECRET)")
    steps = [
        step
        for workflow in ("predict", "pr")
        for job in WORKFLOWS[workflow]["jobs"].values()
        for step in job.get("steps", [])
        if step.get("name") == "Execute order"
    ]
    assert [any(map(keys.fullmatch, step["env"])) for step in steps] == [trading] * 2


def test_the_job_that_may_publish_builds_nothing() -> None:
    """A build tool runs without the token that uploads to PyPI."""
    jobs = WORKFLOWS["release"]["jobs"]
    uploaders = [
        name for name, job in jobs.items() if "id-token" in job.get("permissions", {})
    ]
    assert uploaders == ["publish"]
    assert not [step for step in jobs["publish"]["steps"] if "run" in step]
    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    tools = project["build-system"]["requires"]
    assert tools and all("==" in tool for tool in tools)


class TestWorkFlow:
    """Tests for the Flow workflow management class."""

    def test_get_workflow_start_time(self) -> None:
        """Test getting scheduled start time for workflows."""
        with patch("hyperdrive.Workflow.datetime", wraps=datetime) as clock:
            clock.now.return_value = datetime(2026, 6, 15, tzinfo=UTC)
            assert flow.get_workflow_start_time("dividends") == datetime(
                2026, 6, 1, 12, tzinfo=UTC
            )
        with pytest.raises(AttributeError):
            flow.get_workflow_start_time("test")

    def test_is_workflow_running(self) -> None:
        """Test checking if a workflow is currently running."""
        with patch("hyperdrive.Workflow.MarketData") as MockMD:
            md = MagicMock()
            md.get_symbols.return_value = ["AAPL", "AMZN"]
            MockMD.return_value = md
            assert not flow.is_workflow_running("indicators")

    def test_is_workflow_running_ohlc(self) -> None:
        """Test is_workflow_running with ohlc workflow."""
        # Mock to control time and symbols
        with patch.object(flow, "get_workflow_start_time") as mock_time:
            mock_time.return_value = datetime.now(UTC)  # Now, aware

            with patch("hyperdrive.Workflow.MarketData") as MockMD:
                md = MagicMock()
                md.get_symbols.return_value = ["AAPL", "AMZN"]
                MockMD.return_value = md

                # Should be running since we just started
                result = flow.is_workflow_running("ohlc")
                assert result is True

    def test_is_workflow_running_dividends(self) -> None:
        """Test is_workflow_running with dividends workflow."""
        with patch.object(flow, "get_workflow_start_time") as mock_time:
            # Set start time to far in the past (timezone-aware)
            mock_time.return_value = datetime(2020, 1, 1, 0, 0, tzinfo=UTC)

            with patch("hyperdrive.Workflow.MarketData") as MockMD:
                md = MagicMock()
                md.get_symbols.return_value = ["AAPL"]
                MockMD.return_value = md

                # Should NOT be running since start time is in the past
                result = flow.is_workflow_running("dividends")
                assert result is False

    def test_is_workflow_running_splits(self) -> None:
        """Test is_workflow_running with splits workflow."""
        with patch.object(flow, "get_workflow_start_time") as mock_time:
            mock_time.return_value = datetime(2020, 1, 1, 0, 0, tzinfo=UTC)

            with patch("hyperdrive.Workflow.MarketData") as MockMD:
                md = MagicMock()
                md.get_symbols.return_value = ["AAPL"]
                MockMD.return_value = md

                result = flow.is_workflow_running("splits")
                assert result is False

    def test_is_workflow_running_intraday(self) -> None:
        """Test is_workflow_running with intraday workflow."""
        with patch.object(flow, "get_workflow_start_time") as mock_time:
            mock_time.return_value = datetime(2020, 1, 1, 0, 0, tzinfo=UTC)

            with patch("hyperdrive.Workflow.MarketData") as MockMD:
                md = MagicMock()
                md.get_symbols.return_value = ["AAPL"]
                MockMD.return_value = md

                result = flow.is_workflow_running("intraday")
                assert result is False

    def test_is_any_workflow_running(self) -> None:
        """Test is_any_workflow_running returns False when no workflows running."""
        with patch.object(flow, "is_workflow_running") as mock_running:
            mock_running.return_value = False

            result = flow.is_any_workflow_running()
            assert result is False
            assert mock_running.call_count == 4  # ohlc, intraday, dividends, splits

    def test_is_any_workflow_running_one_active(self) -> None:
        """Test is_any_workflow_running returns True when one workflow running."""
        with patch.object(flow, "is_workflow_running") as mock_running:
            # Return True for first workflow, False for rest
            mock_running.side_effect = [True, False, False, False]

            result = flow.is_any_workflow_running()
            assert result is True

    def test_calendar_scope_reserves_crypto_time(self) -> None:
        """Keep the Polygon slot reserved after the last stock request."""
        start = datetime(2026, 12, 29, 16, tzinfo=UTC)
        with (
            patch.object(flow, "get_workflow_start_time", return_value=start),
            patch("hyperdrive.Workflow.MarketData") as market,
            patch("hyperdrive.Workflow.datetime") as clock,
        ):
            market.return_value.get_symbols.return_value = ["AAPL"]
            clock.now.return_value = start + timedelta(seconds=60)
            assert flow.is_workflow_running("intraday", buffer_min=0)
            clock.now.return_value = start + timedelta(seconds=300)
            assert not flow.is_workflow_running("intraday", buffer_min=0)
