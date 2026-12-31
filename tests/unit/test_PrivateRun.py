import json
import re
import runpy
import subprocess
import sys
from base64 import urlsafe_b64decode
from pathlib import Path
from typing import Any, BinaryIO
from unittest.mock import Mock

import pytest
import responses
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from hyperdrive import Constants as C
from hyperdrive import PrivateRun as runner
from hyperdrive.Storage import Store

FINDER = C.PathFinder()
SHOW = """
import json, os, sys
print(json.dumps([dict(os.environ), os.getcwd(), sys.argv]))
print("::notice::fixture", file=sys.stderr)
"""


def test_app_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sign for the App, for less than the ten minutes that GitHub allows."""
    now = 1_800_000_000
    monkeypatch.setattr(runner, "time", lambda: now)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    *body, signed = runner._app_jwt("12", pem.decode()).split(".")
    head, claims = (json.loads(urlsafe_b64decode(part + "==")) for part in body)
    assert (head["alg"], claims["iss"]) == ("RS256", "12")
    assert claims["iat"] < now < claims["exp"] <= claims["iat"] + 600
    key.public_key().verify(
        urlsafe_b64decode(signed + "=="),
        ".".join(body).encode(),
        padding.PKCS1v15(),
        hashes.SHA256(),
    )


@pytest.mark.parametrize("case", ["ok", "name", "clone", "token"])
def test_fetch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    """Scope the token to one repository, keep it out of sight, and revoke it."""
    code = "fixture/../code" if case == "name" else "fixture/code"
    monkeypatch.setenv("PRIVATE_CODE", code)
    monkeypatch.setenv("RENOVATE_APP_ID", "fixture")
    monkeypatch.setenv("RENOVATE_APP_PRIVATE_KEY", "fixture")
    monkeypatch.setattr(runner, "_app_jwt", lambda *_: "signed")
    commands = []

    def git(args: list[str], **opts: Any) -> subprocess.CompletedProcess:
        assert opts["stderr"] == subprocess.DEVNULL
        assert opts["stdout"] == subprocess.PIPE
        assert opts["env"]["GIT_LFS_SKIP_SMUDGE"] == "1"
        header = "AUTHORIZATION: basic eC1hY2Nlc3MtdG9rZW46YWNjZXNz"
        assert opts["env"]["GIT_CONFIG_VALUE_0"] == header
        # Neither the App's key nor the token itself
        assert not {"signed", "access"} & {*args, *opts["env"].values()}
        assert "RENOVATE_APP_PRIVATE_KEY" not in opts["env"]
        commands.append(args[1:])
        if case == "clone":
            raise subprocess.CalledProcessError(1, args)
        return subprocess.CompletedProcess(args, 0, stdout=b"revision\n")

    monkeypatch.setattr(runner.subprocess, "run", git)
    private = FINDER.get_private_root(tmp_path)
    app = responses.matchers.header_matcher({"Authorization": "Bearer signed"})
    with responses.RequestsMock() as api:
        if case != "name":
            api.get(
                runner.API + "/repos/fixture/code/installation",
                json={"id": 1},
                match=[app],
            )
            api.post(
                runner.API + "/app/installations/1/access_tokens",
                json={"token": "access"},
                status=422 if case == "token" else 201,
                match=[
                    app,
                    responses.matchers.json_params_matcher(
                        {"repositories": ["code"], "permissions": {"contents": "read"}}
                    ),
                ],
            )
        if case in {"ok", "clone"}:
            # A token that outlives this call ends within the hour
            api.delete(
                runner.API + "/installation/token",
                status=500 if case == "ok" else 204,
                match=[
                    responses.matchers.header_matcher(
                        {"Authorization": "Bearer access"}
                    )
                ],
            )
        if case == "ok":
            assert runner.fetch(private) == "revision"
            url = "https://github.com/fixture/code.git"
            assert commands == [
                ["clone", "--depth=1", url, str(private)],
                ["-C", str(private), "rev-parse", "HEAD"],
            ]
        else:
            with pytest.raises((ValueError, OSError, subprocess.CalledProcessError)):
                runner.fetch(private)


class Bucket:
    """Keep what a run uploads."""

    def __init__(self, store: Mock) -> None:
        """Take the place of the bucket."""
        self.logs: dict[str, bytes] = {}
        store.get_bucket().upload_fileobj.side_effect = self.keep

    def keep(self, output: BinaryIO, key: str) -> None:
        """Read the log from where it stands."""
        self.logs[key] = output.read()

    def only(self) -> tuple[str, bytes]:
        """Return the one log of the run."""
        ((key, log),) = self.logs.items()
        return key, log


@pytest.fixture
def store() -> Mock:
    """Stand in for the bucket's client."""
    return Mock(spec=Store)


def give(
    monkeypatch: pytest.MonkeyPatch, script: str, failures: int = 0
) -> list[float]:
    """Fetch a script in place of the private code, after some failed tries."""
    waits: list[float] = []

    def fetch(private: Path) -> str:
        assert not private.exists()
        if len(waits) < failures:
            private.mkdir()
            raise ValueError("fixture name")
        file = FINDER.get_private_script(private, "job")
        file.parent.mkdir(parents=True)
        file.write_text(script)
        return "revision"

    monkeypatch.setattr(runner, "fetch", fetch)
    monkeypatch.setattr(runner, "sleep", waits.append)
    return waits


@pytest.mark.parametrize("decides", [False, True])
def test_job_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture,
    store: Mock,
    decides: bool,
) -> None:
    """Start in the private code with the step's settings, less the withheld ones."""
    bucket = Bucket(store)
    give(monkeypatch, SHOW)
    withheld = {
        "PRIVATE_CODE",
        "RENOVATE_APP_ID",
        "RENOVATE_APP_PRIVATE_KEY",
        "REBALANCE_ALPACA",
        "REBALANCE_ALPACA_SECRET",
        "GITHUB_ENV",
        "GITHUB_OUTPUT",
        "GITHUB_PATH",
        "GITHUB_STATE",
        "GITHUB_STEP_SUMMARY",
    }
    for name in withheld:
        monkeypatch.setenv(name, "fixture")
    monkeypatch.setenv("POLYGON", "forwarded")
    root = tmp_path.resolve()
    target = FINDER.get_target_file(root) if decides else None
    runner.run_private(store, root, "job", target=target)

    key, log = bucket.only()
    assert re.fullmatch(r"private.logs.20\d\d-\d\d-\d\dT\d{6}Z-job\.log", key)
    commit, shown, notice = log.decode().splitlines()
    assert (commit, notice) == ("Commit revision", "::notice::fixture")
    env, folder, argv = json.loads(shown)
    private = FINDER.get_private_root(root)
    assert (folder, argv) == (str(private), [str(private / "runtime" / "job.py")])
    assert env["PYTHONPATH"] == str(private)
    assert env["POLYGON"] == "forwarded"
    assert env.get("TARGET_FILE") == (str(target) if target else None)
    assert not withheld & env.keys()
    assert capfd.readouterr() == ("", "")


def test_script_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: Mock
) -> None:
    """Archive the traceback of a script that fails."""
    bucket = Bucket(store)
    give(monkeypatch, "raise ValueError('fixture error')")
    with pytest.raises(subprocess.CalledProcessError):
        runner.run_private(store, tmp_path, "job")
    lines = bucket.only()[1].decode().splitlines()
    assert lines[:2] == ["Commit revision", "Traceback (most recent call last):"]
    assert lines[-2:] == ["ValueError: fixture error", "Private step failed"]


@pytest.mark.parametrize("failures", [1, 3])
def test_fetch_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: Mock, failures: int
) -> None:
    """Try a few times, and keep the kind of each failure without its text."""
    bucket = Bucket(store)
    waits = give(monkeypatch, "print('ran')", failures)
    failed = b"Fetch failed: ValueError\n" * failures
    if failures < len(C.PRIVATE_FETCH_WAITS):
        runner.run_private(store, tmp_path, "job")
        assert bucket.only()[1].split() == (failed + b"Commit revision ran").split()
    else:
        with pytest.raises(RuntimeError, match="Fetch failed"):
            runner.run_private(store, tmp_path, "job")
        assert bucket.only()[1] == failed + b"Private step failed\n"
    assert waits == list(C.PRIVATE_FETCH_WAITS[:failures])


@pytest.mark.parametrize(
    ("end", "last"),
    [
        ("finished", ""),
        ("failed", "raise ValueError('fixture')"),
        # What GitHub sends to a step that it ends, before it kills it
        ("failed", "signal.raise_signal(signal.SIGTERM)"),
        ("failed", "signal.raise_signal(signal.SIGINT)"),
    ],
)
def test_public_status(end: str, last: str) -> None:
    """Keep Python, direct writes and shutdown output out of workflow logs."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            f"""
import atexit, os, signal
from hyperdrive.PrivateRun import quiet_cli
def task():
    atexit.register(lambda: os.write(2, b'fixture'))
    os.write(1, b'fixture')
    {last}
raise SystemExit(quiet_cli(task))
""",
        ],
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == (end == "failed")
    assert result.stdout.decode().splitlines() == [
        "Private step started",
        f"Private step {end}",
    ]
    assert not result.stderr


@pytest.mark.parametrize("fails", [False, True])
def test_main_removes_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: Mock, fails: bool
) -> None:
    """A finished or failed job leaves no private checkout on disk."""
    from hyperdrive import Storage

    Bucket(store)
    give(monkeypatch, "raise ValueError('fixture')" if fails else "print('fixture')")
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["fixture", "job"])
    monkeypatch.setattr(Storage, "Store", lambda: store)

    def cli(task: Any) -> int:
        if fails:
            with pytest.raises(subprocess.CalledProcessError):
                task()
            return 1
        task()
        return 0

    monkeypatch.setattr(runner, "quiet_cli", cli)
    assert runner.main() == int(fails)
    assert not list(tmp_path.iterdir())


def test_entrypoint_exits_with_main_status(monkeypatch: pytest.MonkeyPatch) -> None:
    """The command must pass the runner's failure to the workflow process."""
    monkeypatch.setattr(runner, "main", lambda: 1)
    with pytest.raises(SystemExit) as failure:
        runpy.run_path("scripts/run_private.py", run_name="__main__")
    assert failure.value.code == 1
