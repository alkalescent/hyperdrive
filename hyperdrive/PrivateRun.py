"""Fetch the private code and run one of its jobs. The public log gets fixed lines only."""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import traceback
from base64 import b64encode, urlsafe_b64encode
from collections.abc import Callable
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from time import sleep, time
from types import FrameType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .Storage import Store

API = "https://api.github.com"
# What a job never gets: the App's key, a live account's keys, and the files through
# which a step talks to GitHub. The rest is what its workflow step names.
WITHHELD = {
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


def _app_jwt(app_id: str, key: str) -> str:
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding, rsa

    def encode(body: bytes) -> bytes:
        return urlsafe_b64encode(body).rstrip(b"=")

    now = int(time())
    claims = json.dumps({"iss": app_id, "iat": now - 60, "exp": now + 540}).encode()
    body = encode(b'{"alg":"RS256","typ":"JWT"}') + b"." + encode(claims)
    signer = serialization.load_pem_private_key(key.encode(), password=None)
    if not isinstance(signer, rsa.RSAPrivateKey):
        raise ValueError("App authentication failed")
    signed = signer.sign(body, padding.PKCS1v15(), hashes.SHA256())
    return (body + b"." + encode(signed)).decode()


def fetch(private: Path) -> str:
    """Clone the default branch with a token that reads this one repository."""
    import requests

    from . import Constants as C

    code = os.environ["PRIVATE_CODE"]
    if not re.fullmatch(r"[A-Za-z0-9-]+/[A-Za-z0-9_][A-Za-z0-9_.-]*", code):
        raise ValueError("Fetch configuration failed")

    with requests.Session() as api:
        api.trust_env = False
        api.headers["Authorization"] = "Bearer " + _app_jwt(
            os.environ["RENOVATE_APP_ID"], os.environ["RENOVATE_APP_PRIVATE_KEY"]
        )
        installation = api.get(
            f"{API}/repos/{code}/installation",
            timeout=C.API_TIMEOUT,
            allow_redirects=False,
        )
        installation.raise_for_status()
        token = api.post(
            f"{API}/app/installations/{int(installation.json()['id'])}/access_tokens",
            json={
                "repositories": [code.split("/")[1]],
                "permissions": {"contents": "read"},
            },
            timeout=C.API_TIMEOUT,
            allow_redirects=False,
        )
        token.raise_for_status()
        access = token.json()["token"]
        # The token stays out of the command line and of the clone's own settings
        env = {
            "PATH": os.defpath,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_LFS_SKIP_SMUDGE": "1",
            "GIT_CONFIG_COUNT": "2",
            "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
            "GIT_CONFIG_VALUE_0": "AUTHORIZATION: basic "
            + b64encode(f"x-access-token:{access}".encode()).decode(),
            "GIT_CONFIG_KEY_1": "http.followRedirects",
            "GIT_CONFIG_VALUE_1": "false",
        }

        def git(*args: str) -> bytes:
            return subprocess.run(
                ["git", *args],
                cwd=private.parent,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                check=True,
                timeout=5 * C.API_TIMEOUT,
            ).stdout

        try:
            git("clone", "--depth=1", f"https://github.com/{code}.git", str(private))
            return git("-C", str(private), "rev-parse", "HEAD").decode().strip()
        finally:
            # It ends by itself after an hour, so a failure here stops no job
            api.headers["Authorization"] = f"Bearer {access}"
            with suppress(requests.RequestException):
                api.delete(
                    f"{API}/installation/token",
                    timeout=C.API_TIMEOUT,
                    allow_redirects=False,
                )


def run_private(
    store: Store, root: Path, job: str, *, target: Path | None = None
) -> None:
    """Run runtime/JOB.py of the private code, and keep its output in the bucket."""
    from . import Constants as C

    finder = C.PathFinder()
    private = finder.get_private_root(root)
    log = finder.get_private_log_path(f"{datetime.now(UTC):%Y-%m-%dT%H%M%SZ}-{job}")
    with TemporaryFile(mode="w+b", dir=root) as output:
        try:
            for wait in C.PRIVATE_FETCH_WAITS:
                shutil.rmtree(private, ignore_errors=True)
                try:
                    commit = fetch(private)
                    break
                except Exception as error:
                    output.write(f"Fetch failed: {type(error).__name__}\n".encode())
                    sleep(wait)
            else:
                raise RuntimeError("Fetch failed")
            output.write(f"Commit {commit}\n".encode())
            output.flush()
            env = {k: v for k, v in os.environ.items() if k not in WITHHELD}
            env["PYTHONPATH"] = str(private)
            if target:
                env["TARGET_FILE"] = str(target)
            subprocess.run(
                [sys.executable, "-u", str(finder.get_private_script(private, job))],
                cwd=private,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                check=True,
            )
        except BaseException:
            output.write(b"Private step failed\n")
            raise
        finally:
            output.seek(0)
            store.get_bucket().upload_fileobj(output, log)


def _interrupted(signum: int, frame: FrameType | None) -> None:
    raise InterruptedError("Private step interrupted")


def quiet_cli(task: Callable[[], None]) -> int:
    """Let nothing but fixed lines through to the workflow's log."""
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as public:
        with open(os.devnull, "wb") as discard:
            os.dup2(discard.fileno(), 1)
            os.dup2(discard.fileno(), 2)
        print("Private step started", file=public, flush=True)
        try:
            signal.signal(signal.SIGTERM, _interrupted)
            task()
        except BaseException:
            print("Private step failed", file=public, flush=True)
            return 1
        print("Private step finished", file=public, flush=True)
        return 0


def main() -> int:
    """Run one job from a checkout that goes away with it."""

    def task() -> None:
        from .Storage import Store

        with TemporaryDirectory(dir=os.environ.get("RUNNER_TEMP")) as folder:
            store, root, job = Store(), Path(folder).resolve(), sys.argv[1]
            if job == "rebalance":
                from . import Constants as C
                from .Exchange import AlpacaEx
                from .Rebalance import Rebalance

                live = os.environ.get("REBALANCE_LIVE") == "true" and not C.TEST
                exchange = AlpacaEx(
                    token=os.environ.get("REBALANCE_ALPACA") if live else None,
                    secret=os.environ.get("REBALANCE_ALPACA_SECRET") if live else None,
                    paper=not live,
                )
                finder = C.PathFinder()
                try:
                    Rebalance(store, exchange).run(
                        finder.get_target_file(root),
                        lambda path: run_private(store, root, "decide", target=path),
                    )
                except BaseException:
                    # The public log says only that it failed
                    run_id = f"{datetime.now(UTC):%Y-%m-%dT%H%M%SZ}-{job}"
                    store.create_object(
                        finder.get_private_log_path(run_id), traceback.format_exc()
                    )
                    raise
            else:
                run_private(store, root, job)

    return quiet_cli(task)
