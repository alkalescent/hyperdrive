"""Tests for scripts/version.py, which works out the version of the next release."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "version.py"

# A package's image or archive can hold the tests without the scripts
pytestmark = pytest.mark.skipif(not SCRIPT.exists(), reason="no scripts folder")


@pytest.mark.parametrize(
    ("tags", "messages", "part", "version"),
    [
        # One commit without a word, and with each word
        (["v1.2.3"], ["Fix a typo"], "minor", "v1.3.0"),
        (["v1.2.3"], ["Fix a typo\n\n#patch"], "patch", "v1.2.4"),
        (["v1.2.3"], ["Add a command\n\n#minor"], "minor", "v1.3.0"),
        (["v1.2.3"], ["Drop a command\n\n#major"], "major", "v2.0.0"),
        (["v1.2.3"], ["Write a note\n\n#none"], "none", "v1.2.3"),
        # Several commits: the largest part counts, and any part beats #none
        (["v1.2.3"], ["a #patch", "b #major", "c #minor"], "major", "v2.0.0"),
        (["v1.2.3"], ["a #patch", "b #minor"], "minor", "v1.3.0"),
        (["v1.2.3"], ["a #none", "b #patch"], "patch", "v1.2.4"),
        (["v1.2.3"], ["a", "b #patch"], "patch", "v1.2.4"),
        # The workflow reads [skip release]. Here such a commit is like any other.
        (["v1.2.3"], ["Update ruff [skip release]", "b"], "minor", "v1.3.0"),
        (["v1.2.3"], ["Update ruff [skip release]", "b #patch"], "patch", "v1.2.4"),
        # A word without its sign is text
        (["v1.2.3"], ["A major change of a patch"], "minor", "v1.3.0"),
        # The highest version counts, and not the last in the alphabet
        (["v1.9.0", "v1.10.0", "v1.2.0"], ["a"], "minor", "v1.11.0"),
        (["v9.9.9", "v10.0.0"], ["a #patch"], "patch", "v10.0.1"),
        # Prereleases and tags that are no version
        (["v1.2.3", "v1.3.0-rc.0", "v2.0.0-beta.1"], ["a"], "minor", "v1.3.0"),
        (["v1.2.3", "v9", "v9.9", "v9.9.9.9", "latest"], ["a"], "minor", "v1.3.0"),
        (["v1.2.3", "9.9.9", "app-v9.9.9", "v9.9.x"], ["a"], "minor", "v1.3.0"),
        # No release yet
        ([], ["a"], "minor", "v0.1.0"),
        (["v1.0.0-rc.0", "latest"], ["a #major"], "minor", "v0.1.0"),
    ],
)
def test_next_version(
    tags: list[str], messages: list[str], part: str, version: str, tmp_path: Path
) -> None:
    """Test what each kind of tag and commit message leads to."""
    repository = Repository(tmp_path)
    repository.commit("First #major")
    repository.tag(*tags)
    for message in messages:
        repository.commit(message)

    result = repository.run()

    assert result.returncode == 0, result.stderr
    old = result.stdout.splitlines()[0].removeprefix("old_tag=")
    assert old in (*tags, "v0.0.0")
    assert result.stdout == f"old_tag={old}\npart={part}\nnew_tag={version}\n"
    assert result.stderr == f"{old} -> {version} ({part})\n"


def test_second_run_keeps_the_version(tmp_path: Path) -> None:
    """Test a commit that has the newest tag gets no other one."""
    repository = Repository(tmp_path)
    repository.commit("First")
    repository.tag("v1.2.3")
    repository.commit("Second #major")
    repository.tag("v2.0.0", "v2.1.0-rc.0")

    result = repository.run()

    assert result.stdout == "old_tag=v2.0.0\npart=none\nnew_tag=v2.0.0\n"


def test_older_commit_gets_no_version(tmp_path: Path) -> None:
    """Test a second run of an older merge does not release old code as new."""
    repository = Repository(tmp_path)
    repository.commit("First")
    repository.commit("Second")
    repository.tag("v1.3.0")
    repository.git("checkout", "--quiet", "--detach", "HEAD~1")

    result = repository.run()

    assert result.returncode == 1
    assert "older than v1.3.0" in result.stderr
    assert result.stdout == ""


def test_shallow_clone_stops(tmp_path: Path) -> None:
    """Test a clone without the tags and the history gets no version."""
    repository = Repository(tmp_path / "full")
    repository.commit("First")
    repository.tag("v1.2.3")
    repository.commit("Second")
    url = repository.path.as_uri()
    repository.git("clone", "--quiet", "--depth=1", url, str(tmp_path / "clone"))

    result = Repository(tmp_path / "clone", new=False).run()

    assert result.returncode == 1
    assert "fetch-depth: 0" in result.stderr
    assert result.stdout == ""


class Repository:
    """A git repository for one test, without the settings of whoever runs it."""

    def __init__(self, path: Path, new: bool = True) -> None:
        """Start a repository in a folder, or take the one that is there."""
        self.path = path
        self.env = {name: os.environ[name] for name in os.environ if name[:4] != "GIT_"}
        self.env |= {
            "GIT_CONFIG_GLOBAL": str(path / "none"),
            "GIT_CONFIG_NOSYSTEM": "1",
        }
        for role in ("AUTHOR", "COMMITTER"):
            self.env |= {f"GIT_{role}_NAME": "test", f"GIT_{role}_EMAIL": "test"}
        if new:
            path.mkdir(exist_ok=True)
            self.git("init", "--quiet")

    def git(self, *args: str) -> None:
        """Run a git command."""
        subprocess.run(["git", *args], cwd=self.path, env=self.env, check=True)

    def commit(self, message: str) -> None:
        """Add a commit without files."""
        self.git("commit", "--quiet", "--allow-empty", "-m", message)

    def tag(self, *names: str) -> None:
        """Tag the newest commit."""
        for name in names:
            self.git("tag", name)

    def run(self) -> subprocess.CompletedProcess[str]:
        """Run the script here."""
        return subprocess.run(
            [sys.executable, str(SCRIPT)],
            cwd=self.path,
            env=self.env,
            capture_output=True,
            text=True,
            check=False,
        )
