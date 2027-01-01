"""Print the version that the next release gets, as lines for a GitHub step's output.

Usage: python3 scripts/version.py >> "$GITHUB_OUTPUT"

The commits since the newest release tag name the part to raise, anywhere in
their messages: #major, #minor or #patch. The largest one counts, and without
any it is the minor part. #none keeps the version. A commit that has the newest
tag already keeps it too, so a second run of its release makes no new tag.
"""

import re
import subprocess
import sys

PARTS = ("major", "minor", "patch")
# No match: a prerelease such as v1.2.0-rc.0, and any other tag
RELEASE = re.compile(r"v(\d+)\.(\d+)\.(\d+)")


def newest(tags: list[str]) -> str | None:
    """Return the tag of the highest version, or None without a release."""
    releases = [match for tag in tags if (match := RELEASE.fullmatch(tag))]
    if not releases:
        return None
    return max(releases, key=lambda match: [int(n) for n in match.groups()])[0]


def bump(tag: str, messages: str) -> tuple[str, str]:
    """Return the part that the commit messages raise, and the version after it."""
    part = next((p for p in (*PARTS, "none") if f"#{p}" in messages), "minor")
    if part == "none":
        return part, tag
    numbers = [int(n) for n in tag.removeprefix("v").split(".")]
    place = PARTS.index(part)
    numbers[place:] = [numbers[place] + 1, *[0] * (len(PARTS) - 1 - place)]
    return part, "v" + ".".join(str(n) for n in numbers)


def git(*args: str) -> str:
    """Return what a git command prints."""
    return subprocess.run(
        ["git", *args],
        stdout=subprocess.PIPE,
        check=True,
        encoding="utf-8",
        errors="replace",
    ).stdout.strip()


def main() -> None:
    """Print the newest tag, the part that rises, and the next tag."""
    if git("rev-parse", "--is-shallow-repository") == "true":
        sys.exit("The version takes every tag and commit: set fetch-depth: 0")
    old = newest(git("tag").splitlines())
    if old is None:
        old = "v0.0.0"
        part, new = bump(old, "")
    elif old in git("tag", "--points-at", "HEAD").splitlines():
        part, new = "none", old
    elif not git("rev-list", "--max-count=1", f"refs/tags/{old}..HEAD"):
        sys.exit(f"This commit is older than {old}, so it gets no newer version")
    else:
        messages = git("log", "--format=%B", f"refs/tags/{old}..HEAD")
        part, new = bump(old, messages)
    print(f"{old} -> {new} ({part})", file=sys.stderr)
    print(f"old_tag={old}\npart={part}\nnew_tag={new}")


if __name__ == "__main__":
    main()
