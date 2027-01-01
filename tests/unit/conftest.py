"""Fixtures that several test files share."""

import pytest


@pytest.fixture
def fake_clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Move time only while the code sleeps, so no test waits."""
    now = [0.0]

    def pass_time(seconds: float) -> None:
        now[0] += seconds
        # A wait without an end would hang the run, since no real time passes.
        assert now[0] < 3600, "still waiting after an hour"

    monkeypatch.setattr("hyperdrive.Exchange.monotonic", lambda: now[0])
    monkeypatch.setattr("hyperdrive.Exchange.sleep", pass_time)
    return now
