"""Tests for the TimeMachine module."""

from datetime import UTC, datetime, timedelta, tzinfo
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pytest

from hyperdrive.Constants import PRECISE_TIME_FMT, TZ
from hyperdrive.TimeMachine import TimeTraveller

traveller = TimeTraveller()


class TestTimeTraveller:
    """Tests for the TimeTraveller time utility class."""

    def test_get_delta(self) -> None:
        """Test calculating time delta between two dates."""
        d1 = "2020-01-01"
        d2 = "2020-01-03"
        assert traveller.get_delta(d1, d2) == timedelta(days=2)

    def test_convert_delta(self) -> None:
        """Test converting timeframe strings to timedelta."""
        assert traveller.convert_delta("1d") == timedelta(days=1)
        assert traveller.convert_delta("3d") == timedelta(days=3)

        assert traveller.convert_delta("1w") == timedelta(days=7)
        assert traveller.convert_delta("3w") == timedelta(days=21)

        assert traveller.convert_delta("1m") == timedelta(days=30)
        assert traveller.convert_delta("3m") == timedelta(days=90)

        assert traveller.convert_delta("1y") == timedelta(days=365)
        assert traveller.convert_delta("3y") == timedelta(days=1095)

        with pytest.raises(ValueError):
            traveller.convert_delta("0")

    def test_convert_dates(self) -> None:
        """Test the window ends yesterday, counted from the date in New York."""
        # 20:00 on the 3rd in New York, which is already the 4th in UTC
        evening = datetime(2024, 11, 4, 1, tzinfo=UTC)

        with patch("hyperdrive.TimeMachine.datetime") as clock:
            clock.now.side_effect = lambda tz=UTC: evening.astimezone(tz)
            assert traveller.convert_dates("1w") == ("2024-10-27", "2024-11-02")

    def test_dates_in_range(self) -> None:
        """Test getting list of dates in a timeframe."""
        assert len(traveller.dates_in_range("1m")) > 20

    def test_dates_in_range_no_format(self) -> None:
        """Test dates_in_range returns datetime objects when format is empty."""
        dates = traveller.dates_in_range("1w", format="")
        assert len(dates) == 7
        # Should be datetime objects, not strings
        assert all(isinstance(d, datetime) for d in dates)

    def test_combine_date_time(self) -> None:
        """Test combining date and time strings into datetime."""
        dt = traveller.combine_date_time("2020-01-02", "09:30")
        assert dt == datetime(2020, 1, 2, 9, 30)

    def test_sleep_until(self) -> None:
        """Test sleeping until a scheduled time."""
        now = datetime(2026, 1, 5, 12, tzinfo=UTC)
        scheduled = (now + timedelta(seconds=5)).strftime(PRECISE_TIME_FMT)
        waits: list[float] = []

        with (
            patch("hyperdrive.TimeMachine.datetime", wraps=datetime) as clock,
            patch("hyperdrive.TimeMachine.sleep", side_effect=waits.append),
        ):
            clock.now.side_effect = lambda tz: (
                now + timedelta(seconds=sum(waits))
            ).astimezone(tz)
            traveller.sleep_until(scheduled)
            assert sum(waits) == 5

            elapsed = len(waits)
            now += timedelta(seconds=5)
            traveller.sleep_until(scheduled)
            assert len(waits) == elapsed

    @pytest.mark.parametrize(
        ("start", "until", "tz", "max_wait", "hours"),
        [
            ("2026-12-14 22:45", "00:00", UTC, 2, 1.25),  # in time for midnight
            ("2026-12-15 09:42", "00:00", UTC, 2, 0),  # past midnight
            ("2026-12-15 21:21", "00:00", UTC, 2, 0),  # next midnight out of reach
            ("2026-12-15 15:55", "00:00", UTC, None, 8 + 5 / 60),  # no limit
            # 23:30 in New York, on an ordinary night, then on those when its
            # clocks skip an hour and repeat one.
            ("2026-07-02 03:30", "04:00", TZ, None, 4.5),
            ("2026-03-08 04:30", "04:00", TZ, None, 3.5),
            ("2026-03-08 04:30", "04:00", ZoneInfo("America/New_York"), None, 3.5),
            ("2026-11-01 03:30", "04:00", TZ, None, 5.5),
            ("2026-11-01 03:30", "01:30", TZ, None, 3),  # the second of the two
            ("2026-11-01 03:30", "04:00", ZoneInfo("America/New_York"), 5, 0),
        ],
    )
    def test_sleep_until_waits_for_real_hours_up_to_the_limit(
        self, start: str, until: str, tz: tzinfo, max_wait: int | None, hours: float
    ) -> None:
        """Test how long the wait is, and that one beyond max_wait is skipped."""
        began = datetime.fromisoformat(start).replace(tzinfo=UTC)
        slept: list[float] = []
        limit = None if max_wait is None else timedelta(hours=max_wait)

        with (
            patch("hyperdrive.TimeMachine.datetime", wraps=datetime) as clock,
            patch("hyperdrive.TimeMachine.sleep", side_effect=slept.append),
        ):
            clock.now.side_effect = lambda tz: (
                began + timedelta(seconds=sum(slept))
            ).astimezone(tz)
            traveller.sleep_until(until, tz, max_wait=limit)

        assert sum(slept) == pytest.approx(hours * 3600)

    def test_get_delta_with_datetime(self) -> None:
        """Test get_delta with datetime objects instead of strings."""
        d1 = datetime(2020, 1, 1)
        d2 = datetime(2020, 1, 5)
        assert traveller.get_delta(d1, d2) == timedelta(days=4)

    def test_get_delta_no_d2(self) -> None:
        """Test get_delta with d2 defaulting to now."""
        d1 = datetime.now() - timedelta(days=10)
        delta = traveller.get_delta(d1)
        # Should be approximately 10 days
        assert delta.days >= 9 and delta.days <= 11

    def test_convert_timeframe(self) -> None:
        """Test convert_timeframe returns days string."""
        d1 = "2020-01-01"
        d2 = "2020-01-10"
        result = traveller.convert_timeframe(d1, d2)
        assert result == "9d"

    def test_get_time(self) -> None:
        """Test get_time parsing."""
        time_obj = traveller.get_time("14:30")
        assert time_obj.hour == 14
        assert time_obj.minute == 30

    def test_get_time_precise(self) -> None:
        """Test get_time with seconds."""
        time_obj = traveller.get_time("14:30:45")
        assert time_obj.hour == 14
        assert time_obj.minute == 30
        assert time_obj.second == 45

    def test_get_diff(self) -> None:
        """Test get_diff between two datetimes."""
        t1 = datetime(2020, 1, 1, 0, 0, 0)
        t2 = datetime(2020, 1, 1, 0, 1, 0)  # 1 minute later
        diff = traveller.get_diff(t1, t2)
        assert diff == 60.0  # 60 seconds

    def test_convert_date_string(self) -> None:
        """Test convert_date with string input."""
        date_str = "2020-01-01"
        result = traveller.convert_date(date_str)
        assert result == "2020-01-01"

    def test_convert_date_datetime(self) -> None:
        """Test convert_date with datetime input."""
        date_obj = datetime(2020, 1, 15)
        result = traveller.convert_date(date_obj)
        assert result == "2020-01-15"
