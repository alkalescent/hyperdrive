"""Time manipulation utilities for date calculations and scheduling."""

from datetime import datetime, timedelta, tzinfo
from datetime import time as dt_time
from time import sleep
from typing import overload

from .Constants import DATE_FMT, PRECISE_TIME_FMT, TIME_FMT, TZ, UTC

FlexibleDate = datetime | str


class TimeTraveller:
    """Time manipulation utility for date calculations and scheduling.

    Provides methods for calculating date differences, converting timeframes,
    generating date ranges, and managing sleep intervals based on schedules.
    """

    def get_delta(
        self, d1: FlexibleDate, d2: FlexibleDate | None = None, format: str = DATE_FMT
    ) -> timedelta:
        """
        Calculate the difference between two dates.

        Args:
            d1 (FlexibleDate):
                The first date, can be a datetime object or a string.
            d2 (FlexibleDate):
                The second date, defaults to the current time.
            format (str):
                The format to parse the date strings, defaults to DATE_FMT.

        Returns:
            timedelta: The absolute difference between the two dates.
        """
        d2_resolved: FlexibleDate = d2 or datetime.now()
        d1_dt = datetime.strptime(d1, format) if isinstance(d1, str) else d1
        d2_dt = (
            datetime.strptime(d2_resolved, format)
            if isinstance(d2_resolved, str)
            else d2_resolved
        )

        return abs(d2_dt - d1_dt)

    def convert_timeframe(self, d1: FlexibleDate, d2: FlexibleDate) -> str:
        """Convert two datetime objects to a string representation of the timeframe.

        Args:
            d1: The first date, can be a datetime object or a string.
            d2: The second date, can be a datetime object or a string.

        Returns:
            A string representation of the timeframe in days.
        """
        delta = self.get_delta(d1, d2)
        days = delta.days
        return f"{days}d"

    def convert_delta(self, timeframe: str) -> timedelta:
        """
        Convert a timeframe string to a timedelta object.

        Args:
            timeframe (str):
                A string representing the timeframe,
                e.g., '1d', '2w', '3m', '1y'.

        Returns:
            timedelta: A timedelta object representing the specified timeframe.

        Raises:
            ValueError: If the timeframe string is not in a supported format.
        """
        if timeframe == "max":
            return timedelta(days=36500)

        periods = {"y": 365, "m": 30, "w": 7, "d": 1}
        period = "y"
        idx = -1

        for curr_period in periods:
            idx = timeframe.find(curr_period)
            if idx != -1:
                period = curr_period
                break

        if idx == -1:
            supported = ", ".join(list(periods))
            error_msg = f"Only certain suffixes ({supported}) are supported."
            raise ValueError(error_msg)

        num = int(timeframe[:idx])
        days = periods[period] * num
        delta = timedelta(days=days)

        return delta

    def convert_dates(
        self, timeframe: str, format: str = DATE_FMT
    ) -> tuple[FlexibleDate, FlexibleDate]:
        """
        Convert a timeframe to a start and end date.

        Args:
            timeframe (str):
                A string representing the timeframe,
                e.g., '1d', '2w', '3m', '1y'.
            format (str):
                The format to return the dates in, defaults to DATE_FMT.

        Returns:
            tuple[FlexibleDate, FlexibleDate]:
                A tuple containing the start and end dates as strings.
        """
        # if timeframe='max': timeframe = '25y'
        end = datetime.now(TZ) - self.convert_delta("1d")
        delta = self.convert_delta(timeframe) - self.convert_delta("1d")
        start = end - delta
        if format:
            start = start.strftime(format)
            end = end.strftime(format)
        return start, end

    @overload
    def dates_in_range(self, timeframe: str) -> list[str]: ...

    @overload
    def dates_in_range(
        self, timeframe: str, format: str
    ) -> list[str] | list[datetime]: ...

    def dates_in_range(
        self, timeframe: str, format: str = DATE_FMT
    ) -> list[str] | list[datetime]:
        """
        Get a list of dates in the specified timeframe.

        Args:
            timeframe (str):
                A string representing the timeframe,
                e.g., '1d', '2w', '3m', '1y'.
            format (str):
                The format to return the dates in, defaults to DATE_FMT.
                An empty string returns datetime objects.

        Returns:
            list[str] | list[datetime]:
                The dates in the specified timeframe, as strings in the given
                format, or as datetime objects when the format is empty.
        """
        start, end = self.convert_dates(timeframe, "")
        # When format is empty string, convert_dates returns datetime objects
        if isinstance(start, str):
            start = datetime.strptime(start, DATE_FMT)
        if isinstance(end, str):
            end = datetime.strptime(end, DATE_FMT)
        dates_dt = [start + timedelta(days=x) for x in range(0, (end - start).days + 1)]
        if format:
            return [date.strftime(format) for date in dates_dt]
        return dates_dt

    def get_time(self, time_str: str) -> dt_time:
        """
        Converts time string to a time object.

        Args:
            time_str (str):
                A string representing the time, e.g., '14:30', '14:30:00'.

        Returns:
            dt_time: A time object representing the specified time.
        """
        return datetime.strptime(
            time_str, TIME_FMT if len(time_str.split(":")) == 2 else PRECISE_TIME_FMT
        ).time()

    def combine_date_time(self, date: str, time_str: str) -> datetime:
        """
        Combines date and time into a datetime object.

        Args:
            date (str):
                A string representing the date, e.g., '2025-01-01'.
            time_str (str):
                A string representing the time, e.g., '14:30', '14:30:00'.

        Returns:
            datetime: A datetime object combining the specified date and time.
        """
        date_dt = datetime.strptime(date, DATE_FMT)
        time_obj = self.get_time(time_str)
        return datetime.combine(date_dt, time_obj)

    def get_diff(self, t1: datetime, t2: datetime) -> float:
        """
        Get the difference in seconds between two datetime objects.

        Args:
            t1 (datetime):
                The first datetime object.
            t2 (datetime):
                The second datetime object.

        Returns:
            float: The absolute difference in seconds
            between the two datetimes.
        """
        return abs((t1 - t2).total_seconds())

    def sleep_until(
        self, time: str, tz: tzinfo = UTC, max_wait: timedelta | None = None
    ) -> None:
        """
        Sleep until the specified time in the given timezone.

        Args:
            time (str):
                A string representing the time to sleep until, e.g., '14:30'.
            tz (tzinfo):
                The timezone to use for the time, defaults to UTC.
            max_wait (timedelta | None):
                Return at once when the time is further away than this.
                None, the default, waits for as long as it takes.

        Returns:
            None: This function does not return anything.
        """
        # time could be "00:00"
        today = datetime.combine(datetime.now(tz).date(), self.get_time(time))
        # A pytz zone, such as TZ, finds the offset of a day only in localize().
        localize = getattr(tz, "localize", lambda day: day.replace(tzinfo=tz))
        # Compare in UTC, because the clocks of a zone skip or repeat an hour.
        prev_sched, next_sched = (
            localize(day).astimezone(UTC) for day in (today, today + timedelta(days=1))
        )
        curr = datetime.now(UTC)

        prev_diff = self.get_diff(curr, prev_sched)
        next_diff = self.get_diff(curr, next_sched)

        sched = next_sched if next_diff < prev_diff else prev_sched
        if max_wait is not None and sched - curr > max_wait:
            return

        diff = self.get_diff(curr, sched) if sched > curr else 0

        while diff > 0:
            curr = datetime.now(UTC)
            diff = self.get_diff(curr, sched) if sched > curr else 0
            sleep(diff)

    def convert_date(self, date: FlexibleDate) -> str:
        """
        Convert a date to a string in the specified format.

        Args:
            date (FlexibleDate):
                A date that can be a datetime object or a string.

        Returns:
            str: A string representation of the date in the specified format.
        """
        return date if isinstance(date, str) else date.strftime(DATE_FMT)
