"""Date exceptions for recurring calendar events."""

from datetime import datetime, timedelta, timezone

import pytest

pytest.importorskip("dateutil")

from calendar_env.server.utils.recurrence_utils import (  # noqa: E402
    RecurrenceParseError,
    RecurrenceParser,
)


def test_all_day_recurrence_dates():
    # A weekly all-day meeting with one cancellation and two extra dates.
    start = datetime(2023, 10, 23, tzinfo=timezone.utc)
    parsed, occurrences = RecurrenceParser.parse_recurrence_list(
        [
            "RRULE:FREQ=WEEKLY;BYDAY=MO;COUNT=3",
            "EXDATE;VALUE=DATE:20231030",
            "RDATE;VALUE=DATE:20231031,20231101",
        ],
        start,
    )

    assert parsed["exdate_list"] == [start + timedelta(days=7)]
    assert parsed["rdate_list"] == [start + timedelta(days=i) for i in (8, 9)]
    assert list(occurrences) == [start + timedelta(days=i) for i in (0, 8, 9, 14)]


def test_date_exclusions_use_event_timezone_and_override_additions():
    start = datetime(2024, 2, 28, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    _, occurrences = RecurrenceParser.parse_recurrence_list(
        [
            "RRULE:FREQ=DAILY;COUNT=2",
            "RDATE;VALUE=DATE:20240229,20240301",
            "EXDATE;VALUE=DATE:20240228,20240229",
        ],
        start,
    )

    assert list(occurrences) == [start + timedelta(days=2)]


@pytest.mark.parametrize("value", ["20230229", "2023103", "20231030T120000Z"])
def test_invalid_all_day_date(value):
    with pytest.raises(RecurrenceParseError):
        RecurrenceParser.parse_recurrence_list(
            [f"RDATE;VALUE=DATE:{value}"], datetime(2023, 10, 23, tzinfo=timezone.utc)
        )


def test_timed_recurrence_dates_remain_utc():
    start = datetime(2023, 10, 23, 10, tzinfo=timezone.utc)
    _, occurrences = RecurrenceParser.parse_recurrence_list(
        [
            "RRULE:FREQ=DAILY;COUNT=2",
            "EXDATE:20231024T100000Z",
            "RDATE:20231025T103000Z",
        ],
        start,
    )

    assert list(occurrences) == [start, start + timedelta(days=2, minutes=30)]
