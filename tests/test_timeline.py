import re
from datetime import date

import pytest

from soberana_toolkit.timeline import PERIODS, Timeline, expected_period_starts, load_timeline


def write(path, text):
    path.write_text(text)
    return path


def test_load_timeline_reads_period_and_window(tmp_path):
    path = write(
        tmp_path / "monthly_2024.yaml",
        "name: monthly_2024\nperiod: month\nstart: 2024-01-01\nend: 2024-12-31\n",
    )
    timeline = load_timeline(path)
    assert timeline.name == "monthly_2024"
    assert timeline.period == "month"
    assert timeline.start == date(2024, 1, 1)
    assert timeline.end == date(2024, 12, 31)
    assert len(timeline.sha256()) == 64


def test_load_timeline_by_name_uses_directory(tmp_path):
    write(tmp_path / "weekly.yaml", "name: weekly\nperiod: week\nstart: 2024-01-01\nend: 2024-01-31\n")
    assert load_timeline("weekly", tmp_path).period == "week"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("name: x\nperiod: month\nstart: 2024-01-01\n", "missing keys ['end']"),
        ("name: x\nperiod: fortnight\nstart: 2024-01-01\nend: 2024-02-01\n", "period 'fortnight'"),
        ("name: x\nperiod: month\nstart: 2024-02-01\nend: 2024-01-01\n", "before start"),
    ],
)
def test_load_timeline_rejects_invalid_definitions(tmp_path, text, message):
    path = write(tmp_path / "bad.yaml", text)
    with pytest.raises(ValueError, match=re.escape(message)):
        load_timeline(path)


def test_load_timeline_requires_mapping(tmp_path):
    path = write(tmp_path / "list.yaml", "- a list\n")
    with pytest.raises(TypeError, match="expected a YAML mapping"):
        load_timeline(path)


def test_load_timeline_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="timeline definition not found"):
        load_timeline("absent", tmp_path)


def test_periods_match_openeo_aggregation_names():
    assert {"month", "week", "dekad", "year"} <= PERIODS


def timeline(period, start, end):
    return Timeline("test", period, date.fromisoformat(start), date.fromisoformat(end), None)


def test_month_period_starts_cover_the_window():
    starts = expected_period_starts(timeline("month", "2024-01-01", "2024-12-31"))
    assert len(starts) == 12
    assert starts[0] == date(2024, 1, 1)
    assert starts[-1] == date(2024, 12, 1)


def test_month_period_starts_snap_to_the_containing_month():
    starts = expected_period_starts(timeline("month", "2024-01-15", "2024-03-10"))
    assert starts == [date(2024, 1, 1), date(2024, 2, 1), date(2024, 3, 1)]


def test_week_period_starts_align_to_sunday_start():
    # CDSE labels a week by the Sunday that opens it; the week holding 2024-01-03 starts 2023-12-31.
    starts = expected_period_starts(timeline("week", "2024-01-03", "2024-01-16"))
    assert starts == [date(2023, 12, 31), date(2024, 1, 7), date(2024, 1, 14)]


def test_week_period_starts_match_observed_cdse_axis():
    # Axis copied from a CDSE S2 weekly run filtered to 2016-01-01 .. 2025-12-31.
    starts = expected_period_starts(timeline("week", "2016-01-01", "2025-12-31"))
    assert len(starts) == 523
    assert starts[0] == date(2015, 12, 27)
    assert starts[-1] == date(2025, 12, 28)


def test_dekad_period_starts_use_days_1_11_21():
    starts = expected_period_starts(timeline("dekad", "2024-01-05", "2024-01-25"))
    assert starts == [date(2024, 1, 1), date(2024, 1, 11), date(2024, 1, 21)]


def test_year_period_starts():
    starts = expected_period_starts(timeline("year", "2024-03-01", "2026-02-01"))
    assert starts == [date(2024, 1, 1), date(2025, 1, 1), date(2026, 1, 1)]


def test_period_without_calendar_rule_is_not_checked():
    assert expected_period_starts(timeline("season", "2024-01-01", "2024-12-31")) is None
