import re
from datetime import date

import pytest

from soberana_toolkit.timeline import PERIODS, load_timeline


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
