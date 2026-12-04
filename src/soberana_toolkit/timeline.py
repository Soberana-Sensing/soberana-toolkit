"""Named timelines. One period and one window, loaded from ``config/timelines/``.

A timeline is the only place a temporal period is set. Dataset configs name a timeline and must
use its period, so every product in a project shares the same time steps.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import yaml

# openEO aggregate_temporal_period names
PERIODS = {"hour", "day", "week", "dekad", "month", "season", "tropical-season", "year",
           "decade", "decade-ad"}
REQUIRED = {"name", "period", "start", "end"}


def timelines_dir() -> Path:
    """Directory holding timeline definitions. Override with SOBERANA_TOOLKIT_TIMELINES."""
    return Path(os.environ.get("SOBERANA_TOOLKIT_TIMELINES", "config/timelines"))


@dataclass(frozen=True)
class Timeline:
    name: str
    period: str
    start: date
    end: date  # inclusive
    path: Path

    def sha256(self) -> str:
        return hashlib.sha256(self.path.read_bytes()).hexdigest()


def load_timeline(name: str | Path, directory: str | Path | None = None) -> Timeline:
    path = Path(name)
    if path.suffix not in {".yaml", ".yml"}:
        path = Path(directory or timelines_dir()) / f"{name}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"timeline definition not found: {path}")
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise TypeError(f"{path}: expected a YAML mapping")
    missing = REQUIRED - data.keys()
    if missing:
        raise ValueError(f"{path}: missing keys {sorted(missing)}")
    if data["period"] not in PERIODS:
        raise ValueError(f"{path}: period '{data['period']}' not in {sorted(PERIODS)}")
    start, end = date.fromisoformat(str(data["start"])), date.fromisoformat(str(data["end"]))
    if end < start:
        raise ValueError(f"{path}: end {end} is before start {start}")
    return Timeline(
        name=str(data["name"]),
        period=str(data["period"]),
        start=start,
        end=end,
        path=path,
    )


# Period starts that openEO's aggregate_temporal_period labels with. Other periods
# (hour, season, decade, ...) have no fixed calendar rule here and are not checked.
CHECKED_PERIODS = {"day", "week", "dekad", "month", "year"}


def expected_period_starts(timeline: Timeline) -> list[date] | None:
    """Start date of every period the timeline covers, or None when the period is not checked.

    The first period is the one that contains ``start``; every period starts on or before ``end``.
    """
    if timeline.period not in CHECKED_PERIODS:
        return None
    start, end = timeline.start, timeline.end
    if timeline.period == "day":
        return [start + timedelta(days=i) for i in range((end - start).days + 1)]
    if timeline.period == "week":
        # CDSE labels each week by its Sunday start, not by the ISO Monday: the week holding
        # 2016-01-01 comes back as 2015-12-27 (observed 2026-12-03 in a weekly S2 product).
        first = start - timedelta(days=(start.weekday() + 1) % 7)
        return [first + timedelta(weeks=i) for i in range(((end - first).days // 7) + 1)]
    if timeline.period == "year":
        return [date(y, 1, 1) for y in range(start.year, end.year + 1)]
    if timeline.period == "month":
        starts = (date(y, m, 1) for y in range(start.year, end.year + 1) for m in range(1, 13))
        return [d for d in starts if start.replace(day=1) <= d <= end]
    starts = [date(y, m, day)  # dekad: days 1, 11 and 21
              for y in range(start.year, end.year + 1)
              for m in range(1, 13)
              for day in (1, 11, 21)]
    first = max(d for d in starts if d <= start)
    return [d for d in starts if first <= d <= end]
