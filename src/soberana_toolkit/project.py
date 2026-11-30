"""Project manifest. One grid, one timeline, and the datasets that belong to the project.

The manifest is the only place a project states which grid and timeline its products share. Every
listed dataset must name the same grid and timeline, so all outputs are aligned in space and time.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

REQUIRED = {"name", "grid", "timeline", "datasets"}
DEFAULT_PATH = Path("config/project.yaml")


@dataclass(frozen=True)
class Project:
    name: str
    grid: str
    timeline: str
    datasets: tuple[str, ...]
    path: Path


def load_project(path: str | Path = DEFAULT_PATH) -> Project:
    """Read a project manifest and validate its shape."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"project manifest not found: {path}")
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise TypeError(f"{path}: expected a YAML mapping")
    missing = REQUIRED - data.keys()
    if missing:
        raise ValueError(f"{path}: missing keys {sorted(missing)}")
    for key in ("name", "grid", "timeline"):
        value = data[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{path}: '{key}' must be a non-empty string")
    datasets = data["datasets"]
    if not isinstance(datasets, list) or not datasets:
        raise ValueError(f"{path}: 'datasets' must be a non-empty list")
    names = []
    for name in datasets:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{path}: every entry in 'datasets' must be a non-empty string")
        names.append(name)
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"{path}: duplicate datasets {duplicates}")
    return Project(
        name=data["name"],
        grid=data["grid"],
        timeline=data["timeline"],
        datasets=tuple(names),
        path=path,
    )


def find_manifest(start: str | Path = ".") -> Path | None:
    """Locate ``config/project.yaml`` at or above ``start``."""
    start = Path(start).resolve()
    for directory in (start, *start.parents):
        candidate = directory / "config" / "project.yaml"
        if candidate.is_file():
            return candidate
    return None
