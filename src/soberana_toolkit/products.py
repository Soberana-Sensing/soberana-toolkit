"""Grid checks and provenance-writing helpers for derived NetCDF products."""

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import rioxarray  # noqa: F401
import xarray as xr

from soberana_toolkit.grid import Grid


def check_grid(data: xr.DataArray, grid: Grid, source_label: str) -> None:
    """Raise unless ``data`` sits on the named grid CRS and pixel resolution."""
    crs = data.rio.crs
    if crs is None:
        raise ValueError(f"{source_label}: no CRS")
    if crs.to_string() != grid.crs_label:
        raise ValueError(f"input CRS {crs.to_string()} does not match grid {grid.crs_label}")
    for axis in ("x", "y"):
        if axis not in data.coords:
            raise ValueError(f"{source_label}: missing {axis!r} coordinate")
        values = np.asarray(data[axis].values, dtype=float)
        if values.size > 1 and not np.allclose(np.abs(np.diff(values)), grid.resolution):
            raise ValueError(f"input pixel size does not match {grid.name} ({grid.resolution:g} m)")


def write_product(
    dataset: xr.Dataset,
    output: Path,
    metadata: Mapping | None = None,
    *,
    encoding: dict | None = None,
) -> Path:
    """Write a NetCDF product and, when given, its ``run_metadata.json`` beside it."""
    output.parent.mkdir(parents=True, exist_ok=True)
    if encoding is None:
        dataset.to_netcdf(output)
    else:
        dataset.to_netcdf(output, encoding=encoding)
    if metadata is not None:
        (output.parent / "run_metadata.json").write_text(
            json.dumps(dict(metadata), indent=2, ensure_ascii=False) + "\n"
        )
    return output
