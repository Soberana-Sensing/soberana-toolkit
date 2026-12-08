"""Named grids. One CRS, one pixel size, one policy, loaded from ``config/grids/``.

A grid is the only place a CRS or a resolution may be set. Datatype configs name a grid and
inherit the rest, so there is nothing to contradict.
"""

from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from pyproj import CRS, Transformer

ALIGN = {"upper-left", "upper-right", "lower-left", "lower-right"}
POLICIES = {"native_or_grid"}
REQUIRED = {"name", "crs", "resolution", "resolution_policy", "align"}


def grids_dir() -> Path:
    """Directory holding grid definitions. Override with SOBERANA_TOOLKIT_GRIDS."""
    return Path(os.environ.get("SOBERANA_TOOLKIT_GRIDS", "config/grids"))


def parse_crs(crs) -> int | str:
    """EPSG:<code> becomes an int the backend accepts. Anything else passes through as WKT."""
    if not crs:
        raise ValueError("grid.crs is required")
    if isinstance(crs, int):
        return crs
    if isinstance(crs, str) and crs.upper().startswith("EPSG:"):
        code = crs.split(":", 1)[1]
        if not code.isdigit():
            raise ValueError(f"grid.crs '{crs}' is not a valid EPSG code")
        return int(code)
    return crs


@dataclass(frozen=True)
class Grid:
    name: str
    crs: int | str
    resolution: float
    policy: str
    align: str
    path: Path

    @property
    def crs_label(self) -> str:
        return f"EPSG:{self.crs}" if isinstance(self.crs, int) else str(self.crs)

    def expected_pixel_size(self, native_resolution: float | None = None) -> float:
        """Pixel size a product on this grid must have, given its native resolution."""
        if native_resolution is None:
            return self.resolution
        if self.policy == "native_or_grid":
            return max(self.resolution, float(native_resolution))
        return self.resolution

    def sha256(self) -> str:
        return hashlib.sha256(self.path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class RasterLattice:
    """Coordinates and CRS of an existing 2D raster grid."""

    x_name: str
    y_name: str
    x: np.ndarray
    y: np.ndarray
    crs: CRS


def _raster_axes(data):
    x_name = next(
        (
            name for name in ("x", "lon", "longitude")
            if name in data.dims and name in data.coords and data[name].ndim == 1
        ),
        None,
    )
    y_name = next(
        (
            name for name in ("y", "lat", "latitude")
            if name in data.dims and name in data.coords and data[name].ndim == 1
        ),
        None,
    )
    if x_name is None or y_name is None or set(data.dims) != {x_name, y_name}:
        return None
    return x_name, y_name


def load_raster_lattice(path: str | Path, variable: str | None = None) -> RasterLattice:
    """Read an existing NetCDF raster's exact spatial axes for aligned output."""
    import rioxarray  # noqa: F401
    import xarray as xr

    path = Path(path)
    with xr.open_dataset(path, decode_coords="all") as dataset:
        candidates = [
            name for name, data in dataset.data_vars.items()
            if data.ndim == 2 and _raster_axes(data) is not None
        ]
        if variable is None:
            if len(candidates) != 1:
                raise ValueError(f"{path}: specify variable; found spatial variables {candidates}")
            variable = candidates[0]
        if variable not in candidates:
            raise ValueError(f"{path}: {variable!r} is not a 2D spatial variable")
        data = dataset[variable]
        x_name, y_name = _raster_axes(data)
        crs = data.rio.crs
        if crs is None:
            raise ValueError(f"{path}: {variable!r} has no CRS")
        x, y = (
            np.asarray(data[name].values, dtype=float).copy()
            for name in (x_name, y_name)
        )

    for name, values in ((x_name, x), (y_name, y)):
        steps = np.diff(values)
        if not steps.size or not np.isfinite(steps).all():
            raise ValueError(f"{path}: {name} needs at least two finite coordinates")
        if not (np.all(steps > 0) or np.all(steps < 0)):
            raise ValueError(f"{path}: {name} coordinates are not monotonic")
        if not np.allclose(np.abs(steps), abs(float(steps[0])), rtol=0, atol=1e-8):
            raise ValueError(f"{path}: {name} coordinates are not regularly spaced")
    return RasterLattice(x_name, y_name, x, y, CRS.from_user_input(crs))


def load_grid(name: str | Path, directory: str | Path | None = None) -> Grid:
    path = Path(name)
    if path.suffix not in {".yaml", ".yml"}:
        path = Path(directory or grids_dir()) / f"{name}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"grid definition not found: {path}")
    data = yaml.safe_load(path.read_text()) or {}
    missing = REQUIRED - data.keys()
    if missing:
        raise ValueError(f"{path}: missing keys {sorted(missing)}")
    if data["resolution_policy"] not in POLICIES:
        raise ValueError(f"{path}: resolution_policy '{data['resolution_policy']}' not in {sorted(POLICIES)}")
    if data["align"] not in ALIGN:
        raise ValueError(f"{path}: align '{data['align']}' not in {sorted(ALIGN)}")
    resolution = float(data["resolution"])
    if resolution <= 0:
        raise ValueError(f"{path}: resolution must be positive, got {resolution}")
    return Grid(
        name=str(data["name"]),
        crs=parse_crs(data["crs"]),
        resolution=resolution,
        policy=str(data["resolution_policy"]),
        align=str(data["align"]),
        path=path,
    )


def geojson_bbox(gj: dict) -> tuple[float, float, float, float]:
    """(west, south, east, north) of any GeoJSON object, in EPSG:4326."""
    pts: list[tuple[float, float]] = []

    def walk(o):
        if isinstance(o, (list, tuple)):
            if len(o) >= 2 and all(isinstance(v, (int, float)) for v in o[:2]):
                pts.append((float(o[0]), float(o[1])))
            else:
                for v in o:
                    walk(v)

    def geoms(g):
        t = g.get("type")
        if t == "FeatureCollection":
            for f in g["features"]:
                geoms(f)
        elif t == "Feature":
            geoms(g["geometry"])
        elif t == "GeometryCollection":
            for sub in g["geometries"]:
                geoms(sub)
        else:
            walk(g["coordinates"])

    geoms(gj)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def snap_extent(bbox: tuple[float, float, float, float], grid: Grid) -> dict:
    """Grid-CRS extent of an EPSG:4326 bbox, snapped outward to whole grid pixels.

    Loading every product with this extent pins its pixel lattice to the grid. Without it the
    backend anchors each output to its own source footprint and products drift by part of a pixel.
    """
    transformer = Transformer.from_crs("EPSG:4326", grid.crs_label, always_xy=True)
    x0, y0, x1, y1 = transformer.transform_bounds(*bbox)
    r = grid.resolution
    return {
        "west": math.floor(x0 / r) * r,
        "south": math.floor(y0 / r) * r,
        "east": math.ceil(x1 / r) * r,
        "north": math.ceil(y1 / r) * r,
        "crs": grid.crs_label,
    }


def snap_to_lattice(ds, resolution: float):
    """Reindex a projected dataset onto the lattice of multiples of ``resolution``.

    Pixel centres land on (k + 1/2) * resolution. Backend outputs are anchored to their own
    footprint, so products can sit a fraction of a pixel apart. Nearest matching moves each
    centre by at most half a pixel and makes the lattice identical across products.
    """
    r = resolution
    x_lo, x_hi = float(ds.x.min()), float(ds.x.max())
    y_lo, y_hi = float(ds.y.min()), float(ds.y.max())
    xs = (np.arange(math.ceil(x_lo / r - 0.5), math.floor(x_hi / r - 0.5) + 1) + 0.5) * r
    ys = (np.arange(math.ceil(y_lo / r - 0.5), math.floor(y_hi / r - 0.5) + 1) + 0.5) * r
    return ds.reindex(x=xs, y=ys, method="nearest")
