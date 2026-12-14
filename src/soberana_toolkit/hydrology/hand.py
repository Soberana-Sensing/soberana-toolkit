"""Build a HAND raster from a static elevation NetCDF on a projected metre grid."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rioxarray  # noqa: F401
import xarray as xr
from pyproj import CRS

from soberana_toolkit.grid import load_grid, load_raster_lattice

_METER_UNITS = {"m", "meter", "meters", "metre", "metres"}
_X_DIMS = ("x", "lon", "longitude")
_Y_DIMS = ("y", "lat", "latitude")
_HAND_NODATA = -9999.0


def _spatial_dims(data: xr.DataArray) -> tuple[str, str]:
    x_name = next(
        (name for name in _X_DIMS if name in data.dims and name in data.coords and data[name].ndim == 1),
        None,
    )
    y_name = next(
        (name for name in _Y_DIMS if name in data.dims and name in data.coords and data[name].ndim == 1),
        None,
    )
    if x_name is None or y_name is None or set(data.dims) != {x_name, y_name}:
        raise ValueError("elevation must be a 2D raster with 1D x/y coordinates")
    return x_name, y_name


def _validate_elevation(
    elevation: xr.DataArray, elevation_units: str | None
) -> tuple[xr.DataArray, str, str, CRS, str]:
    x_name, y_name = _spatial_dims(elevation)
    data = elevation.rio.set_spatial_dims(x_dim=x_name, y_dim=y_name)
    crs_value = data.rio.crs
    if crs_value is None:
        raise ValueError("elevation has no CRS")
    crs = CRS.from_user_input(crs_value)
    if not crs.is_projected or any(
        axis.unit_name.lower() not in _METER_UNITS for axis in crs.axis_info[:2]
    ):
        raise ValueError("elevation must use a projected CRS with metre coordinates")

    declared_units = str(elevation.attrs.get("units", "")).strip().lower()
    units = (elevation_units or declared_units).strip().lower()
    if declared_units and declared_units not in _METER_UNITS:
        raise ValueError(f"elevation units must be metres, got {declared_units!r}")
    if units not in _METER_UNITS:
        raise ValueError("elevation units are missing; pass elevation_units='m'")

    for name in (x_name, y_name):
        steps = np.diff(np.asarray(data[name].values, dtype=float))
        if not steps.size or not np.isfinite(steps).all() or np.any(steps == 0):
            raise ValueError(f"{name} coordinates need at least two finite, distinct cells")
        if not np.allclose(steps, steps[0], rtol=0, atol=1e-8):
            raise ValueError(f"{name} coordinates must be regularly spaced")
    return data.transpose(y_name, x_name), x_name, y_name, crs, units


def _mask_unresolved_pits(hand, flow, channels, valid) -> tuple[np.ndarray, int]:
    """NaN cells whose downstream path ends at an interior pit that is not a channel.

    With ``max_fill_depth_m`` set, PyFlwDir leaves deep depressions as pits. Those pits
    are not drainage cells, so HAND would stop against them instead of against a
    channel. Their catchment has no defined height above drainage, so mask it.
    """
    idxs_ds = np.asarray(flow.idxs_ds)
    seq = np.asarray(flow.idxs_seq)
    terminal = np.arange(idxs_ds.size, dtype=np.int64)
    for index in seq:
        downstream = idxs_ds[index]
        if downstream != index:
            terminal[index] = terminal[downstream]

    pits = np.zeros(idxs_ds.size, dtype=bool)
    pits[seq] = idxs_ds[seq] == seq
    edge = np.zeros(valid.shape, dtype=bool)
    edge[0, :] = edge[-1, :] = True
    edge[:, 0] = edge[:, -1] = True
    dead_pit = pits & ~edge.ravel() & ~channels.ravel()
    dead_cells = valid.ravel() & dead_pit[terminal]
    if not dead_cells.any():
        return hand, 0
    return np.where(dead_cells.reshape(valid.shape), np.nan, hand), int(dead_cells.sum())


def compute_hand(
    elevation: xr.DataArray,
    stream_threshold_km2: float,
    *,
    elevation_units: str | None = None,
    max_fill_depth_m: float | None = None,
) -> xr.Dataset:
    """Return HAND, its thresholded channel mask, and conditioning diagnostics.

    Valid-data edges are treated as outlets. Supply a buffered DEM, not an AOI-clipped
    raster, or flow paths near its edge will be truncated.
    """
    if not np.isfinite(stream_threshold_km2) or stream_threshold_km2 <= 0:
        raise ValueError("stream_threshold_km2 must be a finite positive number")
    if max_fill_depth_m is not None and (
        not np.isfinite(max_fill_depth_m) or max_fill_depth_m <= 0
    ):
        raise ValueError("max_fill_depth_m must be a finite positive number or None")

    data, x_name, y_name, crs, _ = _validate_elevation(elevation, elevation_units)
    values = np.asarray(data.values, dtype=np.float64)
    valid = np.isfinite(values)
    if not valid.any():
        raise ValueError("elevation contains no finite cells")

    try:
        import pyflwdir
        from pyflwdir import dem as flow_dem
    except ImportError as error:
        raise RuntimeError(
            "HAND requires PyFlwDir; install soberana-toolkit[hydrology]"
        ) from error

    transform = data.rio.transform(recalc=True)
    filled, directions = flow_dem.fill_depressions(
        np.ascontiguousarray(values),
        nodata=np.nan,
        max_depth=-1.0 if max_fill_depth_m is None else float(max_fill_depth_m),
        outlets="edge",
    )
    flow = pyflwdir.from_array(
        directions,
        ftype="d8",
        mask=valid,
        transform=transform,
        latlon=False,
    )
    upstream_area = flow.upstream_area(unit="km2")
    channels = valid & np.isfinite(upstream_area) & (upstream_area >= stream_threshold_km2)
    if not channels.any():
        maximum = float(np.nanmax(upstream_area))
        raise ValueError(
            f"stream threshold {stream_threshold_km2:g} km2 exceeds maximum "
            f"upstream area {maximum:g} km2"
        )

    # Route on the filled surface, so the elevation differences match the D8 paths.
    # Using the raw DEM here produces negative HAND wherever a depression was filled.
    hand = flow.hand(drain=channels, elevtn=filled)
    hand = np.where(valid & (hand != _HAND_NODATA), hand, np.nan)
    unresolved_pit_cells = 0
    if max_fill_depth_m is not None:
        hand, unresolved_pit_cells = _mask_unresolved_pits(
            hand, flow, channels, valid
        )
    upstream_area = np.where(valid & np.isfinite(upstream_area), upstream_area, np.nan)
    channel_values = np.where(valid, channels.astype(np.float32), np.nan)
    conditioning_delta = np.where(valid, filled - values, np.nan)
    coords = {name: data[name] for name in (y_name, x_name)}
    result = xr.Dataset(
        {
            "HAND": ((y_name, x_name), hand.astype(np.float32), {
                "long_name": "height above nearest drainage",
                "units": "m",
                "description": (
                    "Elevation above the first channel cell reached along the D8 "
                    "downstream flow path, measured on the depression-filled surface."
                ),
            }),
            "channel_mask": ((y_name, x_name), channel_values, {
                "long_name": "flow-accumulation channel mask",
                "units": "1",
                "legend": "0=not channel;1=channel",
                "description": (
                    "Channel cells where upstream contributing area meets the configured "
                    "threshold."
                ),
            }),
            "upstream_area_km2": ((y_name, x_name), upstream_area.astype(np.float32), {
                "long_name": "upstream contributing area",
                "units": "km2",
            }),
            "conditioning_delta_m": ((y_name, x_name), conditioning_delta.astype(np.float32), {
                "long_name": "depression-filling elevation change",
                "units": "m",
                "description": "Depression-filled elevation minus the input elevation.",
            }),
        },
        coords=coords,
        attrs={
            "method": "D8 flow routing and HAND using PyFlwDir",
            "stream_threshold_km2": float(stream_threshold_km2),
            "max_fill_depth_m": (
                "unlimited" if max_fill_depth_m is None else float(max_fill_depth_m)
            ),
            "outlets": "valid-data edge cells",
            "unresolved_pit_cells": unresolved_pit_cells,
            "crs": crs.to_string(),
            "pyflwdir_version": pyflwdir.__version__,
        },
    )
    result = result.rio.set_spatial_dims(x_dim=x_name, y_dim=y_name)
    return result.rio.write_crs(crs, grid_mapping_name="crs")


def _geojson_crs(document: dict) -> CRS:
    """CRS declared by the GeoJSON ``crs`` member, else RFC 7946's WGS84."""
    member = document.get("crs")
    if member is None:
        return CRS.from_epsg(4326)
    name = member if isinstance(member, str) else (member.get("properties") or {}).get("name")
    if not name:
        raise ValueError("GeoJSON crs member has no name")
    return CRS.from_user_input(name)


def _geojson_geometries(path: Path) -> tuple[list[dict], CRS]:
    document = json.loads(path.read_text())
    kind = document.get("type")
    if kind == "FeatureCollection":
        geometries = [feature.get("geometry") for feature in document.get("features", [])]
    elif kind == "Feature":
        geometries = [document.get("geometry")]
    else:
        geometries = [document]
    geometries = [geometry for geometry in geometries if geometry]
    if not geometries:
        raise ValueError(f"{path}: no GeoJSON geometries found")
    return geometries, _geojson_crs(document)


def _clip_to_aoi(result: xr.Dataset, clip_aoi: Path, target_crs) -> xr.Dataset:
    """Mask cells outside a GeoJSON polygon, reprojecting the polygon to ``target_crs``."""
    from rasterio.warp import transform_geom

    target = CRS.from_user_input(target_crs)
    geometries, source = _geojson_geometries(clip_aoi)
    if not source.equals(target):
        geometries = [transform_geom(source, target, geometry) for geometry in geometries]
    return result.rio.clip(geometries, crs=target.to_string(), drop=False)


def _match_reference_grid(
    result: xr.Dataset,
    reference_grid: Path,
    reference_variable: str | None,
) -> xr.Dataset:
    reference = load_raster_lattice(reference_grid, reference_variable)
    if not CRS.from_user_input(result.rio.crs).equals(reference.crs):
        raise ValueError(f"{reference_grid}: CRS does not match the buffered DEM")

    x_name, y_name = _spatial_dims(result["HAND"])
    result = result.sortby(x_name).sortby(y_name)
    x_source = np.asarray(result[x_name].values, dtype=float)
    y_source = np.asarray(result[y_name].values, dtype=float)

    def indices(source: np.ndarray, target: np.ndarray, axis: str) -> np.ndarray:
        if source.size < 2 or target.size < 2:
            raise ValueError(f"{axis}: reference grid needs at least two cells")
        if not np.allclose(np.diff(source), np.diff(source)[0], rtol=0, atol=1e-6):
            raise ValueError(f"{axis}: buffered raster coordinates are irregular")
        if not np.allclose(np.diff(target), np.diff(target)[0], rtol=0, atol=1e-6):
            raise ValueError(f"{axis}: reference grid coordinates are irregular")
        if not np.isclose(abs(np.diff(source)[0]), abs(np.diff(target)[0]), rtol=0, atol=1e-6):
            raise ValueError(f"{axis}: reference grid resolution differs from buffered raster")
        found = np.searchsorted(source, target)
        if np.any(found >= source.size) or not np.allclose(
            source[np.minimum(found, source.size - 1)], target, rtol=0, atol=1e-6
        ):
            raise ValueError(
                f"buffered raster does not contain the reference grid's {axis} coordinates; "
                "expand its extent"
            )
        return found

    # Keep the reference axis order (a north-up raster has descending y) instead of
    # silently flipping it. searchsorted needs the ascending source, not a sorted query.
    return result.isel({
        x_name: indices(x_source, reference.x, "x"),
        y_name: indices(y_source, reference.y, "y"),
    })


def build_hand_netcdf(
    input_path: Path,
    variable: str,
    output_path: Path,
    stream_threshold_km2: float,
    *,
    elevation_units: str | None = None,
    max_fill_depth_m: float | None = None,
    clip_aoi: Path | None = None,
    reference_grid: Path | None = None,
    reference_variable: str | None = None,
    grid: str | Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Read one static NetCDF elevation variable and write the HAND product."""
    input_path, output_path = Path(input_path), Path(output_path)
    if input_path.resolve() == output_path.resolve():
        raise ValueError("input and output paths must differ")
    if output_path.exists() and not overwrite:
        raise FileExistsError(output_path)

    project_grid = load_grid(grid) if grid is not None else None
    with xr.open_dataset(input_path, decode_coords="all") as source:
        if variable not in source.data_vars:
            raise KeyError(f"{input_path}: no variable {variable!r}")
        elevation = source[variable].load()
    result = compute_hand(
        elevation,
        stream_threshold_km2,
        elevation_units=elevation_units,
        max_fill_depth_m=max_fill_depth_m,
    )
    if reference_grid is not None:
        reference_grid = Path(reference_grid)
        result = _match_reference_grid(result, reference_grid, reference_variable)
    elif clip_aoi is not None:
        raise ValueError("--reference-grid is required with --clip-aoi to preserve project pixels")
    if project_grid is not None:
        expected = CRS.from_user_input(project_grid.crs_label)
        actual = CRS.from_user_input(result.rio.crs)
        if not actual.equals(expected):
            raise ValueError(
                f"grid '{project_grid.name}' CRS {project_grid.crs_label} does not match "
                f"the routed raster CRS {actual.to_string()}"
            )
    if clip_aoi is not None:
        target_crs = project_grid.crs_label if project_grid is not None else result.rio.crs
        result = _clip_to_aoi(result, clip_aoi, target_crs)
    result.attrs.update({
        "source_file": str(input_path),
        "source_variable": variable,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })
    if reference_grid is not None:
        result.attrs["reference_grid"] = str(reference_grid)
        result.attrs["reference_variable"] = reference_variable or ""
    if project_grid is not None:
        result.attrs["grid"] = project_grid.name
        result.attrs["grid_crs"] = project_grid.crs_label
    if clip_aoi is not None:
        result.attrs["clip_aoi"] = str(clip_aoi)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_netcdf(output_path)
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", type=Path, help="Static elevation NetCDF")
    parser.add_argument("output", type=Path, help="Output HAND NetCDF; must not exist")
    parser.add_argument("--variable", required=True, help="Elevation variable in input")
    parser.add_argument(
        "--stream-threshold-km2",
        required=True,
        type=float,
        help="Minimum upstream area for a channel cell",
    )
    parser.add_argument(
        "--elevation-units",
        help="Required when the input variable has no units attribute; currently metres only",
    )
    parser.add_argument(
        "--max-fill-depth-m",
        type=float,
        help="Leave depressions at or deeper than this depth unfilled; default fills all",
    )
    parser.add_argument(
        "--clip-aoi",
        type=Path,
        help="GeoJSON polygon to mask after routing on the buffered DEM",
    )
    parser.add_argument(
        "--reference-grid",
        type=Path,
        help="NetCDF raster whose exact x/y coordinates define the output grid",
    )
    parser.add_argument(
        "--reference-variable",
        help="Spatial variable in --reference-grid; inferred only when it has one raster",
    )
    parser.add_argument(
        "--grid",
        help=(
            "Grid name from config/grids or a grid YAML path; its CRS is used to "
            "reproject --clip-aoi before masking"
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output file",
    )
    args = parser.parse_args(argv)
    output = build_hand_netcdf(
        args.input,
        args.variable,
        args.output,
        args.stream_threshold_km2,
        elevation_units=args.elevation_units,
        max_fill_depth_m=args.max_fill_depth_m,
        clip_aoi=args.clip_aoi,
        reference_grid=args.reference_grid,
        reference_variable=args.reference_variable,
        grid=args.grid,
        overwrite=args.overwrite,
    )
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
