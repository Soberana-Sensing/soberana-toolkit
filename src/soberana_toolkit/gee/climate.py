"""Daily and monthly climate series from Earth Engine, for a project AOI.

CHIRPS and ERA5-Land differ in cadence and in what their bands mean, so the config states, per
variable, how a day is formed and how a month is formed. Rainfall and other accumulations use
``sum``; state variables use ``mean``. The same extractor writes:

* one monthly raster per variable, reprojected to the named project grid;
* one daily AOI table and one monthly AOI table per source, for time-series work and models.

Run from the project root:

    python -m soberana_toolkit.gee.climate --config cfg.yaml

Configs follow examples/config/datasets/chirps_monthly.yaml and
examples/config/datasets/era5_land_monthly.yaml. Needs the ``gee`` extra, an Earth Engine login
and EE_PROJECT in the environment; see docs/earth-engine.md.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import rioxarray  # noqa: F401
import xarray as xr
import yaml

from soberana_toolkit.gee.dynamic_world import lattice, month_starts, next_month, pixel_centres
from soberana_toolkit.grid import Grid, geojson_bbox, load_grid, snap_extent
from soberana_toolkit.openeo.s2_l2a_processing import get_aoi

CADENCES = {"daily", "hourly"}
REDUCERS = {"sum", "mean"}
METERS_PER_DEGREE = 111_320.0


@dataclass(frozen=True)
class ClimateVariable:
    name: str
    band: str
    daily_reducer: str
    monthly_reducer: str
    scale: float
    offset: float
    units: str
    description: str


def _env_value(value: str, key: str) -> str:
    """Expand ${VAR} from the environment so ids and secrets stay out of config files."""
    expanded = os.path.expandvars(value)
    if "${" in expanded or not expanded:
        name = value.strip("${}") if value.startswith("${") else value
        raise KeyError(f"{key}: environment variable {name} is not set; see docs/earth-engine.md")
    return expanded


def _reducer(value, field: str, path: Path) -> str:
    if value not in REDUCERS:
        raise ValueError(f"{path}: {field} must be one of {sorted(REDUCERS)}, got {value!r}")
    return value


def load_config(path: str | Path) -> dict:
    path = Path(path)
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise TypeError(f"{path}: expected a YAML mapping")
    source = data.get("source") or {}
    for key in ("collection", "cadence", "time_start", "time_end", "ee_project", "variables"):
        if key not in source:
            raise KeyError(f"{path}: source.{key} is required")
    for key in ("grid", "aoi"):
        if key not in data:
            raise KeyError(f"{path}: {key} is required")
    cadence = source["cadence"]
    if cadence not in CADENCES:
        raise ValueError(f"{path}: source.cadence must be one of {sorted(CADENCES)}")
    if not isinstance(source["variables"], dict) or not source["variables"]:
        raise ValueError(f"{path}: source.variables must be a non-empty mapping")

    variables: dict[str, ClimateVariable] = {}
    for name, spec in source["variables"].items():
        if not isinstance(spec, dict):
            raise TypeError(f"{path}: variable {name!r} must be a mapping")
        band = spec.get("band", name)
        if not isinstance(band, str) or not band:
            raise ValueError(f"{path}: variable {name!r} needs a non-empty band")
        daily = spec.get("daily_reducer")
        if cadence == "daily":
            daily = "mean"  # a daily source already carries one value per day
        else:
            daily = _reducer(daily, f"variable {name!r} daily_reducer", path)
        monthly = _reducer(spec.get("monthly_reducer"), f"variable {name!r} monthly_reducer", path)
        variables[name] = ClimateVariable(
            name=name,
            band=band,
            daily_reducer=daily,
            monthly_reducer=monthly,
            scale=float(spec.get("scale", 1.0)),
            offset=float(spec.get("offset", 0.0)),
            units=str(spec.get("units", "")),
            description=str(spec.get("description", "")),
        )

    output = data.get("output") or {}
    output_dir = output.get("dir")
    if not isinstance(output_dir, str) or not output_dir:
        raise KeyError(f"{path}: output.dir is required")
    resampling = str((data.get("processing") or {}).get("resampling", "bilinear"))
    if resampling not in {"near", "bilinear", "bicubic"}:
        raise ValueError(f"{path}: processing.resampling must be near, bilinear, or bicubic")
    native = source.get("native_resolution")
    if native is not None:
        try:
            native = float(native)
        except (TypeError, ValueError):
            raise ValueError(f"{path}: source.native_resolution must be numeric") from None
        if not np.isfinite(native) or native <= 0:
            raise ValueError(f"{path}: source.native_resolution must be positive")
    visualization_only = bool(output.get("visualization_only", False))
    return {
        "name": str(data.get("name", path.stem)),
        "grid": str(data["grid"]),
        "aoi": data["aoi"],
        "collection": str(source["collection"]),
        "cadence": cadence,
        "time_start": str(source["time_start"]),
        "time_end": str(source["time_end"]),
        "ee_project": _env_value(str(source["ee_project"]), "source.ee_project"),
        "provider": source.get("provider"),
        "citation": source.get("citation"),
        "variables": variables,
        "output_dir": output_dir,
        "raster": bool(output.get("raster", True)),
        "aoi_daily": str(output.get("aoi_daily", "aoi_daily.nc")),
        "aoi_monthly": str(output.get("aoi_monthly", "aoi_monthly.nc")),
        "aoi_scale_m": output.get("aoi_scale_m"),
        "resampling": resampling,
        "native_resolution": native,
        "visualization_only": visualization_only,
    }


def day_starts(start: str, end: str) -> list[date]:
    first = date.fromisoformat(str(start))
    last = date.fromisoformat(str(end))
    if last < first:
        raise ValueError(f"end {last} is before start {first}")
    return [first + timedelta(days=i) for i in range((last - first).days + 1)]


def _variable_attrs(variable: ClimateVariable) -> dict:
    return {
        "long_name": variable.name.replace("_", " "),
        "units": variable.units,
        "description": variable.description,
        "monthly_reducer": variable.monthly_reducer,
    }


def _reduced_image(ee, collection, variables: dict[str, ClimateVariable], reducer_field: str):
    """Reduce an image collection, then convert each band to its requested output variable."""
    groups: dict[str, list[ClimateVariable]] = {}
    for variable in variables.values():
        groups.setdefault(getattr(variable, reducer_field), []).append(variable)
    parts = []
    for reducer, group in groups.items():
        bands = [variable.band for variable in group]
        selected = collection.select(bands)
        reduced = selected.sum() if reducer == "sum" else selected.mean()
        for variable in group:
            part = reduced.select(variable.band)
            if variable.scale != 1.0:
                part = part.multiply(variable.scale)
            if variable.offset:
                part = part.add(variable.offset)
            parts.append(part.rename(variable.name))
    return ee.Image.cat(parts)


def _month_image(ee, cfg: dict, month: date):
    collection = ee.ImageCollection(cfg["collection"]).filterDate(
        month.isoformat(), next_month(month).isoformat()
    )
    image = _reduced_image(ee, collection, cfg["variables"], "monthly_reducer")
    if cfg["resampling"] != "near":
        image = image.resample(cfg["resampling"])
    return image, collection.size()


def _empty_image(ee, variables: dict[str, ClimateVariable]):
    """A fully masked image with the output band names, for days with no source image."""
    names = list(variables)
    return ee.Image.constant([0.0] * len(names)).rename(names).updateMask(ee.Image(0))


def _number(value) -> float:
    return np.nan if value is None else float(value)


def fetch_daily_aoi(ee, cfg: dict, geometry, grid: Grid) -> xr.Dataset:
    """Daily AOI means for every variable, fetched one year per Earth Engine request."""
    start = date.fromisoformat(cfg["time_start"])
    end = date.fromisoformat(cfg["time_end"])
    variables = cfg["variables"]
    names = list(variables)
    scale = float(cfg.get("aoi_scale_m") or grid.resolution * METERS_PER_DEGREE)
    dates: list[date] = []
    columns: dict[str, list[float]] = {name: [] for name in names}

    for year in range(start.year, end.year + 1):
        first = max(start, date(year, 1, 1))
        last = min(end, date(year, 12, 31))
        days = ee.List(
            [
                (first + timedelta(days=offset)).isoformat()
                for offset in range((last - first).days + 1)
            ]
        )

        def feature(day):
            day = ee.Date(day)
            collection = ee.ImageCollection(cfg["collection"]).filterDate(
                day, day.advance(1, "day")
            )
            image = _reduced_image(ee, collection, variables, "daily_reducer")
            image = ee.Image(
                ee.Algorithms.If(collection.size().gt(0), image, _empty_image(ee, variables))
            )
            stats = image.reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=geometry,
                scale=scale,
                maxPixels=1_000_000_000,
                bestEffort=True,
            )
            return ee.Feature(None, stats).set("date", day.format("YYYY-MM-dd"))

        info = ee.FeatureCollection(days.map(feature)).getInfo()
        for item in info.get("features", []):
            properties = item["properties"]
            dates.append(date.fromisoformat(properties["date"]))
            for name in names:
                columns[name].append(_number(properties.get(name)))

    t = np.array([np.datetime64(day.isoformat(), "ns") for day in dates])
    data = {
        name: (("t",), np.asarray(columns[name], dtype=float), _variable_attrs(variable))
        for name, variable in variables.items()
    }
    return xr.Dataset(data, coords={"t": t})


def monthly_aoi(daily: xr.Dataset, variables: dict[str, ClimateVariable]) -> xr.Dataset:
    """Monthly sums or means from the daily AOI table.

    A monthly sum is NaN when any day in the month is missing: a partial accumulation reported
    as a total would understate rainfall. Means skip missing days.
    """
    start = date.fromisoformat(str(daily.t.values[0])[:10])
    end = date.fromisoformat(str(daily.t.values[-1])[:10])
    months = month_starts(start.isoformat(), end.isoformat())
    times = daily.t.values
    data = {}
    for name, variable in variables.items():
        values = []
        for month in months:
            lower = np.datetime64(month.isoformat(), "ns")
            upper = np.datetime64(next_month(month).isoformat(), "ns")
            chunk = daily[name].values[(times >= lower) & (times < upper)]
            finite = np.isfinite(chunk)
            if chunk.size == 0 or not finite.any():
                values.append(np.nan)
            elif variable.monthly_reducer == "sum":
                values.append(float(np.nansum(chunk)) if finite.all() else np.nan)
            else:
                values.append(float(np.nanmean(chunk)))
        attrs = _variable_attrs(variable)
        attrs["monthly_reducer"] = variable.monthly_reducer
        data[name] = (
            ("t",),
            np.asarray(values, dtype=float),
            attrs,
        )
    t = np.array([np.datetime64(month.isoformat(), "ns") for month in months])
    return xr.Dataset(data, coords={"t": t})


def fetch_month(
    ee, image, grid_info: dict, variables: dict[str, ClimateVariable], crs: str
) -> dict:
    request = {
        "expression": image,
        "fileFormat": "NUMPY_NDARRAY",
        "grid": {
            "dimensions": {"width": grid_info["width"], "height": grid_info["height"]},
            "affineTransform": {
                "scaleX": grid_info["scale"],
                "shearX": 0,
                "translateX": grid_info["translate_x"],
                "shearY": 0,
                "scaleY": -grid_info["scale"],
                "translateY": grid_info["translate_y"],
            },
            "crsCode": crs,
        },
    }
    array = ee.data.computePixels(request)
    return {name: np.asarray(array[name], dtype=float)[::-1] for name in variables}


def assemble_rasters(
    months: list[date],
    frames: list[dict],
    variables: dict[str, ClimateVariable],
    x: np.ndarray,
    y: np.ndarray,
    crs: str = "EPSG:4326",
) -> xr.Dataset:
    t = np.array([np.datetime64(month.isoformat(), "ns") for month in months])
    data = {}
    for name, variable in variables.items():
        stack = np.stack([frame[name] for frame in frames])
        data[name] = (("t", "y", "x"), stack, _variable_attrs(variable))
    ds = xr.Dataset(data, coords={"t": t, "y": y, "x": x})
    return ds.rio.write_crs(crs, grid_mapping_name="crs")


def _write_metadata(cfg: dict, out_dir: Path, grid: Grid, months: list[date], paths: list[Path],
                    usage: str = "analysis"):
    reducers = {variable.monthly_reducer for variable in cfg["variables"].values()}
    temporal = {"period": "month"}
    if len(reducers) == 1:
        temporal["reducer"] = next(iter(reducers))
    meta = {
        "name": cfg["name"],
        "collection": cfg["collection"],
        "provider": cfg["provider"],
        "citation": cfg["citation"],
        "grid": grid.name,
        "crs": grid.crs_label,
        "resolution": grid.resolution,
        "extent": dict(zip(
            ("west", "south", "east", "north"), grid.extent
        )) if grid.extent is not None else None,
        "resampling": cfg.get("resampling", "near"),
        "native_resolution": cfg.get("native_resolution"),
        "usage": usage,
        "time_start": months[0].isoformat(),
        "time_end": months[-1].isoformat(),
        "aoi_geojson": cfg["aoi"].get("geojson") if isinstance(cfg["aoi"], dict) else None,
        "cadence": cfg["cadence"],
        "temporal": temporal,
        "variables": {
            name: {
                "band": variable.band,
                "units": variable.units,
                "daily_reducer": variable.daily_reducer,
                "monthly_reducer": variable.monthly_reducer,
            }
            for name, variable in cfg["variables"].items()
        },
        "outputs": [str(path) for path in paths],
        "generated": datetime.now().isoformat(timespec="seconds"),
    }
    path = out_dir / "run_metadata.json"
    path.write_text(json.dumps(meta, indent=2) + "\n")
    return path


def check_upsampling(
    grid: Grid, native_resolution: float | None, visualization_only: bool, name: str
) -> str:
    """Return the product's usage, refusing to upsample a coarse source into analysis output."""
    upsampled = native_resolution is not None and grid.resolution < float(native_resolution)
    if upsampled and not visualization_only:
        raise ValueError(
            f"{name}: grid resolution {grid.resolution:g} is finer than source native "
            f"{native_resolution:g}; upsampled rasters are visualization-only. Set "
            "output.visualization_only: true or use the source-native grid."
        )
    return "visualization_only" if upsampled else "analysis"


def build(cfg: dict, ee, config_dir: Path = Path("config/grids")) -> dict[str, Path]:
    grid = load_grid(cfg["grid"], directory=config_dir)
    native = cfg.get("native_resolution")
    usage = check_upsampling(grid, native, bool(cfg.get("visualization_only")), cfg["name"])
    geojson = get_aoi(cfg["aoi"])
    geometry = (
        ee.FeatureCollection(geojson).geometry()
        if geojson.get("type") == "FeatureCollection"
        else ee.Geometry(geojson.get("geometry", geojson))
    )
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    start = date.fromisoformat(cfg["time_start"])
    end = date.fromisoformat(cfg["time_end"])
    months = month_starts(start.isoformat(), end.isoformat())
    written: dict[str, Path] = {}

    daily = fetch_daily_aoi(ee, cfg, geometry, grid)
    daily_path = out_dir / cfg["aoi_daily"]
    daily_path.parent.mkdir(parents=True, exist_ok=True)
    daily.assign_attrs(
        source=cfg["collection"],
        time_coverage=f"{daily.t.values[0]} to {daily.t.values[-1]} (daily)",
    ).to_netcdf(daily_path)
    written["aoi_daily"] = daily_path

    monthly = monthly_aoi(daily, cfg["variables"])
    monthly_path = out_dir / cfg["aoi_monthly"]
    monthly_path.parent.mkdir(parents=True, exist_ok=True)
    monthly.assign_attrs(
        source=cfg["collection"],
        time_coverage=f"{monthly.t.values[0]} to {monthly.t.values[-1]} (monthly)",
    ).to_netcdf(monthly_path)
    written["aoi_monthly"] = monthly_path

    if cfg["raster"]:
        extent = snap_extent(geojson_bbox(geojson), grid)
        info = lattice(extent, grid.resolution)
        x, y = pixel_centres(info, extent, grid.resolution)
        frames = []
        for month in months:
            image, size = _month_image(ee, cfg, month)
            if size.getInfo() == 0:
                empty = {
                    name: np.full((info["height"], info["width"]), np.nan)
                    for name in cfg["variables"]
                }
                frames.append(empty)
            else:
                frames.append(fetch_month(ee, image, info, cfg["variables"], grid.crs_label))
        rasters = assemble_rasters(months, frames, cfg["variables"], x, y, grid.crs_label)
        for name in cfg["variables"]:
            path = out_dir / f"{name}.nc"
            attrs = {
                "source": cfg["collection"],
                "time_coverage": f"{months[0].isoformat()} to {months[-1].isoformat()} (monthly)",
                "usage": usage,
            }
            if native is not None:
                attrs["native_resolution"] = float(native)
            rasters[[name]].assign_attrs(**attrs).to_netcdf(path)
            written[name] = path

    metadata = _write_metadata(cfg, out_dir, grid, months, list(written.values()), usage)
    written["metadata"] = metadata
    return written


def _earth_engine():
    """Import Earth Engine, rejecting the unrelated PyPI package that also owns the name ``ee``."""
    import ee

    if not hasattr(ee, "Initialize"):
        raise RuntimeError(
            f"{ee.__file__} is the PyPI package 'ee', not Earth Engine. "
            "Install the extra: pip install 'soberana-toolkit[gee]'"
        )
    return ee


def main(argv: list[str] | None = None) -> None:
    ee = _earth_engine()

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    try:
        ee.Initialize(project=cfg["ee_project"])
    except ee.EEException:
        ee.Authenticate()
        ee.Initialize(project=cfg["ee_project"])
    for name, path in build(cfg, ee).items():
        print(f"wrote {name} to {path}")


if __name__ == "__main__":
    main()
