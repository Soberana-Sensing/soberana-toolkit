"""Dynamic World class probabilities and valid-observation counts, monthly, on the project grid.

Each month is reduced in Earth Engine (mean of each class probability, count of scenes) and
read back with an explicit affine grid, so pixels land exactly on the project lattice.

Run from the project root:

    python -m soberana_toolkit.gee --config cfg.yaml

where cfg.yaml follows examples/config/datasets/dynamic_world.yaml. Needs an Earth Engine login
(earthengine authenticate, stored under ~/.config/earthengine) and EE_PROJECT set in the environment.
See docs/earth-engine.md.
"""

import argparse
import os
from datetime import date
from pathlib import Path

import numpy as np
import rioxarray  # noqa: F401
import xarray as xr
import yaml

from soberana_toolkit.grid import geojson_bbox, load_grid, snap_extent
from soberana_toolkit.openeo.s2_l2a_processing import get_aoi

DEFAULT_BANDS = ("water",)
ALL_PROBABILITY_BANDS = (
    "water", "trees", "grass", "flooded_vegetation", "crops",
    "shrub_and_scrub", "built", "bare", "snow_and_ice",
)
COUNT_OUT = "n_valid"
PREFIX = "dw_"


def _env_value(value: str, key: str) -> str:
    """Expand ${VAR} from the environment so ids and secrets stay out of config files."""
    expanded = os.path.expandvars(value)
    if "${" in expanded or not expanded:
        name = value.strip("${}") if value.startswith("${") else value
        raise KeyError(f"{key}: environment variable {name} is not set; see docs/earth-engine.md")
    return expanded


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text()) or {}
    src = cfg.get("source") or {}
    for key in ("collection", "time_start", "time_end", "ee_project"):
        if key not in src:
            raise KeyError(f"{path}: source.{key} is required")
    for key in ("grid", "aoi"):
        if key not in cfg:
            raise KeyError(f"{path}: {key} is required")
    output_dir = (cfg.get("output") or {}).get("dir")
    if not output_dir:
        raise KeyError(f"{path}: output.dir is required")
    bands = list(src.get("bands") or DEFAULT_BANDS)
    unknown = [band for band in bands if band not in ALL_PROBABILITY_BANDS]
    if unknown:
        raise ValueError(f"{path}: source.bands has unknown Dynamic World bands {unknown}")
    return {
        "collection": src["collection"],
        "bands": bands,
        "time_start": src["time_start"],
        "time_end": src["time_end"],
        "ee_project": _env_value(str(src["ee_project"]), "source.ee_project"),
        "grid": cfg["grid"],
        "aoi": cfg["aoi"],
        "output_dir": output_dir,
    }


def month_starts(start: str, end: str) -> list[date]:
    first = date.fromisoformat(str(start)).replace(day=1)
    last = date.fromisoformat(str(end)).replace(day=1)
    months = []
    current = first
    while current <= last:
        months.append(current)
        current = next_month(current)
    return months


def next_month(month: date) -> date:
    return date(month.year + month.month // 12, month.month % 12 + 1, 1)


def lattice(extent: dict, resolution: float) -> dict:
    """Affine grid for an extent already snapped to whole pixels, in grid CRS units."""
    width = round((extent["east"] - extent["west"]) / resolution)
    height = round((extent["north"] - extent["south"]) / resolution)
    return {
        "width": width,
        "height": height,
        "translate_x": extent["west"],
        "translate_y": extent["north"],
        "scale": resolution,
    }


def pixel_centres(grid_info: dict, extent: dict, resolution: float) -> tuple[np.ndarray, np.ndarray]:
    x = extent["west"] + (np.arange(grid_info["width"]) + 0.5) * resolution
    y = extent["south"] + (np.arange(grid_info["height"]) + 0.5) * resolution
    return x, y


def monthly_image(ee, collection: str, bands: list[str], month: date, geometry, grid_info: dict,
                  crs: str):
    coll = (
        ee.ImageCollection(collection)
        .filterBounds(geometry)
        .filterDate(month.isoformat(), next_month(month).isoformat())
        .select(bands)
    )
    means = coll.mean()
    count = coll.select(bands[0]).count().rename(COUNT_OUT)
    image = ee.Image.cat([means, count]).reproject(
        crs=crs,
        crsTransform=[grid_info["scale"], 0, grid_info["translate_x"], 0,
                      -grid_info["scale"], grid_info["translate_y"]],
    )
    return image, coll.size()


def fetch_month(ee, image, grid_info: dict, crs: str, names: list[str]) -> dict:
    request = {
        "expression": image,
        "fileFormat": "NUMPY_NDARRAY",
        "grid": {
            "dimensions": {"width": grid_info["width"], "height": grid_info["height"]},
            "affineTransform": {
                "scaleX": grid_info["scale"], "shearX": 0,
                "translateX": grid_info["translate_x"],
                "shearY": 0, "scaleY": -grid_info["scale"],
                "translateY": grid_info["translate_y"],
            },
            "crsCode": crs,
        },
    }
    arr = ee.data.computePixels(request)
    return {name: np.asarray(arr[name], dtype=float)[::-1] for name in names}


def assemble(months: list[date], frames: list[dict], bands: list[str], x: np.ndarray,
             y: np.ndarray, crs) -> xr.Dataset:
    t = np.array([np.datetime64(m.isoformat(), "ns") for m in months])
    count = np.stack([f[COUNT_OUT] for f in frames])
    empty = ~(count > 0)
    variables = {}
    for band in bands:
        prob = np.stack([f[band] for f in frames])
        variables[PREFIX + band] = (("t", "y", "x"), np.where(empty, np.nan, prob), {
            "long_name": f"monthly mean Dynamic World {band} probability",
            "units": "1",
            "description": f"Monthly mean of the Dynamic World {band} class probability (0 to 1) "
            "over Sentinel-2 scenes in the month. NaN where no scene was valid.",
        })
    variables[COUNT_OUT] = (("t", "y", "x"), np.where(empty, 0.0, count).astype("float32"), {
        "long_name": "valid Dynamic World scenes per month",
        "units": "1",
        "description": "Number of Dynamic World scenes with a valid class probability in the month.",
    })
    ds = xr.Dataset(variables, coords={"t": t, "y": y, "x": x})
    return ds.rio.write_crs(crs, grid_mapping_name="crs")


def build(cfg: dict, ee, config_dir: Path = Path("config/grids")) -> dict[str, Path]:
    grid = load_grid(cfg["grid"], directory=config_dir)
    geometry = get_aoi(cfg["aoi"])
    extent = snap_extent(geojson_bbox(geometry), grid)
    info = lattice(extent, grid.resolution)
    x, y = pixel_centres(info, extent, grid.resolution)
    ee_geometry = (
        ee.FeatureCollection(geometry).geometry()
        if geometry.get("type") == "FeatureCollection"
        else ee.Geometry(geometry.get("geometry", geometry))
    )
    bands = cfg["bands"]
    months = month_starts(cfg["time_start"], cfg["time_end"])
    names = bands + [COUNT_OUT]

    frames, empty_months = [], 0
    for month in months:
        image, size = monthly_image(ee, cfg["collection"], bands, month, ee_geometry, info,
                                    grid.crs_label)
        if size.getInfo() == 0:
            empty_months += 1
            frames.append({name: np.zeros((info["height"], info["width"])) for name in names})
            continue
        frames.append(fetch_month(ee, image, info, grid.crs_label, names))
    if empty_months == len(months):
        raise ValueError(f"{cfg['collection']} has no scenes for the AOI in the requested window")

    ds = assemble(months, frames, bands, x, y, grid.crs_label)
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    written = {}
    for variable in ds.data_vars:
        path = out_dir / f"{variable}.nc"
        ds[[variable]].assign_attrs(
            source=cfg["collection"],
            source_window=f"{months[0].isoformat()} to {months[-1].isoformat()} (monthly; "
            f"{empty_months} months with no scenes left empty)",
        ).to_netcdf(path)
        written[variable] = path
    return written


def main(argv: list[str] | None = None) -> None:
    import ee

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
