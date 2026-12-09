"""Export one static Google Earth Engine image onto a consuming project's named grid."""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rioxarray  # noqa: F401
import xarray as xr
import yaml
from pyproj import CRS

from soberana_toolkit.gee.dynamic_world import lattice, pixel_centres
from soberana_toolkit.grid import geojson_bbox, load_grid, load_raster_lattice, snap_extent
from soberana_toolkit.openeo.s2_l2a_processing import get_aoi

RESAMPLING = {"near", "bilinear", "bicubic"}
SLOPE_METHODS = {"horn", "zevenbergen_thorne"}
NODATA = -9999.0


def _env_value(value: str, key: str) -> str:
    expanded = os.path.expandvars(value)
    if "${" in expanded or not expanded:
        name = value.strip("${}") if value.startswith("${") else value
        raise KeyError(f"{key}: environment variable {name} is not set")
    return expanded


def load_config(path: Path) -> dict:
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise TypeError(f"{path}: expected a YAML mapping")
    source = data.get("source") or {}
    for key in ("asset_id", "band", "ee_project", "source_window", "units", "native_resolution"):
        if not source.get(key):
            raise KeyError(f"{path}: source.{key} is required")
    if not data.get("grid") or "aoi" not in data:
        raise KeyError(f"{path}: grid and aoi are required")
    output = data.get("output") or {}
    if not output.get("dir"):
        raise KeyError(f"{path}: output.dir is required")
    name = str(data.get("name", path.stem))
    variable = str(output.get("variable", source["band"]))
    valid_mask = str(output.get("valid_mask", "valid_mask"))
    if variable == valid_mask:
        raise ValueError(f"{path}: output.variable and output.valid_mask must differ")

    resampling = str((data.get("processing") or {}).get("resample", "near"))
    if resampling not in RESAMPLING:
        raise ValueError(f"{path}: processing.resample must be one of {sorted(RESAMPLING)}")
    terrain = (data.get("processing") or {}).get("terrain") or {}
    slope = terrain.get("slope")
    slope_method = None
    slope_variable = None
    if slope is not None:
        if not isinstance(slope, dict):
            raise TypeError(f"{path}: processing.terrain.slope must be a mapping")
        slope_method = str(slope.get("method", "horn"))
        if slope_method not in SLOPE_METHODS:
            raise ValueError(
                f"{path}: processing.terrain.slope.method must be one of "
                f"{sorted(SLOPE_METHODS)}"
            )
        slope_variable = str(output.get("slope_variable", "slope_deg"))
        if slope_variable in {variable, valid_mask}:
            raise ValueError(
                f"{path}: output.slope_variable must differ from output.variable "
                "and output.valid_mask"
            )
    masked_values = source.get("masked_values") or []
    if not isinstance(masked_values, list):
        raise TypeError(f"{path}: source.masked_values must be a list")
    if any(not isinstance(value, (int, float)) or isinstance(value, bool) for value in masked_values):
        raise TypeError(f"{path}: source.masked_values must contain numbers")

    output_file = str(output.get("file", f"{name}.nc"))
    if Path(output_file).name != output_file:
        raise ValueError(f"{path}: output.file must be a filename, not a path")
    native_resolution = float(source["native_resolution"])
    if not np.isfinite(native_resolution) or native_resolution <= 0:
        raise ValueError(f"{path}: source.native_resolution must be positive")
    return {
        "name": name,
        "grid": str(data["grid"]),
        "aoi": data["aoi"],
        "asset_id": str(source["asset_id"]),
        "band": str(source["band"]),
        "ee_project": _env_value(str(source["ee_project"]), "source.ee_project"),
        "provider": source.get("provider"),
        "citation": source.get("citation"),
        "license": source.get("license"),
        "source_window": str(source["source_window"]),
        "acquisition_date": str(source.get("acquisition_date", "no date published")),
        "native_resolution": native_resolution,
        "units": str(source["units"]),
        "description": str(source.get("description", "")),
        "masked_values": [float(value) for value in masked_values],
        "resampling": resampling,
        "reference_grid": (data.get("processing") or {}).get("reference_grid"),
        "reference_variable": (data.get("processing") or {}).get("reference_variable"),
        "slope_method": slope_method,
        "slope_variable": slope_variable,
        "variable": variable,
        "valid_mask": valid_mask,
        "output_dir": str(output["dir"]),
        "output_file": output_file,
    }


def image_for_grid(ee, cfg: dict, grid, grid_info: dict):
    """Mask sentinels, then reproject the image and validity mask to the exact grid."""
    source = ee.Image(cfg["asset_id"]).select(cfg["band"])
    valid = source.mask()
    for value in cfg["masked_values"]:
        valid = valid.And(source.neq(value))

    transform = [
        grid.resolution, 0, grid_info["translate_x"],
        0, -grid.resolution, grid_info["translate_y"],
    ]
    target_valid = valid.unmask(0).reproject(
        crs=grid.crs_label, crsTransform=transform
    )
    elevation = source.updateMask(valid)
    if cfg["resampling"] != "near":
        elevation = elevation.resample(cfg["resampling"])
    elevation = (
        elevation.reproject(crs=grid.crs_label, crsTransform=transform)
        .updateMask(target_valid)
        .unmask(NODATA)
        .rename(cfg["variable"])
    )
    mask = target_valid.toByte().rename(cfg["valid_mask"])
    return ee.Image.cat([elevation, mask])


def fetch_image(ee, image, grid_info: dict, crs: str, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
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
    data = ee.data.computePixels(request)
    elevation = np.asarray(data[cfg["variable"]], dtype=float)[::-1]
    valid = np.asarray(data[cfg["valid_mask"]], dtype=float)[::-1] > 0
    return np.where(valid, elevation, np.nan), valid


def assemble(
    cfg: dict,
    elevation: np.ndarray,
    valid: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    crs: str,
) -> xr.Dataset:
    variables = {
        cfg["variable"]: (("y", "x"), elevation.astype("float32"), {
            "long_name": cfg["variable"],
            "units": cfg["units"],
            "description": cfg["description"],
            "source_band": cfg["band"],
        }),
        cfg["valid_mask"]: (("y", "x"), valid.astype("uint8"), {
            "long_name": "valid source pixels",
            "units": "1",
            "legend": "0=invalid;1=valid",
            "description": (
                "One where the Earth Engine source mask is valid and no configured "
                "masked sentinel value was present."
            ),
        }),
    }
    if cfg.get("slope_method"):
        slope = _slope(elevation, valid, x, y, cfg["slope_method"])
        variables[cfg["slope_variable"]] = (("y", "x"), slope.astype("float32"), {
            "long_name": "terrain slope",
            "units": "degrees",
            "description": (
                f"Slope in degrees from horizontal, derived from {cfg['variable']} "
                f"on the projected output grid using the {cfg['slope_method']} method. "
                "Pixels touching invalid elevation cells or the raster edge are nodata."
            ),
            "method": cfg["slope_method"],
        })
    attrs = {
        "source": cfg["asset_id"],
        "source_window": cfg["source_window"],
        "acquisition_date": cfg["acquisition_date"],
        "native_resolution": cfg["native_resolution"],
        "provider": cfg["provider"] or "",
        "citation": cfg["citation"] or "",
        "license": cfg["license"] or "",
        "resampling": cfg["resampling"],
        "masked_values": json.dumps(cfg["masked_values"]),
    }
    if cfg.get("slope_method"):
        attrs["slope_method"] = cfg["slope_method"]
    return xr.Dataset(
        variables, coords={"y": y, "x": x}, attrs=attrs
    ).rio.write_crs(crs, grid_mapping_name="crs")


def _slope(
    elevation: np.ndarray,
    valid: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    method: str,
) -> np.ndarray:
    """Horn or Zevenbergen-Thorne slope in degrees; require a complete 3x3 neighbourhood."""
    z = np.asarray(elevation, dtype=float)
    if z.ndim != 2 or min(z.shape) < 3:
        raise ValueError("slope needs at least a 3x3 elevation raster")
    if len(x) != z.shape[1] or len(y) != z.shape[0]:
        raise ValueError("slope coordinates do not match the elevation raster")
    dx = float(np.median(np.abs(np.diff(x))))
    dy = float(np.median(np.abs(np.diff(y))))
    if dx <= 0 or dy <= 0:
        raise ValueError("slope coordinates must have non-zero spacing")

    good = np.asarray(valid, dtype=bool).copy()
    if good.shape != z.shape:
        raise ValueError("validity mask does not match the elevation raster")
    good &= np.isfinite(z)
    windows = [z[:-2, :-2], z[:-2, 1:-1], z[:-2, 2:],
               z[1:-1, :-2], z[1:-1, 1:-1], z[1:-1, 2:],
               z[2:, :-2], z[2:, 1:-1], z[2:, 2:]]
    masks = [good[:-2, :-2], good[:-2, 1:-1], good[:-2, 2:],
             good[1:-1, :-2], good[1:-1, 1:-1], good[1:-1, 2:],
             good[2:, :-2], good[2:, 1:-1], good[2:, 2:]]
    complete = np.logical_and.reduce(masks)

    if method == "horn":
        gx = (windows[2] + 2 * windows[5] + windows[8]
              - windows[0] - 2 * windows[3] - windows[6]) / (8 * dx)
        gy = (windows[0] + 2 * windows[1] + windows[2]
              - windows[6] - 2 * windows[7] - windows[8]) / (8 * dy)
    elif method == "zevenbergen_thorne":
        gx = (windows[5] - windows[3]) / (2 * dx)
        gy = (windows[1] - windows[7]) / (2 * dy)
    else:
        raise ValueError(f"unknown slope method: {method}")

    result = np.full(z.shape, np.nan, dtype=float)
    result[1:-1, 1:-1][complete] = np.degrees(np.arctan(np.hypot(gx, gy)[complete]))
    return result


def _reference_grid(path: str, variable: str | None, grid, native_resolution: float):
    reference = load_raster_lattice(path, variable)
    if not CRS.from_user_input(reference.crs).equals(CRS.from_user_input(grid.crs)):
        raise ValueError(f"{path}: CRS does not match grid {grid.name}")
    x, y = np.sort(reference.x), np.sort(reference.y)
    expected = grid.expected_pixel_size(native_resolution)
    if not np.allclose(
        np.abs(np.diff(x)), expected, rtol=0, atol=1e-6
    ) or not np.allclose(
        np.abs(np.diff(y)), expected, rtol=0, atol=1e-6
    ):
        raise ValueError(f"{path}: pixel size does not match grid {grid.name}")
    scale = expected
    info = {
        "width": int(x.size),
        "height": int(y.size),
        "translate_x": float(x[0] - scale / 2),
        "translate_y": float(y[-1] + scale / 2),
        "scale": scale,
    }
    return info, x, y


def _write_metadata(cfg: dict, grid, aoi_path: str | None, output: Path) -> Path:
    metadata = {
        "name": cfg["name"],
        "asset_id": cfg["asset_id"],
        "band": cfg["band"],
        "native_resolution": cfg["native_resolution"],
        "provider": cfg["provider"],
        "citation": cfg["citation"],
        "license": cfg["license"],
        "source_window": cfg["source_window"],
        "acquisition_date": cfg["acquisition_date"],
        "grid": grid.name,
        "crs": grid.crs_label,
        "resolution": grid.resolution,
        "extent": dict(zip(("west", "south", "east", "north"), grid.extent))
        if grid.extent is not None else None,
        "aoi_geojson": aoi_path,
        "masked_values": cfg["masked_values"],
        "resampling": cfg["resampling"],
        "reference_grid": cfg["reference_grid"],
        "variables": [cfg["variable"], cfg["valid_mask"]],
        "output": str(output),
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if cfg.get("slope_method"):
        metadata["variables"].append(cfg["slope_variable"])
        metadata["slope_method"] = cfg["slope_method"]
    path = output.parent / "run_metadata.json"
    path.write_text(json.dumps(metadata, indent=2) + "\n")
    return path


def build(cfg: dict, ee, grid_dir: Path = Path("config/grids")) -> Path:
    grid = load_grid(cfg["grid"], directory=grid_dir)
    geojson = get_aoi(cfg["aoi"])
    if cfg["reference_grid"]:
        grid_info, x, y = _reference_grid(
            cfg["reference_grid"], cfg["reference_variable"], grid,
            cfg["native_resolution"],
        )
    else:
        extent = snap_extent(geojson_bbox(geojson), grid)
        grid_info = lattice(extent, grid.resolution)
        x, y = pixel_centres(grid_info, extent, grid.resolution)
    image = image_for_grid(ee, cfg, grid, grid_info)
    elevation, valid = fetch_image(ee, image, grid_info, grid.crs_label, cfg)
    result = assemble(cfg, elevation, valid, x, y, grid.crs_label)

    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / cfg["output_file"]
    result.to_netcdf(output)
    _write_metadata(
        cfg,
        grid,
        cfg["aoi"].get("geojson") if isinstance(cfg["aoi"], dict) else None,
        output,
    )
    return output


def _earth_engine():
    import ee

    if not hasattr(ee, "Initialize"):
        raise RuntimeError(
            f"{ee.__file__} is not the Earth Engine API; install soberana-toolkit[gee]"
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
    output = build(cfg, ee)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
