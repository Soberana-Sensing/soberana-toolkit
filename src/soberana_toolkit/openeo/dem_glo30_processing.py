"""Build an openEO Copernicus GLO-30 DEM + terrain derivative cube from a YAML config.

Usage:
    python -m soberana_toolkit.openeo.dem_glo30_processing cfg.yaml
    python -m soberana_toolkit.openeo.dem_glo30_processing cfg.yaml --check
    python -m soberana_toolkit.openeo.dem_glo30_processing cfg.yaml --run

Pipeline order:
    load DEM over the AOI padded by the widest kernel -> drop any singleton time dimension
    -> reproject to the grid CRS at the derivative resolution (bilinear)
    -> slope (Horn / Zevenbergen-Thorne) and TPI by focal kernels, in metres
    -> optional sea / nodata masking, dilated by the kernel footprint
    -> average to the grid if derivatives were computed finer than the grid
    -> trim to the AOI bbox -> clip -> save

Design notes:
  * Derivatives are computed AFTER reprojection to the projected grid CRS. Slope from a geographic
    (degree) grid mixes units and is wrong; the grid CRS is therefore required to be projected.
  * The AOI is padded before loading so that kernel edge effects fall outside the area that is kept.
  * With derivative_scale=native, slope is computed at the native pixel size and then averaged to the
    grid, so a coarser grid receives the mean local slope rather than the slope of a smoothed surface.
  * Only slope magnitude is produced. Aspect needs the kernel orientation convention of the backend
    (apply_kernel is a convolution/correlation depending on implementation) validated on a tilted plane.

Helpers (formula evaluator, NetCDF splitting, graph check, AOI loader) are reused from s2_l2a_processing.
Run from the consuming project root. CRS and resolution come from the named grid.
"""
import json
import math
import sys
import tempfile
from datetime import datetime
from functools import reduce
from pathlib import Path

import openeo
import yaml
from openeo.processes import if_
from pyproj import CRS

from soberana_toolkit.grid import Grid, load_grid
from soberana_toolkit.openeo.s2_l2a_processing import (
    RESAMPLE_METHODS,
    _check,
    eval_formula,
    get_aoi,
    split_netcdf_by_band,
    used_processes,
)

DERIVATIVE_SCALES = {"native", "grid"}
# (kernel for d/dx, kernel for d/dy, divisor k so that factor = 1 / (k * pixel size)).
# Rows run north -> south. Only the gradient MAGNITUDE is used, so the sign convention does not matter.
SLOPE_KERNELS = {
    "horn": (
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        [[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]],
        8.0,
    ),
    "zevenbergen_thorne": (
        [[0.0, 0.0, 0.0], [-1.0, 0.0, 1.0], [0.0, 0.0, 0.0]],
        [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
        2.0,
    ),
}


# ---------------------------------------------------------------- geometry helpers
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


def padded_extent(bbox, buffer_m: float) -> dict:
    """Bounding box in EPSG:4326 grown by buffer_m (metres, spherical approximation)."""
    west, south, east, north = bbox
    dlat = buffer_m / 111_320.0
    lat = min(max(abs(south), abs(north)), 85.0)
    dlon = buffer_m / (111_320.0 * math.cos(math.radians(lat)))
    return {"west": west - dlon, "south": south - dlat, "east": east + dlon,
            "north": north + dlat, "crs": "EPSG:4326"}


# ---------------------------------------------------------------- kernels
def disk_kernel(radius_px: int) -> tuple[list[list[float]], float]:
    """Circular neighbourhood, centre excluded, and the factor that turns the sum into a mean."""
    r = radius_px
    k = [[1.0 if ((i - r) ** 2 + (j - r) ** 2 <= r * r and (i, j) != (r, r)) else 0.0
          for j in range(2 * r + 1)] for i in range(2 * r + 1)]
    return k, 1.0 / sum(map(sum, k))


def box_kernel(radius_px: int) -> list[list[float]]:
    n = 2 * radius_px + 1
    return [[1.0] * n for _ in range(n)]


def _layer(cube, band: str):
    return cube.filter_bands([band]).rename_labels("bands", ["value"])


# ---------------------------------------------------------------- resolution logic
def effective_resolution(grid: Grid, native: float) -> float:
    """Grid pixel size, honouring resolution_policy native_or_grid (never finer than the source)."""
    if getattr(grid, "policy", "") == "native_or_grid":
        return max(float(grid.resolution), native)
    return float(grid.resolution)


def tpi_names(terrain: dict) -> dict[str, float]:
    return {f"tpi_{int(r)}m": float(r) for r in ((terrain.get("tpi") or {}).get("radii_m") or [])}


# ---------------------------------------------------------------- build
def build_cube(cfg: dict, conn, grid: Grid):
    src, proc, out = cfg["source"], cfg.get("processing") or {}, cfg["output"]
    terrain = proc.get("terrain") or {}
    spatial = proc.get("spatial") or {}

    if not CRS.from_user_input(grid.crs).is_projected:
        raise ValueError(f"grid '{grid.name}' CRS {grid.crs} is not projected; slope needs metric units")

    native = float(src.get("native_resolution", 30))
    eff = effective_resolution(grid, native)
    scale = terrain.get("derivative_scale", "native")
    _check(scale, DERIVATIVE_SCALES, "terrain.derivative_scale")
    res = min(native, eff) if scale == "native" else eff     # derivative resolution, metres

    slope_method = (terrain.get("slope") or {}).get("method", "horn")
    _check(slope_method, set(SLOPE_KERNELS), "terrain.slope.method")
    resample_method = (spatial.get("resample") or {}).get("method", "bilinear")
    _check(resample_method, RESAMPLE_METHODS, "spatial.resample.method")
    border = terrain.get("border", 0)
    if not isinstance(border, int) or isinstance(border, bool):
        raise ValueError(f"terrain.border must be an integer fill value, got {border!r}")

    tpis = tpi_names(terrain)
    tpi_px = {name: max(1, round(r / res)) for name, r in tpis.items()}
    pad_px = max([1, *tpi_px.values()]) + 3

    # 1. load padded so kernel edge effects are trimmed away later
    geojson = get_aoi(cfg["aoi"])
    bbox = geojson_bbox(geojson)
    cube = conn.load_collection(
        src["collection"],
        spatial_extent=padded_extent(bbox, pad_px * res + native),
        bands=[src.get("band", "DEM")],
    )
    meta = getattr(cube, "metadata", None)
    if meta is not None and meta.has_temporal_dimension():
        cube = cube.reduce_dimension(dimension=meta.temporal_dimension.name, reducer="first")

    # 2. reproject to the projected grid CRS at the derivative resolution
    dem = _layer(cube, src.get("band", "DEM")).resample_spatial(
        resolution=res, projection=grid.crs, method=resample_method, align=grid.align)

    # 3. derivatives in metres, on the unmasked surface
    env: dict = {"dem": dem}
    kx, ky, k = SLOPE_KERNELS[slope_method]
    gx = dem.apply_kernel(kernel=kx, factor=1.0 / (k * res), border=border)
    gy = dem.apply_kernel(kernel=ky, factor=1.0 / (k * res), border=border)
    gradient = eval_formula("sqrt(gx ** 2 + gy ** 2)", {"gx": gx, "gy": gy})
    env["slope_deg"] = gradient.apply(lambda v: v.arctan() * (180.0 / math.pi))
    for name, radius_px in tpi_px.items():
        kernel, factor = disk_kernel(radius_px)
        mean = dem.apply_kernel(kernel=kernel, factor=factor, border=border)
        env[name] = eval_formula("dem - local_mean", {"dem": dem, "local_mean": mean})

    # 4. optional sea / nodata masking, grown by each layer's kernel footprint
    below = (proc.get("mask") or {}).get("below_m")
    if below is not None:
        thr = float(below)
        sea = dem.apply(lambda v: if_(v <= thr, 1, 0))
        footprint = {"dem": 0, "slope_deg": 1, **{n: r for n, r in tpi_px.items()}}
        for name, radius_px in footprint.items():
            bad = sea if radius_px == 0 else (
                sea.apply_kernel(kernel=box_kernel(radius_px), factor=1.0, border=0)
                .apply(lambda v: v > 0))
            env[name] = env[name].mask(bad)

    # 5. only the requested layers go on; average to the grid if computed finer than the grid
    parts = []
    for name in out["bands"]:
        if name not in env:
            raise KeyError(f"output.bands has unknown '{name}'. Known: {sorted(env)}")
        layer = env[name]
        if res != eff:
            layer = layer.resample_spatial(resolution=eff, projection=grid.crs,
                                           method="average", align=grid.align)
        parts.append(layer.rename_labels("bands", [name]))

    merged = reduce(lambda a, b: a.merge_cubes(b), parts)

    # 6. trim the padding, then optional polygon clip
    west, south, east, north = bbox
    merged = merged.filter_bbox(west=west, south=south, east=east, north=north, crs="EPSG:4326")
    if spatial.get("clip_to_aoi"):
        merged = merged.mask_polygon(geojson)
    return merged


# ---------------------------------------------------------------- outputs
def _output_descriptions(cfg: dict) -> dict[str, str]:
    descriptions = dict((cfg["output"].get("descriptions") or {}))
    for name, radius in tpi_names((cfg.get("processing") or {}).get("terrain") or {}).items():
        descriptions.setdefault(
            name,
            f"Topographic Position Index in metres: elevation minus the mean elevation within a "
            f"{radius:g} m radius (centre excluded). Positive values are higher than the surroundings, "
            f"negative values are depressions.")
    return descriptions


def write_metadata(cfg: dict, out_dir: Path, grid: Grid, job_id=None) -> Path:
    proc = cfg.get("processing") or {}
    meta = {
        "name": cfg["name"],
        "collection": cfg["source"]["collection"],
        "provider": cfg["source"].get("provider"),
        "citation": cfg["source"].get("citation"),
        "grid": grid.name,
        "grid_path": str(grid.path),
        "grid_sha256": grid.sha256(),
        "crs": grid.crs_label,
        "resolution": grid.resolution,
        "resolution_policy": grid.policy,
        "effective_resolution": effective_resolution(grid, float(cfg["source"].get("native_resolution", 30))),
        "aoi_geojson": cfg["aoi"]["geojson"],
        "mask": proc.get("mask"),
        "resample": (proc.get("spatial") or {}).get("resample"),
        "terrain": proc.get("terrain"),
        "bands": cfg["output"]["bands"],
        "format": cfg["output"].get("format", "NetCDF"),
        "config": str(cfg.get("_path", "")) or None,
        "generated": datetime.now().isoformat(timespec="seconds"),
    }
    if job_id:
        meta["job_id"] = job_id
    path = out_dir / "run_metadata.json"
    path.write_text(json.dumps(meta, indent=2) + "\n")
    return path


def main(path: str, run: bool, check: bool):
    cfg = yaml.safe_load(Path(path).read_text())
    cfg["_path"] = path
    grid = load_grid(cfg["grid"])
    conn = openeo.connect(cfg["source"].get("backend_url", "openeo.dataspace.copernicus.eu")).authenticate_oidc()
    cube = build_cube(cfg, conn, grid)
    result = cube.save_result(format=cfg["output"].get("format", "NetCDF"), options=cfg["output"].get("options"))

    out_dir = Path(cfg["output"].get("dir", "out"))
    out_dir.mkdir(parents=True, exist_ok=True)
    graph_json = result.to_json()
    (out_dir / "process_graph.json").write_text(graph_json)
    print(f"grid: {grid.name} {grid.crs_label} {grid.resolution:g} m ({grid.policy})")
    print(f"process graph written to {out_dir / 'process_graph.json'}")

    if check:
        available = {p["id"] for p in conn.list_processes()}
        missing = sorted(used_processes(json.loads(graph_json)) - available)
        print("all processes supported by backend" if not missing else f"NOT supported by backend: {missing}")

    job = None
    if run:
        job = result.create_job(title=cfg["name"], job_options=cfg["output"].get("job_options"))
        job.start_and_wait()
        if str(cfg["output"].get("format", "NetCDF")).lower() == "netcdf":
            with tempfile.TemporaryDirectory(prefix="dem-glo30-") as temp_dir:
                downloaded = job.get_results().download_files(temp_dir)
                netcdf_files = [f for f in downloaded if f.suffix.lower() == ".nc"]
                if len(netcdf_files) != 1:
                    raise ValueError(f"expected one NetCDF result to split, found {len(netcdf_files)}: "
                                     f"{netcdf_files}")
                outputs = split_netcdf_by_band(netcdf_files[0], list(cfg["output"]["bands"]), out_dir,
                                               grid.crs, _output_descriptions(cfg))
            for output in outputs:
                print(f"output written to {output}")
        else:
            job.get_results().download_files(out_dir)

    meta_path = write_metadata(cfg, out_dir, grid, job_id=getattr(job, "job_id", None))
    print(f"run metadata written to {meta_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], run="--run" in sys.argv, check="--check" in sys.argv)
