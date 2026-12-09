"""Build an openEO Sentinel-1 GRD backscatter datacube from a YAML config.

Usage:
    python -m soberana_toolkit.openeo.s1_grd_processing cfg.yaml
    python -m soberana_toolkit.openeo.s1_grd_processing cfg.yaml --check
    python -m soberana_toolkit.openeo.s1_grd_processing cfg.yaml --run

Pipeline order (one branch per orbit direction, never mixed):
    load GRD (IW, VV+VH, one orbit state)
    -> sar_backscatter (thermal noise removal, calibration, DEM orthorectification,
       incidence angle)                                                    [backend, linear power]
    -> per-scene plausibility window mask
    -> optional incidence-angle normalisation
    -> temporal composite IN LINEAR POWER
    -> multilook to the grid by AVERAGING IN LINEAR POWER
    -> dB conversion and derived layers (ratio, difference)
    -> clip -> save

Why this order differs from the S2 script:
  * SAR intensity is only averaged in the linear domain. Averaging dB values biases the mean low, and
    bilinear/cubic resampling of speckled intensity is statistically wrong, so resampling is "average".
  * Temporal compositing is the speckle filter (multi-temporal averaging, Quegan & Yu 2001); no
    single-image spatial speckle filter is applied, so spatial resolution is not degraded.
  * dB, ratio and difference are formed from the composited, multilooked means, never per scene.
  * Ascending and descending are separate branches: different look geometry and incidence-angle ranges.

Helpers (formula evaluator, temporal aggregation, NetCDF splitting, graph check) are reused from
s2_l2a_processing so both pipelines behave the same way.

Run from the consuming project root. CRS and resolution come from the named grid.
"""
import json
import math
import sys
import tempfile
import warnings
from datetime import date, datetime, timedelta
from functools import reduce
from pathlib import Path

import openeo
import yaml
from openeo.processes import or_

from soberana_toolkit.grid import Grid, geojson_bbox, load_grid, snap_extent
from soberana_toolkit.openeo.s2_l2a_processing import (
    RESAMPLE_METHODS,
    _check,
    eval_formula,
    get_aoi,
    split_netcdf_by_band,
    temporal_aggregate,
    used_processes,
)

COEFFICIENTS = {"sigma0-ellipsoid", "gamma0-ellipsoid", "gamma0-terrain", "beta0"}
# CDSE SENTINEL1_GRD rejects both angle bands (501 FeatureUnsupported), so "none" is the working setting there.
ANGLE_KINDS = {"ellipsoid": "ellipsoid_incidence_angle", "local": "local_incidence_angle", "none": None}
NORMALIZATION = {"none", "cosine"}
ORBIT_SUFFIX = {"ASCENDING": "asc", "DESCENDING": "desc"}
# Averaging is the only statistically sound choice for intensity; the others are kept for completeness.
LINEAR_SAFE_METHODS = {"average", "med", "q1", "q3", "max", "min", "rms", "sum", "near", "mode"}
N_VALID_DESCRIPTION = "Number of valid Sentinel-1 VV observations contributing to each period value."


# ---------------------------------------------------------------- small helpers

def coef_prefix(cfg: dict) -> str:
    """Layer-name prefix from the backscatter coefficient: sigma0 | gamma0 | beta0."""
    coefficient = cfg["processing"]["backscatter"].get("coefficient", "sigma0-ellipsoid")
    _check(coefficient, COEFFICIENTS, "backscatter.coefficient")
    return coefficient.split("-")[0]


def expand_coef(obj, prefix: str):
    """Replace the {coef} token in every string (keys and values) of the loaded config."""
    if isinstance(obj, str):
        return obj.replace("{coef}", prefix)
    if isinstance(obj, dict):
        return {expand_coef(k, prefix): expand_coef(v, prefix) for k, v in obj.items()}
    if isinstance(obj, list):
        return [expand_coef(v, prefix) for v in obj]
    return obj

def _prop_eq(value):
    """Property filter callback, bound per call so loops do not share the closure variable."""
    return lambda x: x == value


def _layer(cube, band: str):
    """Single-band cube with the label 'value', the convention used in the S2 script."""
    return cube.filter_bands([band]).rename_labels("bands", ["value"])


def _to_db(cube):
    return cube.apply(lambda x: 10 * x.log(10))


def _db_to_lin(db: float) -> float:
    return 10.0 ** (db / 10.0)


# ---------------------------------------------------------------- load + backend processing
def load_backscatter(cfg: dict, conn, extent: dict, orbit_state: str):
    """Load one orbit direction and run sar_backscatter. Output is linear power plus angle/mask bands."""
    src, bs = cfg["source"], cfg["processing"]["backscatter"]
    coefficient = bs.get("coefficient", "sigma0-ellipsoid")
    _check(coefficient, COEFFICIENTS, "backscatter.coefficient")
    angle_kind = bs.get("incidence_angle", "ellipsoid")
    _check(angle_kind, ANGLE_KINDS, "backscatter.incidence_angle")

    names = src.get("properties") or {}
    properties = {names.get("orbit_state", "sat:orbit_state"): _prop_eq(orbit_state)}
    if src.get("instrument_mode"):
        properties[names.get("instrument_mode", "sar:instrument_mode")] = _prop_eq(src["instrument_mode"])

    end = (date.fromisoformat(str(src["time_end"])) + timedelta(days=1)).isoformat()
    cube = conn.load_collection(
        src["collection"],
        spatial_extent=extent,
        temporal_extent=[str(src["time_start"]), end],
        bands=src.get("polarizations", ["VV", "VH"]),
        properties=properties,
    )
    return cube.sar_backscatter(
        coefficient=coefficient,
        elevation_model=bs.get("elevation_model", "COPERNICUS_30"),
        mask=False,  # CDSE: "mask band is not supported for collection SENTINEL1_GRD"
        contributing_area=False,
        local_incidence_angle=angle_kind == "local",
        ellipsoid_incidence_angle=angle_kind == "ellipsoid",
        noise_removal=bool(bs.get("noise_removal", True)),
        options=bs.get("options"),
    )


# ---------------------------------------------------------------- per-observation masking
def masked_pol(sar, pol: str, mask_cfg: dict):
    """Single polarisation, linear power, masked per observation."""
    x = _layer(sar, pol)
    window = (mask_cfg.get("valid_range_db") or {}).get(pol.lower())
    if window:
        lo, hi = _db_to_lin(window[0]), _db_to_lin(window[1])
        x = x.mask(x.apply(lambda v: or_(v < lo, v > hi)))
    return x


def masked_angle(sar, angle_band: str, mask_cfg: dict):
    return _layer(sar, angle_band)


def normalise_incidence(x, angle, ref_deg: float):
    """sigma0 * cos(ref) / cos(theta), per observation (Lambertian / gamma-nought style)."""
    ref = math.cos(math.radians(ref_deg))
    factor = angle.apply(lambda a: ref / (a * (math.pi / 180.0)).cos())
    return x * factor


# ---------------------------------------------------------------- spatial
def to_grid(cube, method: str, grid: Grid):
    _check(method, RESAMPLE_METHODS, "spatial.resample.method")
    return cube.resample_spatial(resolution=grid.resolution, projection=grid.crs,
                                 method=method, align=grid.align)


# ---------------------------------------------------------------- build one orbit branch
def build_orbit(cfg: dict, conn, grid: Grid, geojson: dict, orbit_state: str) -> list:
    src, proc, out = cfg["source"], cfg["processing"], cfg["output"]
    suffix = ORBIT_SUFFIX[orbit_state]
    pols = [p.upper() for p in src.get("polarizations", ["VV", "VH"])]
    if not {"VV", "VH"} <= set(pols):
        raise ValueError("source.polarizations must include VV and VH")
    mask_cfg = proc.get("mask") or {}
    if mask_cfg.get("layover_shadow"):
        raise ValueError("mask.layover_shadow is not available on CDSE SENTINEL1_GRD (no mask band); set it to false")
    angle_band = ANGLE_KINDS[proc["backscatter"].get("incidence_angle", "ellipsoid")]

    # 1-2. load + backend backscatter processing, per-scene masks
    sar = load_backscatter(cfg, conn, snap_extent(geojson_bbox(geojson), grid), orbit_state)
    prefix = coef_prefix(cfg)
    sigma0 = {f"{prefix}_{p.lower()}": masked_pol(sar, p, mask_cfg) for p in ("VV", "VH")}
    angle = masked_angle(sar, angle_band, mask_cfg) if angle_band else None

    # 3. optional incidence-angle normalisation, before compositing
    norm = proc.get("normalization") or {}
    method = norm.get("method", "none")
    _check(method, NORMALIZATION, "normalization.method")
    if method == "cosine" and prefix == "gamma0":
        warnings.warn("normalization.method=cosine on gamma0 divides out the cos(theta) dependence twice; "
                      "use none (gamma0 already removes most of it)")
    if method == "cosine" and angle is None:
        raise ValueError("normalization.method=cosine needs an incidence angle band; backscatter.incidence_angle is none")
    if method == "cosine":
        ref = float(norm.get("reference_angle", 39))
        sigma0 = {k: normalise_incidence(v, angle, ref) for k, v in sigma0.items()}

    # 4. temporal composite in linear power; angle is averaged, n_valid counts valid VV scenes
    agg = (proc.get("temporal") or {}).get("aggregate")
    if not agg:
        raise KeyError("processing.temporal.aggregate is required for the S1 composite")
    reducer = agg.get("reducer", "mean")
    env = {k: temporal_aggregate(v, agg, reducer) for k, v in sigma0.items()}
    if angle is not None:
        env["incidence_angle"] = temporal_aggregate(angle, agg, "mean")
    n_valid = temporal_aggregate(sigma0[f"{prefix}_vv"], agg, "count")

    # 5. multilook to the grid, still in linear power
    res_method = ((proc.get("spatial") or {}).get("resample") or {}).get("method", "average")
    if res_method not in LINEAR_SAFE_METHODS:
        raise ValueError(f"spatial.resample.method '{res_method}' is not appropriate for SAR intensity; "
                         f"use 'average'")
    env = {k: to_grid(v, res_method, grid) for k, v in env.items()}
    n_valid = to_grid(n_valid, res_method, grid)

    # 6. dB and derived layers on the grid
    for pol in ("vv", "vh"):
        env[f"{prefix}_{pol}_db"] = _to_db(env[f"{prefix}_{pol}"])
    for name, spec in (cfg.get("derived") or {}).items():
        env[name] = eval_formula(spec["formula"], env)

    # 7. requested outputs, suffixed with the orbit direction
    parts = []
    for name in out["bands"]:
        if name not in env:
            hint = " (backscatter.incidence_angle is none: remove it from output.bands)" if name == "incidence_angle" else ""
            raise KeyError(f"output.bands has unknown '{name}'{hint}. Known: {sorted(env)}")
        parts.append(env[name].rename_labels("bands", [f"{name}_{suffix}"]))
    if out.get("n_valid", True):
        parts.append(n_valid.rename_labels("bands", [f"n_valid_{suffix}"]))
    return parts


def build_cube(cfg: dict, conn, grid: Grid):
    geojson = get_aoi(cfg["aoi"])
    parts = []
    for state in cfg["source"].get("orbit_states", ["ASCENDING", "DESCENDING"]):
        _check(state, set(ORBIT_SUFFIX), "source.orbit_states")
        parts += build_orbit(cfg, conn, grid, geojson, state)
    merged = reduce(lambda a, b: a.merge_cubes(b), parts)
    if (cfg["processing"].get("spatial") or {}).get("clip_to_aoi"):
        merged = merged.mask_polygon(geojson)
    return merged


# ---------------------------------------------------------------- outputs
def _suffixes(cfg: dict) -> list[str]:
    return [ORBIT_SUFFIX[s] for s in cfg["source"].get("orbit_states", ["ASCENDING", "DESCENDING"])]


def _requested_output_bands(cfg: dict) -> list[str]:
    base = list(cfg["output"]["bands"])
    if cfg["output"].get("n_valid", True):
        base.append("n_valid")
    return [f"{name}_{sfx}" for sfx in _suffixes(cfg) for name in base]


def _output_descriptions(cfg: dict) -> dict[str, str]:
    base = {name: spec["description"] for name, spec in (cfg.get("derived") or {}).items()
            if spec.get("description")}
    base.update(cfg["output"].get("descriptions") or {})
    base.setdefault("n_valid", N_VALID_DESCRIPTION)
    orbit_name = {"asc": "ascending", "desc": "descending"}
    return {f"{name}_{sfx}": f"{text} Orbit direction: {orbit_name[sfx]}."
            for sfx in _suffixes(cfg) for name, text in base.items()}


def write_metadata(cfg: dict, out_dir: Path, grid: Grid, job_id=None) -> Path:
    proc = cfg["processing"]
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
        "extent": dict(zip(("west", "south", "east", "north"), grid.extent))
        if grid.extent is not None else None,
        "resolution_policy": grid.policy,
        "time_start": str(cfg["source"]["time_start"]),
        "time_end": str(cfg["source"]["time_end"]),
        "aoi_geojson": cfg["aoi"]["geojson"],
        "instrument_mode": cfg["source"].get("instrument_mode"),
        "orbit_states": cfg["source"].get("orbit_states"),
        "backscatter": proc.get("backscatter"),
        "mask": proc.get("mask"),
        "normalization": proc.get("normalization"),
        "temporal": (proc.get("temporal") or {}).get("aggregate"),
        "resample": (proc.get("spatial") or {}).get("resample"),
        "bands": _requested_output_bands(cfg),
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
    cfg = expand_coef(cfg, coef_prefix(cfg))   # {coef} -> sigma0 | gamma0 | beta0 everywhere in the config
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
            with tempfile.TemporaryDirectory(prefix="s1-grd-") as temp_dir:
                downloaded = job.get_results().download_files(temp_dir)
                netcdf_files = [f for f in downloaded if f.suffix.lower() == ".nc"]
                if len(netcdf_files) != 1:
                    raise ValueError(f"expected one NetCDF result to split, found {len(netcdf_files)}: "
                                     f"{netcdf_files}")
                outputs = split_netcdf_by_band(netcdf_files[0], _requested_output_bands(cfg), out_dir,
                                               grid.crs, _output_descriptions(cfg), grid.resolution,
                                               None if cfg.get("grid_extent") == "buffer" else grid.extent)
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
