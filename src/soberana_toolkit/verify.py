"""Alignment gate for NetCDF products.

A product is only usable once it proves it sits on the grid it claims: same CRS, same pixel
size allowed by the grid policy, axis-aligned, and a sane time axis. This module never repairs
anything; it reports, and the caller decides.

Run from the repository root in the project environment:

    python -m soberana_toolkit.verify

    python -m soberana_toolkit.verify --dataset-config config/datasets/s2_l2a_monthly.yaml

    python -m soberana_toolkit.verify --grid utm28_30m some.nc

Without arguments, all YAML files in config/datasets/ are checked. Use --dataset-config to
check a specific dataset config, or pass NetCDF files with --grid to check files directly.
Do not run this file by path; package mode is required for its relative imports.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import rioxarray  # noqa: F401  (registers the .rio accessor)
import xarray as xr
import yaml
from pyproj import CRS

from .grid import Grid, load_grid
from .project import Project, find_manifest, load_project
from .timeline import Timeline, expected_period_starts, load_timeline

DATASET_CONFIG_DIR = Path("config/datasets")
TIME_NAMES = ("t", "time")
TOLERANCE = 1e-3  # relative, applied to pixel size


@dataclass(frozen=True)
class Finding:
    level: str  # "error" | "warning"
    check: str
    message: str

    def __str__(self) -> str:
        return f"{self.level.upper():7} {self.check}: {self.message}"


def _error(check: str, message: str) -> Finding:
    return Finding("error", check, message)


def _warning(check: str, message: str) -> Finding:
    return Finding("warning", check, message)


def _spatial_axes(ds: xr.Dataset):
    """Return (x_name, y_name, x_spacing, y_spacing) from 1D coordinate arrays."""
    x_name = next((n for n in ("x", "lon", "longitude") if n in ds.coords), None)
    y_name = next((n for n in ("y", "lat", "latitude") if n in ds.coords), None)
    if x_name is None or y_name is None:
        raise ValueError(f"no 1D x/y coordinates, saw coords {list(ds.coords)}")
    x, y = ds[x_name].values, ds[y_name].values
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError(f"coordinate arrays must be 1D, got {x.ndim}D/{y.ndim}D")
    if x.size < 2 or y.size < 2:
        raise ValueError("coordinate arrays need at least 2 cells")
    return x_name, y_name, float(x[1] - x[0]), float(y[1] - y[0])


def _uniform(axis: np.ndarray) -> bool:
    steps = np.diff(axis)
    return bool(np.allclose(steps, steps[0], rtol=TOLERANCE, atol=0))


def check_dataset(ds: xr.Dataset, grid: Grid, native_resolution: float | None = None,
                  source: str = "<dataset>", timeline: Timeline | None = None,
                  exact_extent: bool = True,
                  allow_upsampling: bool = False,
                  note_upsampling: bool = True) -> list[Finding]:
    """Check one open dataset against a grid and, when given, its timeline.

    A raster finer than its source is upsampled: valid for display, never for statistics or
    models. ``allow_upsampling`` accepts it only as an explicitly visualization-only product.
    """
    findings: list[Finding] = []

    actual_crs = ds.rio.crs
    if actual_crs is None:
        findings.append(_error("crs", f"{source}: no CRS found (no spatial_ref or grid_mapping)"))
    else:
        if not CRS.from_user_input(actual_crs).equals(CRS.from_user_input(grid.crs)):
            findings.append(_error("crs", f"{source}: {actual_crs.to_string()} != grid {grid.crs_label}"))

    try:
        x_name, y_name, dx, dy = _spatial_axes(ds)
    except ValueError as exc:
        findings.append(_error("axes", f"{source}: {exc}"))
        return findings

    expected = (
        grid.resolution if allow_upsampling
        else grid.expected_pixel_size(native_resolution)
    )
    tol = max(abs(expected) * TOLERANCE, 1e-9)
    px, py = abs(dx), abs(dy)
    if abs(px - py) > tol:
        findings.append(_error("pixel_size", f"{source}: anisotropic pixels {px:g} x {py:g}"))
    if abs(px - expected) > tol:
        findings.append(_error(
            "pixel_size",
            f"{source}: {px:g} != expected {expected:g} (grid {grid.resolution:g}, native {native_resolution})"))
    if (
        native_resolution is not None
        and px < native_resolution - tol
    ):
        message = (
            f"{source}: {px:g} is finer than native {native_resolution:g}; "
            "upsampled rasters are not usable for statistics or models"
        )
        if allow_upsampling:
            if note_upsampling:
                findings.append(_warning("upsampling", f"{message} (declared visualization-only)"))
        else:
            findings.append(_error("upsampling", message))

    if not _uniform(ds[x_name].values):
        findings.append(_error("axes", f"{source}: x coordinate not evenly spaced"))
    if not _uniform(ds[y_name].values):
        findings.append(_error("axes", f"{source}: y coordinate not evenly spaced"))

    ds_y = ds[y_name].values
    if not (np.all(np.diff(ds_y) < 0) or np.all(np.diff(ds_y) > 0)):
        findings.append(_error("axes", f"{source}: y coordinate not monotonic"))
    ds_x = ds[x_name].values
    if not (np.all(np.diff(ds_x) < 0) or np.all(np.diff(ds_x) > 0)):
        findings.append(_error("axes", f"{source}: x coordinate not monotonic"))

    if grid.extent is not None:
        expected_x, expected_y = grid.coordinates()
        if exact_extent:
            same_x = ds_x.shape == expected_x.shape and np.allclose(
                ds_x, expected_x, rtol=0, atol=1e-6
            )
            same_y = ds_y.shape == expected_y.shape and np.allclose(
                ds_y, expected_y, rtol=0, atol=1e-6
            )
            if not (same_x and same_y):
                findings.append(_error(
                    "grid_extent",
                    f"{source}: spatial coordinates do not match the exact extent of grid "
                    f"'{grid.name}' ({expected_x.size}x{expected_y.size} cells, ascending x/y)",
                ))
        else:
            half = grid.resolution / 2
            aligned_x = np.allclose(
                (ds_x - (grid.extent[0] + half)) / grid.resolution,
                np.round((ds_x - (grid.extent[0] + half)) / grid.resolution),
                rtol=0, atol=1e-6,
            )
            aligned_y = np.allclose(
                (ds_y - (grid.extent[1] + half)) / grid.resolution,
                np.round((ds_y - (grid.extent[1] + half)) / grid.resolution),
                rtol=0, atol=1e-6,
            )
            if not (aligned_x and aligned_y):
                findings.append(_error(
                    "grid_lattice",
                    f"{source}: buffered coordinates do not lie on grid '{grid.name}'",
                ))

    time_name = next((n for n in TIME_NAMES if n in ds.coords), None)
    if time_name is None:
        findings.append(_warning("time", f"{source}: no time coordinate; fine for a static layer"))
    else:
        t = ds[time_name].values
        if not np.issubdtype(t.dtype, np.datetime64):
            findings.append(_error("time", f"{source}: time dtype {t.dtype}, not datetime64 (CF units not decoded?)"))
        else:
            if t.size < 2:
                findings.append(_warning("time", f"{source}: single time step, nothing to compare"))
            elif np.any(np.diff(t) <= np.timedelta64(0, "s")):
                findings.append(_error("time", f"{source}: time not strictly increasing or has duplicates"))
            if np.any(np.isnat(t)):
                findings.append(_error("time", f"{source}: time coordinate contains NaT"))
            if timeline is not None:
                findings.extend(_check_time_axis(source, t, timeline))

    return findings


def _check_time_axis(source: str, times: np.ndarray, timeline: Timeline) -> list[Finding]:
    """The time axis must be exactly the periods the timeline defines."""
    expected = expected_period_starts(timeline)
    if expected is None:  # period has no calendar rule we can check
        return []
    actual = times.astype("datetime64[D]")
    want = np.array(expected, dtype="datetime64[D]")
    if actual.size != want.size:
        return [_error(
            "timeline",
            f"{source}: {actual.size} time steps, timeline '{timeline.name}' has {want.size}")]
    if np.array_equal(actual, want):
        return []
    first = int(np.flatnonzero(actual != want)[0])
    return [_error(
        "timeline",
        f"{source}: time step {first} is {actual[first]}, timeline '{timeline.name}' "
        f"expects {want[first]}")]


def verify_file(path: str | Path, grid: Grid, native_resolution: float | None = None,
                timeline: Timeline | None = None,
                exact_extent: bool = True,
                allow_upsampling: bool = False,
                note_upsampling: bool = True) -> list[Finding]:
    path = Path(path)
    if not path.is_file():
        return [_error("file", f"{path}: not found")]
    with xr.open_dataset(path, decode_coords="all") as ds:
        return check_dataset(
            ds, grid, native_resolution, source=str(path), timeline=timeline,
            exact_extent=exact_extent, allow_upsampling=allow_upsampling,
            note_upsampling=note_upsampling,
        )


def load_dataset_configs(directory: str | Path = DATASET_CONFIG_DIR) -> list[Path]:
    directory = Path(directory)
    return sorted([*directory.glob("*.yaml"), *directory.glob("*.yml")])


def verify_path(path: str | Path, grid: Grid, native_resolution: float,
                dataset_name: str, timeline: Timeline | None = None,
                exact_extent: bool = True,
                exclude: set[str] | None = None,
                allow_upsampling: bool = False,
                note_upsampling: bool = True) -> list[Finding]:
    """Verify one NetCDF file or every top-level NetCDF in an output directory."""
    path = Path(path)
    if path.is_dir():
        excluded = {Path(item).name for item in (exclude or set())}
        files = sorted(file for file in path.glob("*.nc") if file.name not in excluded)
        if not files:
            return [_warning("file", f"{dataset_name}: no NetCDF files found in {path}")]
        return [
            finding
            for file in files
            for finding in verify_file(
                file, grid, native_resolution, timeline=timeline,
                exact_extent=exact_extent, allow_upsampling=allow_upsampling,
                note_upsampling=note_upsampling,
            )
        ]
    if not path.is_file():
        return [_warning("file", f"{dataset_name}: output path {path} not present yet")]
    return verify_file(
        path, grid, native_resolution, timeline=timeline,
        exact_extent=exact_extent, allow_upsampling=allow_upsampling,
        note_upsampling=note_upsampling,
    )


def verify_tree(path: str | Path, grid: Grid) -> list[Finding]:
    """Verify every spatial NetCDF under a directory against one exact grid."""
    root = Path(path)
    if not root.is_dir():
        return [_error("file", f"{root}: directory not found")]
    files = sorted(root.rglob("*.nc"))
    findings: list[Finding] = []
    upsampled: dict[float, int] = {}
    if not files:
        return [_warning("file", f"no NetCDF files found under {root}")]
    for file in files:
        with xr.open_dataset(file, decode_coords="all") as dataset:
            try:
                _spatial_axes(dataset)
            except ValueError:
                findings.append(_warning(
                    "spatial", f"{file}: skipped non-spatial NetCDF"
                ))
                continue
            native = dataset.attrs.get("native_resolution")
            try:
                native = float(native) if native is not None else None
            except (TypeError, ValueError):
                native = None
            visualization_only = dataset.attrs.get("usage") == "visualization_only"
            if visualization_only and native is not None and grid.resolution < native:
                upsampled[native] = upsampled.get(native, 0) + 1
            findings.extend(check_dataset(
                dataset, grid, native_resolution=native, source=str(file),
                allow_upsampling=visualization_only, note_upsampling=False,
            ))
    if upsampled:
        details = ", ".join(f"{count} from native {native:g}" for native, count in sorted(upsampled.items()))
        findings.append(_warning(
            "upsampling",
            f"{root}: {sum(upsampled.values())} visualization-only raster(s) upsampled ({details}); "
            "not usable for statistics or models",
        ))
    return findings


def check_dataset_config(path: str | Path) -> list[Finding]:
    """Check products declared by one dataset configuration."""
    path = Path(path)
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        return [_error("dataset_config", f"{path}: expected a YAML mapping")]

    name = data.get("name", path.stem)
    grid_name = data.get("grid")
    source = data.get("source")
    output = data.get("output")
    if not isinstance(grid_name, str) or not grid_name:
        return [_error("dataset_config", f"{name}: missing or invalid field 'grid'")]
    if not isinstance(source, dict):
        return [_error("dataset_config", f"{name}: missing field 'source.native_resolution'")]
    if source.get("native_resolution") is None and not (
        data.get("static") is True and source.get("kind") == "local"
    ):
        return [_error("dataset_config", f"{name}: missing field 'source.native_resolution'")]
    if not isinstance(output, dict):
        return [_error("dataset_config", f"{name}: missing field 'output.dir'")]
    output_dir = output.get("dir")
    if not isinstance(output_dir, str) or not output_dir:
        return [_error("dataset_config", f"{name}: missing or invalid field 'output.dir'")]

    grid = load_grid(grid_name)
    try:
        native_resolution = float(source.get("native_resolution", grid.resolution))
    except (TypeError, ValueError):
        return [_error("dataset_config", f"{name}: source.native_resolution must be numeric")]
    if native_resolution <= 0:
        return [_error("dataset_config", f"{name}: source.native_resolution must be positive")]

    if data.get("static") is True:
        timeline, timeline_findings = None, []
    else:
        timeline, timeline_findings = _check_timeline(name, data)
    if timeline_findings:
        return timeline_findings

    visualization_only = bool(output.get("visualization_only", False))
    findings = verify_path(
        output_dir, grid, native_resolution, str(name), timeline=timeline,
        exact_extent=data.get("grid_extent") != "buffer",
        exclude=set(output.get("non_spatial", [])),
        allow_upsampling=visualization_only,
        note_upsampling=not visualization_only,
    )
    if visualization_only and native_resolution > grid.resolution:
        findings.append(_warning(
            "upsampling",
            f"{name}: raster products are upsampled from native {native_resolution:g} to "
            f"{grid.resolution:g}; display only, not usable for statistics or models",
        ))
    return findings


def check_project(
    project: Project, config_dir: str | Path = DATASET_CONFIG_DIR
) -> list[Finding]:
    """Check every dataset in a project manifest, and that each one uses its grid and timeline."""
    config_dir = Path(config_dir)
    findings: list[Finding] = []
    listed = set()
    for name in project.datasets:
        path = config_dir / f"{name}.yaml"
        listed.add(name)
        if not path.is_file():
            findings.append(_error(
                "project", f"{project.name}: dataset '{name}' not found in {config_dir}"))
            continue
        data = yaml.safe_load(path.read_text()) or {}
        if not isinstance(data, dict):
            findings.append(_error("project", f"{path}: expected a YAML mapping"))
            continue
        if data.get("grid") != project.grid:
            findings.append(_error(
                "project",
                f"{name}: grid '{data.get('grid')}' does not match project grid '{project.grid}'"))
        if data.get("timeline") != project.timeline:
            findings.append(_error(
                "project",
                f"{name}: timeline '{data.get('timeline')}' does not match project timeline "
                f"'{project.timeline}'"))
        findings.extend(check_dataset_config(path))
    for path in load_dataset_configs(config_dir):
        if path.stem not in listed:
            findings.append(_warning(
                "project", f"{project.name}: {path} is not listed in the manifest"))
    return findings


def _check_timeline(name, data: dict) -> tuple[Timeline | None, list[Finding]]:
    """The dataset must name a timeline and use its period."""
    timeline_name = data.get("timeline")
    if not isinstance(timeline_name, str) or not timeline_name:
        return None, [_error("dataset_config", f"{name}: missing or invalid field 'timeline'")]
    try:
        timeline = load_timeline(timeline_name)
    except (OSError, ValueError) as error:
        return None, [_error("dataset_config", f"{name}: timeline '{timeline_name}': {error}")]
    processing = data.get("processing") or {}
    temporal = processing.get("temporal") if isinstance(processing, dict) else None
    aggregate = temporal.get("aggregate") if isinstance(temporal, dict) else None
    period = aggregate.get("period") if isinstance(aggregate, dict) else None
    if period != timeline.period:
        return timeline, [_error(
            "dataset_config",
            f"{name}: temporal.aggregate.period '{period}' does not match timeline "
            f"'{timeline.name}' period '{timeline.period}'",
        )]
    return timeline, []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="soberana-toolkit.verify",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("files", nargs="*", help="NetCDF files to check")
    parser.add_argument("--grid", help="grid name for the files given on the command line")
    parser.add_argument(
        "--dataset-config",
        action="append",
        dest="dataset_configs",
        help="dataset YAML to check; may be supplied more than once",
    )
    parser.add_argument(
        "--project",
        help="project manifest to check; defaults to config/project.yaml when present",
    )
    parser.add_argument("--json", help="write the findings to this path")
    parser.add_argument("--strict", action="store_true", help="treat warnings as failures")
    parser.add_argument(
        "--scan-derived",
        nargs="?",
        const="data/derived",
        metavar="DIR",
        help="recursively verify spatial NetCDF under DIR against --grid",
    )
    args = parser.parse_args(argv)

    findings: list[Finding] = []
    if args.scan_derived is not None:
        if args.files or args.dataset_configs or args.project:
            parser.error("--scan-derived cannot be combined with files, --dataset-config, or --project")
        if not args.grid:
            parser.error("--grid is required with --scan-derived")
        findings = verify_tree(args.scan_derived, load_grid(args.grid))
    elif args.files:
        if args.dataset_configs:
            parser.error("--dataset-config cannot be combined with NetCDF files")
        if not args.grid:
            parser.error("--grid is required when files are given")
        grid = load_grid(args.grid)
        for f in args.files:
            findings.extend(verify_file(f, grid))
    else:
        if args.grid:
            parser.error("--grid is only used when NetCDF files are given")
        project_path = Path(args.project) if args.project else find_manifest()
        if args.dataset_configs:
            configs = args.dataset_configs
            findings = [f for config in configs for f in check_dataset_config(config)]
        elif project_path is not None:
            findings = check_project(load_project(project_path))
        else:
            configs = load_dataset_configs()
            findings = [f for config in configs for f in check_dataset_config(config)]
            if not configs:
                print(f"no dataset YAML files found in {DATASET_CONFIG_DIR}")
                return 0

    for finding in findings:
        print(finding)
    if args.json:
        Path(args.json).write_text(json.dumps([asdict(f) for f in findings], indent=2) + "\n")

    errors = sum(f.level == "error" for f in findings)
    warnings = sum(f.level == "warning" for f in findings)
    print(f"{errors} error(s), {warnings} warning(s)")
    return 1 if errors or (args.strict and warnings) else 0


if __name__ == "__main__":
    sys.exit(main())
