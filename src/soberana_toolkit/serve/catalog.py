"""Discovery helpers for derived NetCDF products."""

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import xarray as xr
import yaml

from soberana_toolkit.timeline import Timeline, expected_period_starts, load_timeline

# HDF5 is not thread-safe: concurrent opens from Streamlit's rerun threads segfault.
NETCDF_LOCK = threading.RLock()

@contextmanager
def open_netcdf(path: Path | str) -> Iterator[xr.Dataset]:
    """Open a NetCDF file while holding the process-wide lock. Read data before leaving the block."""
    with NETCDF_LOCK, xr.open_dataset(path, decode_coords="all") as dataset:
        yield dataset


_X_COORDINATES = ("x", "lon", "longitude")
_Y_COORDINATES = ("y", "lat", "latitude")


def discover_products(root: Path) -> list[Path]:
    """Return NetCDF products recursively under a derived-data directory."""
    if not root.is_dir():
        return []
    return sorted(path for path in root.rglob("*.nc") if path.is_file())


def discover_datasets(root: Path) -> list[Path]:
    """Return dataset directories that contain NetCDF products."""
    return sorted({product.parent for product in discover_products(root)})


def discover_dataset_variables(dataset_dir: Path) -> dict[str, Path]:
    """Map spatial variable names in one dataset directory to their NetCDF files.

    A variable may appear in more than one file (e.g. a per-band ``SI1.nc`` next to a raw
    multi-band ``openEO.nc`` container, or monthly and weekly products sharing a folder).
    The choice is deterministic instead of an error: a file named after the variable wins,
    then the file holding fewer spatial variables (a dedicated product over a container),
    then the lexicographically first path.
    """
    candidates: dict[str, tuple[tuple[int, int, str], Path]] = {}
    for path in sorted(dataset_dir.glob("*.nc")):
        with open_netcdf(path) as dataset:
            names = spatial_variables(dataset)
        for name in names:
            rank = (0 if path.stem == name else 1, len(names), str(path))
            if name not in candidates or rank < candidates[name][0]:
                candidates[name] = (rank, path)
    return {name: path for name, (_, path) in candidates.items()}


def load_variable_formula(
    dataset_name: str,
    variable_name: str,
    config_dir: Path = Path("config/datasets"),
) -> str | None:
    """Load an index formula from its consuming project's dataset configuration."""
    config_path = config_dir / f"{dataset_name}.yaml"
    if not config_path.is_file():
        return None

    config = yaml.safe_load(config_path.read_text()) or {}
    if not isinstance(config, dict):
        raise TypeError(f"{config_path}: expected a YAML mapping")
    indices = config.get("indices") or {}
    if not isinstance(indices, dict):
        raise TypeError(f"{config_path}: 'indices' must be a mapping")
    spec = indices.get(variable_name)
    if spec is None:
        return None
    if not isinstance(spec, dict):
        raise TypeError(f"{config_path}: index {variable_name!r} must be a mapping")
    formula = spec.get("formula")
    if formula is None:
        return None
    if not isinstance(formula, str):
        raise TypeError(f"{config_path}: formula for index {variable_name!r} must be a string")
    if not formula.strip():
        raise ValueError(
            f"{config_path}: formula for index {variable_name!r} must be a non-empty string"
        )
    return formula


def load_variable_description(
    dataset_name: str,
    variable_name: str,
    config_dir: Path = Path("config/datasets"),
) -> str | None:
    """Load a variable description from its dataset config: indices first, then output.descriptions."""
    config_path = config_dir / f"{dataset_name}.yaml"
    if not config_path.is_file():
        return None

    config = yaml.safe_load(config_path.read_text()) or {}
    if not isinstance(config, dict):
        raise TypeError(f"{config_path}: expected a YAML mapping")
    indices = config.get("indices") or {}
    if not isinstance(indices, dict):
        raise TypeError(f"{config_path}: 'indices' must be a mapping")
    index_spec = indices.get(variable_name)
    description = index_spec.get("description") if isinstance(index_spec, dict) else None
    if description is None:
        output = config.get("output") or {}
        if not isinstance(output, dict):
            raise TypeError(f"{config_path}: 'output' must be a mapping")
        descriptions = output.get("descriptions") or {}
        if not isinstance(descriptions, dict):
            raise TypeError(f"{config_path}: 'output.descriptions' must be a mapping")
        description = descriptions.get(variable_name)
    if description is None:
        return None
    if not isinstance(description, str):
        raise TypeError(f"{config_path}: description for {variable_name!r} must be a string")
    if not description.strip():
        raise ValueError(f"{config_path}: description for {variable_name!r} must be non-empty")
    return description


def load_dataset_timeline(
    dataset_name: str,
    config_dir: Path = Path("config/datasets"),
) -> Timeline | None:
    """Load the timeline named by a dataset configuration, if it names one."""
    config_path = config_dir / f"{dataset_name}.yaml"
    if not config_path.is_file():
        return None
    config = yaml.safe_load(config_path.read_text()) or {}
    if not isinstance(config, dict):
        raise TypeError(f"{config_path}: expected a YAML mapping")
    timeline_name = config.get("timeline")
    if not isinstance(timeline_name, str) or not timeline_name:
        return None
    return load_timeline(timeline_name)


def load_run_metadata(dataset_dir: Path) -> dict | None:
    """Load the run record written next to a dataset's products, if present."""
    path = dataset_dir / "run_metadata.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise TypeError(f"{path}: expected a JSON object")
    return data


def find_valid_count_product(product: Path) -> Path | None:
    """Find the sibling valid-observation count file for a temporal product."""
    if product.name == "n_valid.nc":
        return None
    count_product = product.with_name("n_valid.nc")
    return count_product if count_product.is_file() else None


def find_scene_count_product(product: Path) -> Path | None:
    """Find the sibling monthly source-observation count file."""
    if product.name == "n_images.nc":
        return None
    count_product = product.with_name("n_images.nc")
    return count_product if count_product.is_file() else None


def matching_count_slice(
    dataset: xr.Dataset, variable: str, time_value: object
) -> xr.DataArray | None:
    """Load a count raster matching one product timestamp, if present."""
    if variable not in dataset.data_vars:
        raise ValueError(f"count file has no {variable!r} data variable")
    data = dataset[variable]
    time_dim = next((name for name in ("t", "time") if name in data.dims), None)
    if time_dim is None:
        return None
    matches = np.flatnonzero(dataset[time_dim].values == time_value)
    if matches.size > 1:
        raise ValueError(f"multiple valid-observation slices match {time_value}")
    if matches.size == 0:
        return None
    return data.isel({time_dim: int(matches[0])}).load()


def count_range(values: np.ndarray) -> tuple[float, float] | None:
    """Return the (min, max) of the finite counts, or None when no pixel has one."""
    finite_values = np.asarray(values)[np.isfinite(values)]
    if finite_values.size == 0:
        return None
    return float(finite_values.min()), float(finite_values.max())


def parse_legend(raw: str | None) -> dict[int, str] | None:
    """Parse a ``code=label;...`` legend attribute, or None when there is none."""
    if not raw:
        return None
    return {int(code): label for code, label in (item.split("=", 1) for item in raw.split(";"))}


def categorical_variables(dataset_dir: Path) -> dict[str, tuple[Path, dict[int, str]]]:
    """Spatial variables carrying a ``legend`` attribute, with their file and class names."""
    result: dict[str, tuple[Path, dict[int, str]]] = {}
    for path in sorted(dataset_dir.glob("*.nc")):
        with open_netcdf(path) as dataset:
            for name, data in dataset.data_vars.items():
                if spatial_coordinates(data) is None:
                    continue
                legend = parse_legend(data.attrs.get("legend"))
                if legend:
                    result[name] = (path, legend)
    return result


def time_index(values: np.ndarray, chosen: object) -> int:
    days = np.asarray(values).astype("datetime64[D]")
    if days.size == 1:
        # A lone slice (e.g. a one-month snapshot) has no date choice to make.
        return 0
    matches = np.flatnonzero(days == np.datetime64(chosen, "D"))
    if matches.size == 1:
        return int(matches[0])
    # Annual products (PRICOS, its season counts) sit on 1 January steps that no weekly or
    # monthly timeline contains; resolve the chosen date to its season year instead.
    if days.size and np.all(days == days.astype("datetime64[Y]")):
        season = np.flatnonzero(days.astype("datetime64[Y]") == np.datetime64(chosen, "Y"))
        if season.size == 1:
            return int(season[0])
    # Near match: backend period labels can sit a few days off the timeline's period start
    # (e.g. openEO labels the first 2016 week 2015-12-27 while the timeline starts 2016-01-01).
    # Labels are period starts, so the containing period is the last label at or before the date.
    unique_days = np.unique(days)
    step = np.median(np.diff(unique_days).astype("timedelta64[D]").astype(float)) if unique_days.size > 1 else 1.0
    target = np.datetime64(chosen, "D")
    past = np.flatnonzero(days <= target)
    if past.size:
        candidate = int(past[np.argmax(days[past])])
        if float((target - days[candidate]).astype("timedelta64[D]").astype(float)) <= step:
            return candidate
    distance = np.abs((days - target).astype("timedelta64[D]").astype(float))
    nearest = int(np.argmin(distance))
    if distance[nearest] <= max(step / 2, 1.0):
        return nearest
    raise ValueError(f"no slice for {chosen}")


def date_options(anchor: Path) -> list:
    """Dates offered by the picker: the product's own time axis first, the timeline as a fallback.

    The timeline is a plan; the backend may label periods slightly differently (a weekly
    product starting on 2015-12-27 while the timeline starts 2016-01-01), so the files win.
    """
    for path in discover_dataset_variables(anchor).values():
        with open_netcdf(path) as dataset:
            for name in ("t", "time"):
                if name in dataset.coords:
                    dates = np.unique(dataset[name].values.astype("datetime64[D]"))
                    if not dates.size:
                        continue
                    variable = path.stem if path.stem in dataset.data_vars else next(
                        (v for v in dataset.data_vars if name in dataset[v].dims), None)
                    if variable is not None:
                        data = dataset[variable]
                        axes = tuple(data.get_axis_num(dim) for dim in data.dims if dim != name)
                        has_data = np.isfinite(data.values).any(axis=axes) if axes else np.isfinite(data.values)
                        with_data = dates[has_data]
                        if with_data.size:
                            return with_data.tolist()
                    return dates.tolist()
    timeline = load_dataset_timeline(anchor.name)
    return list(expected_period_starts(timeline)) if timeline is not None else []


def spatial_coordinates(data: xr.DataArray) -> tuple[str, str] | None:
    """Return the one-dimensional spatial coordinate names for a raster."""
    x_name = next(
        (
            name
            for name in _X_COORDINATES
            if name in data.dims and name in data.coords and data[name].ndim == 1
        ),
        None,
    )
    y_name = next(
        (
            name
            for name in _Y_COORDINATES
            if name in data.dims and name in data.coords and data[name].ndim == 1
        ),
        None,
    )
    if x_name is None or y_name is None:
        return None
    return x_name, y_name


def spatial_variables(dataset: xr.Dataset) -> list[str]:
    """Return data-variable names with one-dimensional spatial coordinates."""
    return [
        name
        for name, data in dataset.data_vars.items()
        if spatial_coordinates(data) is not None
    ]
