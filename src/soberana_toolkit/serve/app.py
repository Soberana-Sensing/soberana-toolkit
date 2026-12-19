"""Streamlit browser for NetCDF products under ``data/derived``."""

import os
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.colors
import plotly.graph_objects as go
import rioxarray  # noqa: F401
import streamlit as st
import xarray as xr

from soberana_toolkit.serve.catalog import (
    NETCDF_LOCK,
    categorical_variables,
    discover_dataset_variables,
    discover_datasets,
    load_dataset_timeline,
    load_run_metadata,
    load_variable_description,
    matching_count_slice,
    open_netcdf,
    parse_legend,
    spatial_coordinates,
    spatial_variables,
)
from soberana_toolkit.serve.statistics import (
    ALL_PIXELS,
    SCL_CLASS_STYLES,
    all_pixel_series,
    categorical_class_fractions,
    fractional_class_statistics,
)
from soberana_toolkit.serve.variogram import (
    DIRECTIONS,
    VariogramFit,
    empirical_variogram,
    fit_variogram,
    model_gamma,
    sample_pairs,
)
from soberana_toolkit.serve.variogram import (
    MODELS as VARIOGRAM_MODELS,
)
from soberana_toolkit.timeline import expected_period_starts

S2_NAME = "s2_l2a_monthly"
S1_NAME = "s1_grd_monthly"
PLOT_COUNTS = (1, 2, 4, 6, 8)
MAX_LAG = 6
TOP_N = 10
PHENOLOGY_MIN_PERIODS = 6
ICON = Path(__file__).with_name("assets") / "favicon.png"


@dataclass(frozen=True)
class Classification:
    """Class layers for one source: fraction rasters or a single categorical map."""

    label: str
    kind: str
    class_files: tuple[tuple[str, Path], ...]
    variable: str | None
    styles: tuple[tuple[str, str, str], ...]
    legend: tuple[tuple[int, str], ...] = ()

    def labels(self) -> dict[str, str]:
        return {key: label for key, label, _ in self.styles}

    def signatures(self) -> tuple:
        """Hashable file stamps used as cache keys."""
        if self.kind == "categorical":
            path = self.class_files[0][1]
            stat = path.stat()
            return ((str(path), self.variable, stat.st_mtime_ns, stat.st_size),)
        return tuple(
            (key, str(path), path.stat().st_mtime_ns, path.stat().st_size)
            for key, path in self.class_files
        )


def _categorical_styles(legend: dict[int, str]) -> tuple[tuple[str, str, str], ...]:
    palette = plotly.colors.qualitative.Alphabet
    return tuple(
        (str(code), label, palette[index % len(palette)])
        for index, (code, label) in enumerate(sorted(legend.items()))
    )


def _classifications(
    datasets: list[Path], selection: dict[Path, tuple[str, ...]]
) -> list[Classification]:
    """Class sources under ``data/derived``: SCL fractions, then categorical maps.

    Binary 0/1 masks such as ``channel_mask`` or ``*_valid`` are layers, not
    land-cover classes, so they are left out of the class sources.
    """
    result = []
    s2 = next((path for path in datasets if path.name == S2_NAME), None)
    s2_files = discover_dataset_variables(s2) if s2 else {}
    s2_selected = set(selection.get(s2, ())) if s2 else set()
    scl_files = tuple(
        (name, s2_files[name])
        for name in SCL_CLASS_STYLES
        if name in s2_files and name in s2_selected
    )
    if scl_files:
        result.append(
            Classification(
                label="SCL",
                kind="fractions",
                class_files=scl_files,
                variable=None,
                styles=tuple(
                    (name, *SCL_CLASS_STYLES[name]) for name, _ in scl_files
                ),
            )
        )
    for dataset in datasets:
        found = {
            name: value
            for name, value in categorical_variables(dataset).items()
            if name in selection.get(dataset, ())
            and set(value[1]) != {0, 1}
        }
        for name, (path, legend) in found.items():
            label = dataset.name if len(found) == 1 else f"{dataset.name} · {name}"
            result.append(
                Classification(
                    label=label,
                    kind="categorical",
                    class_files=((name, path),),
                    variable=name,
                    styles=_categorical_styles(legend),
                    legend=tuple(sorted(legend.items())),
                )
            )
    return result


@st.cache_data(show_spinner="Calculating class statistics...")
def _cached_class_statistics(
    product_path: str,
    variable: str,
    product_signature: tuple[int, int],
    kind: str,
    source_signatures: tuple,
    class_styles: tuple[tuple[str, str, str], ...],
    time_index: int | None,
    include_histograms: bool,
) -> dict:
    with NETCDF_LOCK, ExitStack() as stack:
        product = stack.enter_context(xr.open_dataset(product_path, decode_coords="all"))
        if variable not in product.data_vars:
            raise ValueError(f"{product_path}: missing {variable!r} data variable")
        if kind == "categorical":
            class_path, class_variable, _, _ = source_signatures[0]
            class_dataset = stack.enter_context(
                xr.open_dataset(class_path, decode_coords="all")
            )
            if class_variable not in class_dataset.data_vars:
                raise ValueError(f"{class_path}: missing {class_variable!r} data variable")
            class_data = categorical_class_fractions(
                class_dataset[class_variable],
                {int(key): label for key, label, _ in class_styles},
            )
        else:
            class_data = {}
            for class_name, class_path, _, _ in source_signatures:
                class_dataset = stack.enter_context(
                    xr.open_dataset(class_path, decode_coords="all")
                )
                if class_name not in class_dataset.data_vars:
                    raise ValueError(f"{class_path}: missing {class_name!r} data variable")
                class_data[class_name] = class_dataset[class_name]
        return fractional_class_statistics(
            product[variable],
            class_data,
            class_styles={key: (label, color) for key, label, color in class_styles},
            time_index=time_index,
            include_histograms=include_histograms,
        )


@st.cache_data(show_spinner="Calculating all-pixel series...")
def _cached_all_pixel_series(
    product_path: str, variable: str, product_signature: tuple[int, int]
) -> tuple[list[str], np.ndarray]:
    with open_netcdf(product_path) as dataset:
        return all_pixel_series(dataset[variable])


@st.cache_data(show_spinner=False)
def _has_finite_values(path: str, variable: str, signature: tuple[int, int]) -> bool:
    with open_netcdf(path) as dataset:
        return bool(np.isfinite(dataset[variable].values).any())


@st.cache_data(show_spinner=False)
def _is_temporal(path: str, variable: str, signature: tuple[int, int]) -> bool:
    with open_netcdf(path) as dataset:
        data = dataset[variable]
        time_dim = _time_dim(data)
        return time_dim is not None and data.sizes[time_dim] > 1


def _temporal_variables(files: dict[str, Path]) -> list[str]:
    result = []
    for name in sorted(files):
        stat = files[name].stat()
        if _is_temporal(str(files[name]), name, (stat.st_mtime_ns, stat.st_size)):
            result.append(name)
    return result


def _usable_variables(
    files: dict[str, Path], allowed: tuple[str, ...] | None = None
) -> list[str]:
    """Variables with at least one finite value in any period; all-nodata ones are hidden."""
    allowed = set(files) if allowed is None else set(allowed)
    usable = []
    for name in sorted(files):
        if name not in allowed:
            continue
        path = files[name]
        stat = path.stat()
        if _has_finite_values(str(path), name, (stat.st_mtime_ns, stat.st_size)):
            usable.append(name)
    return usable


def _timeseries_variables(
    files: dict[str, Path], allowed: tuple[str, ...] | None = None
) -> list[str]:
    """Usable temporal variables; SCL fractions and static rasters are not series."""
    return [
        name
        for name in _usable_variables(files, allowed)
        if name not in SCL_CLASS_STYLES and name in _temporal_variables(files)
    ]


def _timeseries_datasets(
    datasets: list[Path], selection: dict[Path, tuple[str, ...]]
) -> list[Path]:
    """Datasets offering at least one selected temporal variable."""
    return [
        path
        for path in datasets
        if _timeseries_variables(discover_dataset_variables(path), selection.get(path))
    ]


def _time_dim(data: xr.DataArray) -> str | None:
    return next((name for name in ("t", "time") if name in data.dims), None)


def _time_index(values: np.ndarray, chosen: object) -> int:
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
    raise ValueError(f"no slice for {chosen}")


def _select_slice(path: Path, variable: str, chosen: object) -> xr.DataArray:
    with open_netcdf(path) as dataset:
        if variable not in spatial_variables(dataset):
            raise ValueError(f"{variable} is not a spatial raster")
        data = dataset[variable]
        axes = spatial_coordinates(data)
        if axes is None:
            raise ValueError(f"Could not identify spatial coordinates for {variable}.")
        x_name, y_name = axes
        time_dim = _time_dim(data)
        slice_date = None
        if time_dim is not None:
            if data.sizes[time_dim] == 1:
                slice_date = str(
                    np.asarray(data[time_dim].values).astype("datetime64[D]")[0]
                )
            data = data.isel(
                {time_dim: _time_index(data[time_dim].values, chosen)}, drop=True
            )
        for dim in [dim for dim in data.dims if dim not in (x_name, y_name)]:
            if data.sizes[dim] != 1:
                raise ValueError(f"unsupported non-spatial dimension {dim!r}")
            data = data.isel({dim: 0}, drop=True)
        result = data.transpose(y_name, x_name).load()
        if slice_date is not None:
            result.attrs["slice_date"] = slice_date
        return result


def _count_slice(count_path: Path, chosen: object) -> xr.DataArray | None:
    with open_netcdf(count_path) as dataset:
        return matching_count_slice(dataset, count_path.stem, np.datetime64(chosen, "ns"))


def _category_legend(data: xr.DataArray) -> dict[int, str] | None:
    """Class names from a ``code=label;...`` legend attribute, or None for continuous data."""
    return parse_legend(data.attrs.get("legend"))


def _class_labels(
    values: np.ndarray, codes: list[int], categories: dict[int, str]
) -> np.ndarray:
    """Per-pixel class names for hover text; unlisted codes and NaN read as "no data"."""
    labels = np.full(values.shape, "no data", dtype=object)
    finite = np.isfinite(values)
    span = codes[-1] - codes[0] + 1
    if span > 0 and span <= 4096:
        lookup = np.full(span, "no data", dtype=object)
        for code in codes:
            lookup[code - codes[0]] = categories[code]
        labels[finite] = lookup[values[finite].astype(int) - codes[0]]
        return labels
    if finite.any():
        names = {code: categories[code] for code in codes}
        labels[finite] = np.vectorize(
            lambda value: names.get(int(value), "no data"), otypes=[object]
        )(values[finite])
    return labels


def _categorical_heatmap(
    data: xr.DataArray, title: str, categories: dict[int, str]
) -> go.Figure:
    x_name, y_name = data.dims[1], data.dims[0]
    codes = sorted(categories)
    palette = plotly.colors.qualitative.Set3
    lower, upper = codes[0] - 0.5, codes[-1] + 0.5
    band_colors = {code: palette[index % len(palette)] for index, code in enumerate(codes)}
    stops = []
    for code in range(codes[0], codes[-1] + 1):
        color = band_colors.get(code, "#ffffff")
        start = (code - 0.5 - lower) / (upper - lower)
        end = (code + 0.5 - lower) / (upper - lower)
        stops += [[start, color], [end, color]]
    values = np.asarray(data.values)
    labels = _class_labels(values, codes, categories)
    figure = go.Figure(
        go.Heatmap(
            x=data[x_name].values,
            y=data[y_name].values,
            z=values,
            zmin=lower,
            zmax=upper,
            colorscale=stops,
            customdata=labels,
            colorbar={
                "title": "",
                "tickmode": "array",
                "tickvals": codes,
                "ticktext": [categories[code] for code in codes],
                "thickness": 18,
            },
            hovertemplate=(
                f"{x_name}=%{{x}}<br>{y_name}=%{{y}}<br>%{{customdata}}<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        title=title,
        xaxis_title=x_name,
        yaxis_title=y_name,
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
    )
    figure.update_yaxes(scaleanchor="x", scaleratio=1)
    return figure


def _heatmap(
    data: xr.DataArray,
    title: str,
    colorbar: str,
    stretch: bool,
    colorscale: str = "Viridis",
    limits: tuple[float, float] | None = None,
) -> go.Figure:
    categories = _category_legend(data)
    if categories:
        return _categorical_heatmap(data, title, categories)
    x_name, y_name = data.dims[1], data.dims[0]
    values = np.asarray(data.values)
    zmin, zmax = limits if limits is not None else (None, None)
    if stretch and limits is None and np.isfinite(values).any():
        finite = values[np.isfinite(values)]
        lower, upper = np.percentile(finite, (2, 98))
        if lower == upper:
            lower, upper = float(finite.min()), float(finite.max())
            if lower == upper:
                lower, upper = lower - 0.5, upper + 0.5
        zmin, zmax = float(lower), float(upper)
    figure = go.Figure(
        go.Heatmap(
            x=data[x_name].values,
            y=data[y_name].values,
            z=values,
            zmin=zmin,
            zmax=zmax,
            colorscale=colorscale,
            colorbar={"title": colorbar},
            hovertemplate=f"{x_name}=%{{x}}<br>{y_name}=%{{y}}<br>%{{z}}<extra></extra>",
        )
    )
    figure.update_layout(
        title=title,
        xaxis_title=x_name,
        yaxis_title=y_name,
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
    )
    figure.update_yaxes(scaleanchor="x", scaleratio=1)
    return figure


_VARIOGRAM_LABELS = {
    "spherical": "Spherical",
    "exponential": "Exponential",
    "gaussian": "Gaussian",
    "matern": "Matérn",
}


@st.cache_data(show_spinner="Sampling variogram pairs...")
def _cached_empirical_variogram(
    path: str,
    variable: str,
    signature: tuple[int, int],
    chosen: str,
    max_distance: float,
    n_pairs: int,
    n_bins: int,
    azimuth_deg: float = -1.0,
    tolerance_deg: float = 22.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = _select_slice(Path(path), variable, chosen)
    distances, squared = sample_pairs(
        data,
        max_distance=max_distance,
        n_pairs=n_pairs,
        direction_deg=None if azimuth_deg < 0 else azimuth_deg,
        tolerance_deg=tolerance_deg,
    )
    return empirical_variogram(
        distances, squared, max_distance=max_distance, n_bins=n_bins
    )


def _variogram_figure(
    results: list[dict],
    title: str,
) -> go.Figure:
    palette = plotly.colors.qualitative.Plotly
    figure = go.Figure()
    for index, result in enumerate(results):
        fit: VariogramFit = result["fit"]
        color = palette[index % len(palette)]
        prefix = f"{result['direction']} " if result["direction"] else ""
        curve_h = np.linspace(0.0, float(result["lags"].max()) * 1.05, 200)
        curve = model_gamma(curve_h, fit.model, fit.nugget, fit.sill, fit.range, fit.nu)
        figure.add_trace(
            go.Scatter(
                x=curve_h,
                y=curve,
                mode="lines",
                name=f"{prefix}fitted {_VARIOGRAM_LABELS[fit.model]}",
                line={"color": color, "width": 2},
            )
        )
        figure.add_trace(
            go.Scatter(
                x=result["lags"],
                y=result["gamma"],
                mode="markers",
                name=f"{prefix}empirical",
                marker={"size": 9, "color": color},
                hovertemplate="Lag %{x:.0f}<br>Semivariance %{y:.4g}"
                "<br>%{customdata} pairs<extra></extra>",
                customdata=result["counts"],
            )
        )
    figure.update_layout(
        title=title,
        xaxis_title="Lag distance (map units)",
        yaxis_title="Semivariance",
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
        legend={"orientation": "h", "y": -0.18},
    )
    return figure


def _histogram(data: xr.DataArray, title: str, x_title: str) -> go.Figure:
    values = np.asarray(data.values, dtype=float)
    values = values[np.isfinite(values)]
    figure = go.Figure(go.Histogram(x=values, nbinsx=40, marker_color="#4C78A8"))
    figure.update_layout(
        title=title,
        xaxis_title=x_title,
        yaxis_title="Pixels",
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
        bargap=0.05,
    )
    return figure


_SIGNED_INDEXES = frozenset({"NDVI", "MNDWI", "NDWI", "NDMI", "NDCI"})
_UNIT_VARIABLES = frozenset({"prico", "paddy"})


def _valid_range(variable: str, data: xr.DataArray) -> tuple[float, float] | None:
    """Possible value range from the variable attribute or the known index family."""
    declared = data.attrs.get("valid_range")
    if declared is not None and len(declared) == 2:
        return float(declared[0]), float(declared[1])
    if variable in _SIGNED_INDEXES:
        return -1.0, 1.0
    if variable in _UNIT_VARIABLES or variable.startswith(("scl_", "dw_", "wetness")):
        return 0.0, 1.0
    return None


def _mask_outside_range(data: xr.DataArray, bounds: tuple[float, float]) -> tuple[xr.DataArray, int]:
    """Set values outside bounds to NaN; return the slice and the number of masked pixels."""
    lower, upper = bounds
    values = np.asarray(data.values, dtype=float)
    bad = np.isfinite(values) & ((values < lower) | (values > upper))
    masked = data.where(~bad)
    masked.attrs = data.attrs
    return masked, int(bad.sum())


def _clipped_pixel_count(path: Path, variable: str, chosen: object) -> int | None:
    """Read the per-season clipping count stored by a generator, if present."""
    with open_netcdf(path) as dataset:
        counts = dataset[variable].attrs.get("clipped_pixels")
        if counts is None:
            return None
        time_dim = _time_dim(dataset[variable])
        index = _time_index(dataset[time_dim].values, chosen) if time_dim else 0
    return int(np.atleast_1d(np.asarray(counts, dtype=int))[index])


def _season_count(path: Path, variable: str, chosen: object) -> int | None:
    """Read a one-value-per-season diagnostic variable, if the generator wrote one."""
    with open_netcdf(path) as dataset:
        if variable not in dataset.data_vars:
            return None
        data = dataset[variable]
        time_dim = _time_dim(data)
        index = _time_index(data[time_dim].values, chosen) if time_dim else 0
        return int(data.values[index])


def _date_options(anchor: Path) -> list:
    timeline = load_dataset_timeline(anchor.name)
    periods = expected_period_starts(timeline) if timeline is not None else None
    if periods:
        return list(periods)
    for path in discover_dataset_variables(anchor).values():
        with open_netcdf(path) as dataset:
            for name in ("t", "time"):
                if name in dataset.coords:
                    return np.unique(dataset[name].values.astype("datetime64[D]")).tolist()
    return []


def _unit_range(values: np.ndarray) -> np.ndarray:
    """Scale to [-1, 1] using the kept values; Tukey 1.5*IQR fence drops outliers first (NaN)."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return np.full(values.shape, np.nan)
    q1, q3 = np.percentile(finite, (25, 75))
    fence = 1.5 * (q3 - q1)
    if fence == 0:  # zero IQR, e.g. mostly-zero shares: dropping the fence exposes the range
        keep = np.isfinite(values)
    else:
        keep = np.isfinite(values) & (values >= q1 - fence) & (values <= q3 + fence)
    scaled = np.full(values.shape, np.nan)
    kept = values[keep]
    if kept.size:
        lo, hi = kept.min(), kept.max()
        scaled[keep] = 0.0 if hi == lo else 2 * (kept - lo) / (hi - lo) - 1
    return scaled


def _on_same_lattice(a: np.ndarray, b: np.ndarray) -> bool:
    """True when both coordinate sets sit on one pixel lattice, possibly with different extents."""
    if a.size < 2 or b.size < 2:
        return a.size == b.size
    step = abs(a[1] - a[0])
    if step == 0:
        return bool(np.allclose(a, a[0]) and np.allclose(b, a[0]))
    # Compare step counts with a tolerance: float subtraction makes .05-degree steps land
    # just short of an integer, and a modulo test then rejects the grid against itself.
    a_steps = (a - a[0]) / step
    b_steps = (b - a[0]) / step
    return bool(
        np.allclose(a_steps, np.round(a_steps), atol=1e-6, rtol=0)
        and np.allclose(b_steps, np.round(b_steps), atol=1e-6, rtol=0)
    )


def _paired_values(
    x_path: Path,
    x_variable: str,
    y_path: Path,
    y_variable: str,
    chosen: object,
    scale: bool = True,
    mask: xr.DataArray | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    x = _select_slice(x_path, x_variable, chosen)
    y = _select_slice(y_path, y_variable, chosen)
    if not (_on_same_lattice(x.x.values, y.x.values) and _on_same_lattice(x.y.values, y.y.values)):
        raise ValueError(
            f"{x_variable} and {y_variable} are on different pixel grids; "
            "they cannot be compared pixel by pixel."
        )
    if mask is not None and not (
        _on_same_lattice(mask.x.values, x.x.values)
        and _on_same_lattice(mask.y.values, x.y.values)
    ):
        raise ValueError(
            "the selected class map is on a different pixel grid from the compared variables."
        )
    if mask is None:
        x, y = xr.align(x, y, join="inner")
    else:
        x, y, mask = xr.align(x, y, mask, join="inner")
    if x.size == 0:
        raise ValueError(f"{x_variable} and {y_variable} share no pixels.")
    x_raw = np.asarray(x.values, dtype=float).ravel()
    y_raw = np.asarray(y.values, dtype=float).ravel()
    if mask is not None:
        selected = np.asarray(mask.values, dtype=bool).ravel()
        x_raw = x_raw[selected]
        y_raw = y_raw[selected]
    if scale:
        both_finite = np.isfinite(x_raw) & np.isfinite(y_raw)
        x_used = _unit_range(x_raw)
        y_used = _unit_range(y_raw)
        keep = np.isfinite(x_used) & np.isfinite(y_used)
        removed = int(both_finite.sum() - keep.sum())
    else:
        # No scaling: compare the stored values as-is, no outlier removal.
        keep = np.isfinite(x_raw) & np.isfinite(y_raw)
        x_used, y_used = x_raw, y_raw
        removed = 0
    return x_used[keep], y_used[keep], removed


def _data_span(values: np.ndarray, pad: float = 0.03) -> tuple[float, float]:
    """Min/max of finite values with a small margin; [0, 1] when nothing is finite."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0, 1.0
    lo, hi = float(finite.min()), float(finite.max())
    if lo == hi:
        return lo - 0.5, hi + 0.5
    margin = (hi - lo) * pad
    return lo - margin, hi + margin


def _pair_statistics(x: np.ndarray, y: np.ndarray) -> dict | None:
    if x.size < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    slope, intercept = np.polyfit(x, y, 1)
    return {
        "n": int(x.size),
        "pearson": float(np.corrcoef(x, y)[0, 1]),
        "spearman": float(pd.Series(x).corr(pd.Series(y), method="spearman")),
        "slope": float(slope),
        "intercept": float(intercept),
    }


def _class_series(
    product_path: str,
    variable: str,
    signature: tuple[int, int],
    classification: Classification,
    class_name: str,
) -> tuple[list, np.ndarray]:
    if class_name == ALL_PIXELS:
        return _cached_all_pixel_series(product_path, variable, signature)
    stats = _cached_class_statistics(
        product_path, variable, signature,
        classification.kind, classification.signatures(), classification.styles,
        time_index=None, include_histograms=False,
    )
    medians = [np.nan if v is None else float(v) for v in stats["classes"][class_name]["medians"]]
    return stats["times"], np.asarray(medians, dtype=float)


def _class_codes(
    classification: Classification, chosen: object
) -> xr.DataArray:
    """Zero-based class index per pixel, -1 where no class applies.

    Categorical maps match the code. Fraction sources assign each pixel to the
    class with the largest fraction, so classes partition the pixels.
    """
    keys = [key for key, _, _ in classification.styles]
    if classification.kind == "categorical":
        path = classification.class_files[0][1]
        raw = _select_slice(path, classification.variable, chosen)
        codes = np.full(raw.shape, -1, dtype=int)
        values = np.asarray(raw.values)
        for index, key in enumerate(keys):
            codes[values == float(key)] = index
        return raw.copy(data=codes)
    slices = []
    for key, path in classification.class_files:
        values = _select_slice(path, key, chosen)
        x_name, y_name = spatial_coordinates(values)
        slices.append(values.sortby(y_name).sortby(x_name))
    fractions = xr.concat(slices, dim="class_id").assign_coords(class_id=keys)
    filled = fractions.fillna(-1.0)
    best = filled.idxmax("class_id").where(filled.max("class_id") > 0)
    codes = np.full(best.shape, -1, dtype=int)
    best_values = np.asarray(best.values)
    for index, key in enumerate(keys):
        codes[best_values == key] = index
    return best.copy(data=codes)


def _class_mask(
    classification: Classification, class_name: str, chosen: object
) -> xr.DataArray:
    """True where a pixel belongs to ``class_name``."""
    keys = [key for key, _, _ in classification.styles]
    return _class_codes(classification, chosen) == keys.index(class_name)


def _month_anomalies(times: list, values: np.ndarray) -> np.ndarray:
    months = np.array([int(str(t)[5:7]) for t in times])
    anomalies = np.full(values.shape, np.nan)
    for month in np.unique(months):
        index = months == month
        finite = index & np.isfinite(values)
        if finite.any():
            anomalies[index] = values[index] - np.median(values[finite])
    return anomalies


def _phenology_dataframe(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Year": row["year"],
                "Periods": row["periods"],
                "SOS": row["sos"],
                "POS": row["pos"],
                "EOS": row["eos"],
                "LOS (days)": row["los"],
                "Peak": row["peak"],
                "Note": row["note"],
            }
            for row in rows
        ]
    )


def _phenology_figure(
    times: list, values: np.ndarray, rows: list[dict], title: str
) -> go.Figure:
    figure = go.Figure(
        go.Scatter(
            x=times,
            y=values,
            mode="lines+markers",
            name="class median",
            line={"color": "#4C78A8"},
        )
    )
    for key, label, color, symbol in (
        ("sos", "SOS", "#54A24B", "triangle-up"),
        ("pos", "POS", "#E45756", "diamond"),
        ("eos", "EOS", "#F58518", "triangle-down"),
    ):
        pairs = [
            (row[key], row[f"{key}_value"])
            for row in rows
            if row[key] is not None and row[f"{key}_value"] is not None
        ]
        if pairs:
            figure.add_trace(
                go.Scatter(
                    x=[date for date, _ in pairs],
                    y=[value for _, value in pairs],
                    mode="markers",
                    name=label,
                    marker={"color": color, "symbol": symbol, "size": 11},
                )
            )
    figure.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title="Vegetation index",
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
    )
    figure.update_xaxes(type="date")
    return figure


def _lag_correlations(x: np.ndarray, y: np.ndarray, max_lag: int = MAX_LAG) -> list[tuple]:
    """Pearson r when x leads y by each lag, with the number of paired months."""
    rows = []
    for lag in range(max_lag + 1):
        a, b = x[: max(x.size - lag, 0)], y[lag:]
        keep = np.isfinite(a) & np.isfinite(b)
        metrics = _pair_statistics(a[keep], b[keep])
        rows.append((lag, None if metrics is None else metrics["pearson"], int(keep.sum())))
    return rows


def _ranked_lag_pairs(
    series: dict[str, tuple[tuple, np.ndarray]], max_lag: int = MAX_LAG, top_n: int = TOP_N
) -> dict[int, list[dict]]:
    """Top pairs per lag, ranked by |r|; lag 0 is undirected, lags 1+ are directed."""
    ranked: dict[int, list[dict]] = {lag: [] for lag in range(max_lag + 1)}
    labels = list(series)
    for index, x_label in enumerate(labels):
        for y_label in labels[index + 1:]:
            x_times, x_values = series[x_label]
            y_times, y_values = series[y_label]
            if x_times != y_times:
                continue
            for lag, r, months in _lag_correlations(x_values, y_values, max_lag):
                if r is not None:
                    ranked[lag].append(_pair_row(x_label, y_label, months, r))
            for lag, r, months in _lag_correlations(y_values, x_values, max_lag):
                if lag and r is not None:
                    ranked[lag].append(_pair_row(y_label, x_label, months, r))
    for lag, rows in ranked.items():
        rows.sort(key=lambda row: abs(row["Pearson r"]), reverse=True)
        del rows[top_n:]
    return ranked


def _pair_row(x_label: str, y_label: str, months: int, r: float) -> dict:
    return {
        "X (leads)": x_label,
        "Y": y_label,
        "Months": months,
        "Pearson r": round(r, 3),
    }


def _series_candidates(
    datasets: list[Path], selection: dict[Path, tuple[str, ...]]
) -> tuple:
    candidates = []
    for product in datasets:
        files = discover_dataset_variables(product)
        for variable in _timeseries_variables(files, selection.get(product)):
            path = files[variable]
            stat = path.stat()
            candidates.append(
                (product.name, variable, str(path), stat.st_mtime_ns, stat.st_size)
            )
    return tuple(candidates)


@st.cache_data(show_spinner="Ranking time-series pairs...")
def _cached_ranked_lag_pairs(
    candidates: tuple,
    classification: Classification,
    class_name: str,
    mode: str,
    max_lag: int = MAX_LAG,
    top_n: int = TOP_N,
) -> dict[int, list[dict]]:
    series = {}
    for dataset_name, variable, path, mtime, size in candidates:
        try:
            times, values = _class_series(
                path, variable, (mtime, size), classification, class_name
            )
        except (KeyError, ValueError):
            continue
        if mode == "Anomaly":
            values = _month_anomalies(times, values)
        series[f"{dataset_name} · {variable}"] = (tuple(times), _unit_range(values))
    return _ranked_lag_pairs(series, max_lag=max_lag, top_n=top_n)


def _find(datasets: list[Path], name: str) -> Path | None:
    return next((path for path in datasets if path.name == name), None)


_PERIOD_LABELS = {
    "day": "daily", "week": "weekly", "dekad": "dekadal", "month": "monthly", "year": "annual",
}


def _composite_caption(dataset_dir: Path) -> str | None:
    """Describe the temporal composite recorded for one dataset, if it has one."""
    metadata = load_run_metadata(dataset_dir) or {}
    temporal = metadata.get("temporal") or {}
    timeline = load_dataset_timeline(dataset_dir.name)
    reducer = temporal.get("reducer")
    period = temporal.get("period") or (timeline.period if timeline else None)
    if temporal.get("intervals"):
        description = f"{reducer} over custom intervals" if reducer else "custom intervals"
    elif period:
        description = " ".join(
            part for part in (_PERIOD_LABELS.get(period, period), reducer) if part
        )
    else:
        return None
    if timeline is not None:
        start, end = str(timeline.start), str(timeline.end)
    else:
        start, end = metadata.get("time_start"), metadata.get("time_end")
    if start and end:
        description += f", {start} to {end}"
    return f"Composite: {description}"


def _product_help(dataset_dir: Path) -> str | None:
    """Describe a product from its run metadata, for hover tooltips."""
    metadata = load_run_metadata(dataset_dir) or {}
    parts = []
    provider = metadata.get("provider")
    if provider:
        parts.append(f"Source: {provider}")
    start, end = metadata.get("time_start"), metadata.get("time_end")
    if start and end:
        parts.append(f"period {start} to {end}")
    acquisition = metadata.get("acquisition_date")
    if acquisition:
        parts.append(f"acquisition {acquisition}")
    grid = metadata.get("grid")
    if grid:
        parts.append(f"grid {grid}")
    return "; ".join(parts) + "." if parts else None


@st.cache_data(show_spinner=False)
def _netcdf_description(
    path: str, variable: str, signature: tuple[int, int]
) -> str | None:
    with open_netcdf(path) as dataset:
        return dataset[variable].attrs.get("description")


def _variable_help(dataset_dir: Path, variable: str, path: Path) -> str | None:
    """Describe a variable from its dataset config, then the NetCDF attribute."""
    description = load_variable_description(dataset_dir.name, variable)
    if description is not None:
        return description
    stat = path.stat()
    return _netcdf_description(
        str(path), variable, (stat.st_mtime_ns, stat.st_size)
    )


def _classification_help(classification: Classification) -> str:
    """Describe the selected class source, for the selectbox help."""
    class_count = len(classification.styles)
    if classification.kind == "fractions":
        return (
            f"{classification.label} fractions: each pixel counts toward every class in "
            f"proportion to its monthly fraction. {class_count} classes are available."
        )
    dataset = classification.class_files[0][1].parent
    metadata = load_run_metadata(dataset) or {}
    details = []
    provider = metadata.get("provider")
    if provider:
        details.append(f"source {provider}")
    acquisition = metadata.get("acquisition_date")
    if acquisition:
        details.append(f"acquisition {acquisition}")
    suffix = f" ({'; '.join(details)})" if details else ""
    return (
        f"Hard categorical map {dataset.name} · {classification.variable}, "
        f"{class_count} classes{suffix}. Each pixel gets one class; pixels outside the map "
        "are ignored."
    )


def _aoi_monthly_paths(datasets: list[Path]) -> list[Path]:
    """Climate AOI tables written beside their native-grid products."""
    return [path / "aoi_monthly.nc" for path in datasets if (path / "aoi_monthly.nc").is_file()]


@st.cache_data(show_spinner=False)
def _load_aoi_monthly(path: str, signature: tuple[int, int]) -> xr.Dataset:
    with open_netcdf(path) as dataset:
        return dataset.load()


_SELECT_ALL = "variables_all"


def _product_key(group: str) -> str:
    return f"variables_product_{group}"


def _variable_key(group: str, variable: str) -> str:
    return f"variables_{group}_{variable}"


def _init_selection(groups: dict[str, tuple[str, ...]]) -> None:
    """Every variable starts selected until the user unticks it."""
    st.session_state.setdefault(_SELECT_ALL, True)
    for group, variables in groups.items():
        st.session_state.setdefault(_product_key(group), True)
        for variable in variables:
            st.session_state.setdefault(_variable_key(group, variable), True)


def _sync_select_all(groups: dict[str, tuple[str, ...]]) -> None:
    st.session_state[_SELECT_ALL] = all(
        st.session_state.get(_variable_key(group, variable), True)
        for group, variables in groups.items()
        for variable in variables
    )


def _select_all_changed(groups: dict[str, tuple[str, ...]]) -> None:
    checked = st.session_state[_SELECT_ALL]
    for group, variables in groups.items():
        st.session_state[_product_key(group)] = checked
        for variable in variables:
            st.session_state[_variable_key(group, variable)] = checked


def _product_changed(group: str, groups: dict[str, tuple[str, ...]]) -> None:
    checked = st.session_state[_product_key(group)]
    for variable in groups[group]:
        st.session_state[_variable_key(group, variable)] = checked
    _sync_select_all(groups)


def _variable_changed(group: str, groups: dict[str, tuple[str, ...]]) -> None:
    st.session_state[_product_key(group)] = all(
        st.session_state.get(_variable_key(group, variable), True)
        for variable in groups[group]
    )
    _sync_select_all(groups)


st.set_page_config(page_title="Soberana Toolkit", page_icon=str(ICON), layout="wide")

data_root = Path(os.environ.get("SOBERANA_TOOLKIT_DERIVED", "data/derived"))
if not data_root.is_dir():
    st.error(
        "Derived-data directory not found: "
        f"{data_root}. Run this app from the consuming project root, or set "
        "SOBERANA_TOOLKIT_DERIVED to an absolute derived-data directory."
    )
    st.stop()

datasets = discover_datasets(data_root)
if not datasets:
    st.info(f"No NetCDF products found under {data_root}.")
    st.stop()

anchor = _find(datasets, S2_NAME) or datasets[0]
date_options = _date_options(anchor)
if not date_options:
    st.error(f"No dates found for {anchor.name}.")
    st.stop()

with st.sidebar:
    n_plots = st.radio("Plots", PLOT_COUNTS, horizontal=True, key="n_plots")
    if len(date_options) == 1:
        chosen = date_options[0]
        st.caption(f"Date: {chosen}")
    else:
        chosen = st.select_slider("Date", options=date_options, format_func=str)

    st.divider()
    st.subheader("Variables")
    st.caption("Only checked variables appear anywhere in the analysis below.")
    files_by_product = {path: discover_dataset_variables(path) for path in datasets}
    groups = {
        str(path): tuple(sorted(files_by_product[path])) for path in datasets
    }
    _init_selection(groups)
    st.checkbox(
        "All variables",
        key=_SELECT_ALL,
        on_change=_select_all_changed,
        args=(groups,),
    )
    for path in datasets:
        group = str(path)
        variables = groups[group]
        st.checkbox(
            path.name,
            key=_product_key(group),
            on_change=_product_changed,
            args=(group, groups),
            help=_product_help(path),
        )
        with st.expander(f"Variables ({len(variables)})", expanded=False):
            for variable in variables:
                st.checkbox(
                    variable,
                    key=_variable_key(group, variable),
                    on_change=_variable_changed,
                    args=(group, groups),
                    help=_variable_help(path, variable, files_by_product[path][variable]),
                )

selection = {
    path: tuple(
        variable
        for variable in groups[str(path)]
        if st.session_state.get(_variable_key(str(path), variable), True)
    )
    for path in datasets
}
selection = {path: variables for path, variables in selection.items() if variables}
selected_datasets = [path for path in datasets if path in selection]

st.title("Soberana Toolkit")
composite = _composite_caption(anchor)
if composite:
    st.caption(composite)
st.caption(f"Date: {chosen}")
if not selected_datasets:
    st.info("No variables selected. Tick at least one variable in the sidebar.")
    st.stop()

variogram_source = None
for index in range(n_plots):
    plot_column, histogram_column = st.columns([3, 1])
    data = None
    with plot_column, st.container(border=True):
        product = st.selectbox(
            "Product",
            selected_datasets,
            format_func=lambda path: path.name,
            key=f"product_{index}",
        )
        variable_files = discover_dataset_variables(product)
        variable_names = _usable_variables(variable_files, selection.get(product))
        if not variable_names:
            st.warning(f"No variables with data found in {product.name}.")
            continue
        current = st.session_state.get(f"variable_{index}")
        if current not in variable_names:  # product changed since the widget was stored
            current = variable_names[0]
        description = _variable_help(product, current, variable_files[current])
        variable = st.selectbox(
            "Variable", variable_names, key=f"variable_{index}",
            help=description,
        )
        try:
            data = _select_slice(variable_files[variable], variable, chosen)
        except ValueError as error:
            st.warning(str(error))
            continue
        display_date = data.attrs.get("slice_date", chosen)
        bounds = _valid_range(variable, data)
        clipped = _clipped_pixel_count(variable_files[variable], variable, chosen)
        masked = 0
        if bounds is not None:
            data, masked = _mask_outside_range(data, bounds)
        if index == 0 and np.isfinite(data.values).any():
            variogram_source = (
                variable_files[variable],
                variable,
                f"{variable} — {product.name} — {display_date}",
            )
        if not np.isfinite(data.values).any():
            st.warning(f"No {variable} values for {chosen}.")
            if variable == "prico":
                missing_months = _season_count(
                    variable_files[variable], "missing_ndvi_months", chosen
                )
                if missing_months:
                    st.caption(
                        f"{missing_months} monthly NDVI composites are missing in this season."
                    )
            continue
        units = data.attrs.get("units")
        unit_interval = variable.startswith(("wetness", "dw_"))
        st.plotly_chart(
            _heatmap(
                data,
                f"{variable} — {product.name} — {display_date} — {data.size:,} pixels",
                units or variable,
                stretch=not variable.startswith("wetness"),
                colorscale="Blues" if variable.startswith("wetness") else "Viridis",
                limits=(0, 1) if variable.startswith("wetness") else None,
            ),
            width="stretch",
            key=f"plot_{index}",
        )
        total = max(data.size, 1)
        if bounds is not None:
            st.caption(
                f"{masked:,} of {total:,} pixels ({masked / total:.1%}) outside possible range "
                f"[{bounds[0]:g}, {bounds[1]:g}], masked as NaN."
            )
        if clipped is not None:
            st.caption(
                f"{clipped:,} of {total:,} pixels ({clipped / total:.1%}) had a raw PRICOS outside "
                "[0, 1] and were clipped when the file was generated."
            )
        if variable == "prico":
            masked_fits = [
                (label, count)
                for label, count in (
                    ("NDVI", _season_count(variable_files[variable], "ndvi_masked_pixels", chosen)),
                    ("MNDWI", _season_count(variable_files[variable], "mndwi_masked_pixels", chosen)),
                )
                if count is not None
            ]
            if masked_fits:
                st.caption(
                    "; ".join(
                        f"{count:,} of {total:,} pixels ({count / total:.1%}) had {label} fit values "
                        "outside [-1, 1], masked as NaN"
                        for label, count in masked_fits
                    )
                    + "."
                )
            missing_months = _season_count(
                variable_files[variable], "missing_ndvi_months", chosen
            )
            if missing_months:
                st.caption(f"{missing_months} monthly NDVI composites are missing in this season.")
    if data is not None and np.isfinite(data.values).any():
        with histogram_column, st.container(border=True):
            st.plotly_chart(
                _histogram(data, "Distribution", units or variable),
                width="stretch",
                key=f"histogram_{index}",
            )


climate_paths = _aoi_monthly_paths(datasets)
if climate_paths:
    st.divider()
    st.subheader("Climate series · AOI")
    series = {}
    for path in climate_paths:
        stat = path.stat()
        dataset = _load_aoi_monthly(str(path), (stat.st_mtime_ns, stat.st_size))
        for name in dataset.data_vars:
            series[f"{path.parent.name} · {name}"] = dataset[name]
    choice = st.selectbox("Series", list(series), key="climate_series")
    data = series[choice]
    values = np.asarray(data.values, dtype=float)
    if np.isfinite(values).any():
        months = pd.to_datetime(data.t.values)
        if data.attrs.get("monthly_reducer") == "sum":
            figure = go.Figure(go.Bar(x=months, y=values, marker_color="#4C78A8"))
        else:
            figure = go.Figure(
                go.Scatter(x=months, y=values, mode="lines+markers", line_color="#C44E52")
            )
        figure.update_layout(
            title=f"{choice} · AOI monthly",
            xaxis_title="Month",
            yaxis_title=data.attrs.get("units") or choice,
            margin={"l": 20, "r": 20, "t": 50, "b": 20},
        )
        st.plotly_chart(figure, width="stretch", key="climate_series_plot")
    else:
        st.info(f"No {choice} values in the AOI table.")


st.divider()
st.subheader(f"Valid images per pixel · {chosen}")
count_columns = st.columns(2)
for column, name, label in (
    (count_columns[0], S2_NAME, "Sentinel-2"),
    (count_columns[1], S1_NAME, "Sentinel-1"),
):
    with column:
        product = _find(selected_datasets, name)
        count_paths = sorted(product.glob("n_valid*.nc")) if product else []
        if not count_paths:
            st.info(f"No {label} valid-pixel products ({name}/n_valid*.nc) found.")
            continue
        shown = 0
        for count_path in count_paths:
            try:
                count = _count_slice(count_path, chosen)
            except ValueError as error:
                st.warning(str(error))
                continue
            if count is None or not np.any(np.isfinite(count.values)):
                continue
            shown += 1
            count = count.transpose(*spatial_coordinates(count)[::-1])
            st.plotly_chart(
                _heatmap(
                    count,
                    f"{label} {count_path.stem} — {chosen}",
                    "Valid images",
                    False,
                    colorscale="Blues",
                ),
                width="stretch",
                key=f"count_{name}_{count_path.stem}",
            )
        if not shown:
            st.info(f"No {label} valid pixels for {chosen}.")

st.divider()
s2 = _find(datasets, S2_NAME)
classifications = _classifications(selected_datasets, selection)
classification: Classification | None = None
class_files: dict[str, Path] = {}
class_labels: dict[str, str] = {}
missing_class_names: list[str] = []
if not classifications:
    st.info("No class rasters found under data/derived.")
else:
    classification_labels = [item.label for item in classifications]
    current_label = st.session_state.get("classification")
    if current_label not in classification_labels:
        current_label = classification_labels[0]
    current_classification = next(
        item for item in classifications if item.label == current_label
    )
    chosen_classification = st.selectbox(
        "Classification",
        classification_labels,
        key="classification",
        help=_classification_help(current_classification),
    )
    classification = next(
        item for item in classifications if item.label == chosen_classification
    )
    class_files = dict(classification.class_files)
    class_labels = classification.labels()
    missing_class_names = []
    if classification.kind == "fractions":
        s2_variable_files = discover_dataset_variables(s2) if s2 else {}
        missing_class_names = sorted(
            name for name in SCL_CLASS_STYLES if name not in s2_variable_files
        )
    current_product = st.session_state.get("scl_product")
    if current_product not in selected_datasets:
        current_product = s2 if s2 in selected_datasets else selected_datasets[0]
    scl_product = st.selectbox(
        "Statistics product",
        selected_datasets,
        index=selected_datasets.index(current_product),
        format_func=lambda path: path.name,
        key="scl_product",
        help=_product_help(current_product),
    )
    scl_files = discover_dataset_variables(scl_product)
    scl_options = [
        name
        for name in _usable_variables(scl_files, selection.get(scl_product))
        if name not in class_files
    ]
    if not scl_options:
        st.info(
            f"No variables in {scl_product.name} to compare by {classification.label} class."
        )
    else:
        current_variable = st.session_state.get("scl_variable")
        if current_variable not in scl_options:
            current_variable = scl_options[0]
        variable_help = _variable_help(
            scl_product, current_variable, scl_files[current_variable]
        )
        scl_variable = st.selectbox(
            "Statistics variable", scl_options, key="scl_variable", help=variable_help
        )
        variable_path = scl_files[scl_variable]
        time_index = None
        units = None
        try:
            with open_netcdf(variable_path) as dataset:
                scl_data = dataset[scl_variable]
                units = scl_data.attrs.get("units")
                time_dim = _time_dim(scl_data)
                if time_dim is not None:
                    time_index = _time_index(scl_data[time_dim].values, chosen)
        except ValueError as error:
            st.warning(str(error))
            time_dim = None
        if time_dim is None:
            st.info(
                f"{scl_variable} has no time axis; class comparisons need a temporal variable."
            )
        elif time_index is not None:
            st.subheader(
                f"{scl_variable} by {classification.label} class · {scl_product.name}"
            )
            if classification.kind == "fractions":
                st.caption(
                    "Pixels contribute fractionally according to each monthly SCL fraction from "
                    f"{S2_NAME}—no hard class threshold. Histograms are normalized within each "
                    "class; values beyond the 1st and 99th percentiles are included in the outer "
                    "bins. Time-series lines show fraction-weighted spatial medians, which are "
                    "less sensitive to isolated outliers. Legend support is in fractional pixels."
                )
            else:
                class_variable, class_path = classification.class_files[0]
                st.caption(
                    f"Every pixel contributes to exactly one class from {class_path.name} · "
                    f"{class_variable} ({classification.label}), using the hard categorical map. "
                    "Pixels outside the map are ignored. Histograms are normalized within each "
                    "class; values beyond the 1st and 99th percentiles are included in the outer "
                    "bins. Time-series lines show class medians, which are less sensitive to "
                    "isolated outliers. Support is in pixels."
                )
            if missing_class_names:
                st.warning(
                    "Missing SCL fraction rasters: "
                    + ", ".join(SCL_CLASS_STYLES[name][0] for name in missing_class_names)
                )
            else:
                product_stat = variable_path.stat()
                statistics_args = (
                    str(variable_path),
                    scl_variable,
                    (product_stat.st_mtime_ns, product_stat.st_size),
                    classification.kind,
                    classification.signatures(),
                    classification.styles,
                )
                try:
                    class_stats = _cached_class_statistics(
                        *statistics_args, time_index=None, include_histograms=False
                    )
                    class_histograms = _cached_class_statistics(
                        *statistics_args, time_index=time_index, include_histograms=True
                    )
                except ValueError as error:
                    st.warning(str(error))
                    class_stats = None
                if class_stats is not None:
                    histogram_column, series_column = st.columns(2)
                    with histogram_column:
                        histogram = go.Figure()
                        histogram_trace_count = 0
                        for class_name, stats in class_stats["classes"].items():
                            monthly_histogram = class_histograms["classes"][class_name][
                                "histograms"
                            ][0]
                            if monthly_histogram is None:
                                continue
                            edges = np.asarray(monthly_histogram["edges"])
                            histogram.add_trace(
                                go.Bar(
                                    x=(edges[:-1] + edges[1:]) / 2,
                                    y=monthly_histogram["probability"],
                                    width=np.diff(edges),
                                    name=(
                                        f"{stats['label']} "
                                        f"(support {monthly_histogram['support']:.1f} px)"
                                    ),
                                    marker_color=stats["color"],
                                    opacity=0.55,
                                    hovertemplate=(
                                        f"{scl_variable}=%{{x}}<br>weighted probability="
                                        "%{y:.3f}<extra>%{fullData.name}</extra>"
                                    ),
                                )
                            )
                            histogram_trace_count += 1
                        if histogram_trace_count:
                            histogram.update_layout(
                                title=f"Distribution · {chosen}",
                                xaxis_title=f"{scl_variable}{f' ({units})' if units else ''}",
                                yaxis_title="Weighted probability",
                                barmode="overlay",
                                bargap=0,
                                margin={"l": 20, "r": 20, "t": 50, "b": 20},
                            )
                            st.plotly_chart(histogram, width="stretch", key="scl_histogram")
                        else:
                            st.info(f"No class-weighted values are available for {chosen}.")

                    with series_column:
                        series = go.Figure()
                        for stats in class_stats["classes"].values():
                            series.add_trace(
                                go.Scatter(
                                    x=class_stats["times"],
                                    y=stats["medians"],
                                    mode="lines+markers",
                                    name=stats["label"],
                                    line={"color": stats["color"]},
                                    customdata=stats["support"],
                                    hovertemplate=(
                                        "%{x}<br>class median=%{y:.4g}"
                                        "<br>pixel support=%{customdata:.1f}"
                                        "<extra>%{fullData.name}</extra>"
                                    ),
                                )
                            )
                        series.update_layout(
                            title="Time series · class median",
                            xaxis_title="Month",
                            yaxis_title=f"{scl_variable}{f' ({units})' if units else ''}",
                            margin={"l": 20, "r": 20, "t": 50, "b": 20},
                        )
                        series.update_xaxes(type="date")
                        st.plotly_chart(series, width="stretch", key="scl_series")


st.divider()
st.subheader(f"Pixel pairs · {chosen}")
pair_columns = st.columns(2)
pair_choices = {}
for column, side in ((pair_columns[0], "X"), (pair_columns[1], "Y")):
    with column:
        product = st.selectbox(
            f"{side} product",
            selected_datasets,
            format_func=lambda path: path.name,
            key=f"stat_{side}_product",
        )
        files = discover_dataset_variables(product)
        names = _usable_variables(files, selection.get(product))
        if names:
            variable = st.selectbox(f"{side} variable", names, key=f"stat_{side}_variable")
            pair_choices[side] = (files[variable], variable)

if len(pair_choices) == 2:
    pair_class = ALL_PIXELS
    pair_class_label = "All pixels"
    if classification is not None:
        pair_class = st.selectbox(
            f"{classification.label} class",
            [ALL_PIXELS, *(key for key, _, _ in classification.styles)],
            format_func=lambda name: (
                "None (all pixels)" if name == ALL_PIXELS else class_labels[name]
            ),
            key="pair_class",
            help="All pixels compares every valid pixel. A class restricts both variables to "
            "pixels in that class; SCL uses each pixel's largest fraction. The class map must "
            "share the product grid.",
        )
        if pair_class != ALL_PIXELS:
            pair_class_label = class_labels[pair_class]
    pair_scale = st.checkbox(
        "Scale to [-1, 1]",
        value=True,
        key="pair_scale",
        help="On: drop outliers with the 1.5 × IQR rule, then stretch each variable linearly to "
        "[-1, 1] for comparison. Off: plot the stored values as they are.",
    )
    try:
        mask = (
            None
            if pair_class == ALL_PIXELS
            else _class_mask(classification, pair_class, chosen)
        )
        x_values, y_values, removed = _paired_values(
            *pair_choices["X"], *pair_choices["Y"], chosen, scale=pair_scale, mask=mask
        )
    except ValueError as error:
        st.warning(str(error))
    else:
        metrics = _pair_statistics(x_values, y_values)
        x_label, y_label = pair_choices["X"][1], pair_choices["Y"][1]
        if metrics is None:
            if x_values.size < 3:
                st.info("Fewer than three pixels have valid values for both variables.")
            else:
                st.info(
                    "One of the variables is constant across the compared pixels; "
                    "correlation is undefined."
                )
        else:
            cols = st.columns(4)
            cols[0].metric("Pixels", f"{metrics['n']:,}")
            cols[1].metric(
                "Pearson r",
                f"{metrics['pearson']:.3f}",
                help="Strength of a straight-line relationship between X and Y, from -1 to 1. "
                "Sensitive to extreme values.",
            )
            cols[2].metric(
                "Spearman ρ",
                f"{metrics['spearman']:.3f}",
                help="Strength of a consistent up-or-down relationship, from -1 to 1, based on "
                "ranks. Does not require a straight line and is less affected by outliers.",
            )
            cols[3].metric(
                "Slope (Y per X, scaled)" if pair_scale else "Slope (Y per X)",
                f"{metrics['slope']:.3f}",
            )
            if pair_scale:
                x_axis = (f"{x_label} (scaled)", (-1.0, 1.0))
                y_axis = (f"{y_label} (scaled)", (-1.0, 1.0))
                suffix = " (scaled to [-1, 1])"
            else:
                x_axis = (x_label, _data_span(x_values))
                y_axis = (y_label, _data_span(y_values))
                suffix = ""
            figure = go.Figure(
                go.Histogram2d(
                    x=x_values,
                    y=y_values,
                    xbins={"start": x_axis[1][0], "end": x_axis[1][1], "size": (x_axis[1][1] - x_axis[1][0]) / 60},
                    ybins={"start": y_axis[1][0], "end": y_axis[1][1], "size": (y_axis[1][1] - y_axis[1][0]) / 60},
                    colorscale="Blues",
                    colorbar={"title": "Pixels"},
                )
            )
            figure.add_trace(
                go.Scatter(
                    x=list(x_axis[1]),
                    y=[metrics["intercept"] + metrics["slope"] * v for v in x_axis[1]],
                    mode="lines",
                    line={"color": "red", "dash": "dash"},
                    name="linear fit",
                )
            )
            figure.update_layout(
                title=(
                    f"{y_label} vs {x_label} · {chosen} · {pair_class_label}{suffix}"
                ),
                xaxis_title=x_axis[0],
                yaxis_title=y_axis[0],
                margin={"l": 20, "r": 20, "t": 50, "b": 20},
            )
            figure.update_xaxes(range=list(x_axis[1]))
            figure.update_yaxes(range=list(y_axis[1]))
            st.plotly_chart(figure, width="stretch", key="pair_scatter")
            class_note = (
                f" Compared within the {pair_class_label} class only."
                if pair_class != ALL_PIXELS
                else ""
            )
            if pair_scale:
                st.caption(
                    "Outliers removed per variable with the 1.5 × IQR rule for this date before "
                    f"scaling each variable linearly to [-1, 1]; **{removed:,} pixels removed**. "
                    "Correlations use the cleaned, scaled values; slope is in scaled units."
                    + class_note
                )
            else:
                st.caption(
                    "Stored values compared as they are, with no outlier removal or scaling. "
                    "Slope is in the variable's own units." + class_note
                )


st.divider()
st.subheader("Time series analysis · AOI")
timeseries_datasets = _timeseries_datasets(selected_datasets, selection)
if not timeseries_datasets:
    st.info("No temporal datasets with non-SCL variables were found.")
else:
    class_options = (
        [ALL_PIXELS]
        if classification is None
        else [ALL_PIXELS, *(key for key, _, _ in classification.styles)]
    )
    class_name = st.selectbox(
        f"{classification.label if classification else 'Class'} class",
        class_options,
        format_func=lambda name: (
            "None (all pixels)" if name == ALL_PIXELS else class_labels[name]
        ),
        key="ts_class",
        help="A class weights pixels by its SCL fraction or categorical map, so the product "
        "must share that source's grid. None takes the median over every valid pixel on the "
        "product's own grid, which lets coarse products such as CHIRPS be compared.",
    )
    class_label = (
        "None (all pixels)" if class_name == ALL_PIXELS else class_labels[class_name]
    )
    if classification is None:
        st.caption("No class rasters found; only the all-pixel series is available.")

    product = st.selectbox(
        "Product",
        timeseries_datasets,
        index=(
            timeseries_datasets.index(s2)
            if s2 in timeseries_datasets
            else 0
        ),
        format_func=lambda path: path.name,
        key="ts_product",
    )
    files = discover_dataset_variables(product)
    names = _timeseries_variables(files, selection.get(product))
    if not names:
        st.info("No temporal variables with finite values in this dataset.")
    else:
        variable = st.selectbox("Variable", names, key="ts_variable")
        path = files[variable]
        stat = path.stat()
        series = None
        try:
            series = _class_series(
                str(path), variable, (stat.st_mtime_ns, stat.st_size),
                classification, class_name,
            )
        except ValueError as error:
            st.warning(str(error))

        if series is not None:
            times, medians = series
            mode = st.radio(
                "Series",
                ("Anomaly", "Raw"),
                horizontal=True,
                key="ts_mode",
                help="Anomaly: each value minus the median of its calendar month across years. "
                "Removes the seasonal cycle so departures from normal stand out.",
            )
            ts_scale = st.checkbox(
                "Scale to [-1, 1]",
                value=True,
                key="ts_scale",
                help="On: drop outliers with the 1.5 x IQR rule, then stretch the series linearly "
                "to [-1, 1]. Off: plot the stored (or anomaly) values as they are.",
            )

            series_values = medians
            if mode == "Anomaly":
                series_values = _month_anomalies(times, series_values)
            if ts_scale:
                plotted = _unit_range(series_values)
                axis_title = "Scaled to [-1, 1]"
                name_suffix = " (scaled)"
            else:
                plotted = series_values
                axis_title = (
                    f"{variable} anomaly" if mode == "Anomaly" else f"{variable} value"
                )
                name_suffix = ""

            finite = int(np.isfinite(plotted).sum())
            years = np.unique(np.asarray(times).astype("datetime64[Y]"))
            cols = st.columns(2)
            cols[0].metric(
                "Periods",
                f"{finite:,}",
                help="Periods in the series with a finite class-median value.",
            )
            cols[1].metric("Years", f"{years.size:,}")

            figure = go.Figure(
                go.Scatter(
                    x=times,
                    y=plotted,
                    mode="lines+markers",
                    name=f"{variable}{name_suffix}",
                    line={"color": "#4C78A8"},
                )
            )
            figure.update_layout(
                title=(
                    f"{'All-pixel' if class_name == ALL_PIXELS else 'Class'} median · "
                    f"{class_label} · {mode.lower()}"
                ),
                xaxis_title="Date",
                yaxis_title=axis_title,
                margin={"l": 20, "r": 20, "t": 50, "b": 20},
            )
            figure.update_xaxes(type="date")
            st.plotly_chart(figure, width="stretch", key="ts_series")
            st.caption(
                "Class-median series over the AOI. "
                + (
                    "Anomaly is each value minus the median of its calendar month across years, "
                    "which removes the seasonal cycle. "
                    if mode == "Anomaly"
                    else "Raw stored values. "
                )
                + (
                    "Scaled to [-1, 1] after dropping 1.5 x IQR outliers."
                    if ts_scale
                    else "No scaling or outlier removal."
                )
            )

            st.markdown("**Phenology** · TIMESAT metrics per calendar year")
            if st.button("Compute phenology", key="ts_phenology"):
                try:
                    from soberana_toolkit.analysis.phenology import annual_phenometrics
                except ImportError as error:
                    st.warning(
                        "Phenology needs the optional dependencies "
                        f"({error}). Install with `pip install -e '.[phenology]'`."
                    )
                else:
                    rows = annual_phenometrics(
                        times, medians, min_periods=PHENOLOGY_MIN_PERIODS, window_length=3
                    )
                    st.plotly_chart(
                        _phenology_figure(
                            times,
                            medians,
                            rows,
                            f"Phenology · {variable} · {class_label}",
                        ),
                        width="stretch",
                        key="ts_phenology_plot",
                    )
                    st.dataframe(
                        _phenology_dataframe(rows), hide_index=True, width="stretch"
                    )
                    st.caption(
                        "One season per calendar year from the raw class-median series; the "
                        "anomaly and scaling above are plotting choices only. SOS and EOS use the "
                        "TIMESAT first-of-slope method, and LOS is their day difference. "
                        f"Years with fewer than {PHENOLOGY_MIN_PERIODS} periods are listed with "
                        "a note and no dates."
                    )
            else:
                st.caption(
                    "Computes start, peak and end of season, season length and peak value for "
                    "each calendar year from the raw class-median series. Install the "
                    "`phenology` extra if the button reports missing dependencies."
                )

            if timeseries_datasets and st.button(
                "Find top correlated pairs", key="ts_find"
            ):
                st.session_state["ts_find_active"] = True
            if st.session_state.get("ts_find_active"):
                selected_signature = tuple(
                    sorted((path.name, variables) for path, variables in selection.items())
                )
                scan_key = (
                    classification.label if classification else None,
                    class_name, mode, MAX_LAG, TOP_N, selected_signature,
                )
                scans = dict(st.session_state.get("ts_find_scans") or {})
                if scan_key not in scans:
                    scans[scan_key] = _cached_ranked_lag_pairs(
                        _series_candidates(timeseries_datasets, selection),
                        classification,
                        class_name,
                        mode,
                    )
                    st.session_state["ts_find_scans"] = scans
                ranked = scans[scan_key]
                st.markdown(
                    f"**Top {TOP_N} correlated pairs across all temporal variables** · ranked "
                    "by |Pearson r| · "
                    f"{class_label} · {mode.lower()}"
                )
                for lag, tab in enumerate(
                    st.tabs([f"Lag {lag}" for lag in range(MAX_LAG + 1)])
                ):
                    with tab:
                        rows = ranked.get(lag, [])
                        if rows:
                            st.dataframe(rows, hide_index=True, width="stretch")
                        else:
                            st.caption(
                                "No pair has enough overlapping months here. A lag needs at "
                                "least 3 paired months, so lag k needs at least k + 3 months of "
                                "series."
                            )
                st.caption(
                    f"Lag 0 compares the same month; lags 1-{MAX_LAG} mean X leads Y by that "
                    "many months. "
                    "Ranking uses the absolute correlation; the sign in the table shows direction. "
                    "Switching Raw/Anomaly or SCL class recomputes the ranking. "
                    "Only temporal variables are scanned - static products are excluded."
                )

st.divider()
st.subheader("Variogram · spatial correlation")
if variogram_source is None:
    st.info("Pick a variable with finite values in the first plot to compute its variogram.")
else:
    variogram_path, variogram_variable, variogram_label = variogram_source
    _probe_data = _select_slice(variogram_path, variogram_variable, chosen)
    if _category_legend(_probe_data) is not None:
        st.info("The variogram needs a continuous variable; the first plot shows a categorical map.")
    else:
        _x = np.asarray(_probe_data.x.values, dtype=float)
        _y = np.asarray(_probe_data.y.values, dtype=float)
        _spacing = float(np.median(np.abs(np.diff(_x)))) if _x.size > 1 else 1.0
        _diagonal = float(np.hypot(_x[-1] - _x[0], _y[-1] - _y[0])) if _x.size > 1 else 1.0
        _max_lag_limit = max(_diagonal / 2.0, _spacing)
        _lag_step = _spacing / 5.0
        _lag_default = min(
            _spacing + round((_diagonal / 4.0 - _spacing) / _lag_step) * _lag_step,
            _max_lag_limit,
        )
        _lag_default = max(_lag_default, _spacing)
        st.caption(
            f"Empirical semivariogram of **{variogram_label}** (first plot, selected date), "
            "with a least-squares fitted model. Distances are in map units "
            "(metres on projected grids). Sampled pairs are reproducible for fixed controls."
        )
        with st.container(border=True):
            _col_model, _col_nu, _col_nugget = st.columns(3)
            _model = _col_model.selectbox(
                "Model",
                list(VARIOGRAM_MODELS),
                format_func=lambda key: _VARIOGRAM_LABELS[key],
                key="variogram_model",
                help="Theoretical semivariogram shape. Matérn adds a smoothness parameter ν: "
                "low ν is rough at short lags, high ν is smooth.",
            )
            _nu = _col_nu.slider(
                "Matérn ν (smoothness)",
                min_value=0.3,
                max_value=3.0,
                value=1.5,
                step=0.1,
                disabled=_model != "matern",
                key="variogram_nu",
            )
            _fit_nugget = _col_nugget.checkbox(
                "Fit nugget",
                value=True,
                key="variogram_fit_nugget",
                help="Untick to pin the nugget (short-lag discontinuity) at zero.",
            )
            _col_mode, _col_tol = st.columns(2)
            _direction_mode = _col_mode.selectbox(
                "Direction mode",
                ["omnidirectional", "directional"],
                format_func=lambda key: (
                    "Omnidirectional" if key == "omnidirectional" else "Directional (4 axes)"
                ),
                key="variogram_direction_mode",
                help="Directional computes separate variograms along the E–W, NE–SW, N–S and "
                "NW–SE pixel axes, each with its own fit, so anisotropy shows as differing ranges.",
            )
            _tolerance = _col_tol.slider(
                "Azimuth tolerance (±°)",
                min_value=5.0,
                max_value=45.0,
                value=22.5,
                step=2.5,
                disabled=_direction_mode != "directional",
                key="variogram_tolerance",
                help="Half-width of the orientation wedge per direction. ±22.5° is the "
                "standard choice for four axes 45° apart.",
            )
            _col_lag, _col_bins, _col_pairs = st.columns(3)
            _max_lag = _col_lag.slider(
                "Max lag (map units)",
                min_value=_spacing,
                max_value=_max_lag_limit,
                value=_lag_default,
                step=_lag_step,
                format="%.4g",
                key="variogram_max_lag",
                help="Largest pair separation included, capped at half the raster diagonal "
                "(standard upper limit; estimates beyond half the extent are unstable). It "
                "should still reach ~2× the correlation range so the sill plateau is visible: "
                "if the curve is still rising at max lag, widen it; if it plateaus early, "
                "narrow it for finer short-lag detail.",
            )
            _n_bins = _col_bins.slider(
                "Lag bins",
                min_value=5,
                max_value=40,
                value=15,
                step=1,
                key="variogram_bins",
                help="10–15 bins is the usual choice. Equal-width bins here; keep at least "
                "30 pairs per bin, 100+ preferred, or the bin means jump around.",
            )
            _n_pairs = _col_pairs.slider(
                "Sampled pairs",
                min_value=2000,
                max_value=200000,
                value=20000,
                step=1000,
                key="variogram_pairs",
                help="Random pixel pairs sampled per direction up to the max lag. Aim for "
                "100+ pairs in every bin of every direction shown (bins × directions × 100 "
                "is a good floor); more pairs steady the bins.",
            )
            _compute = st.button(
                "Compute variogram", type="primary", key="variogram_compute"
            )
        if _compute:
            _stat = variogram_path.stat()
            _specs = (
                [(None, -1.0)]
                if _direction_mode == "omnidirectional"
                else list(DIRECTIONS.items())
            )
            try:
                _results = []
                for _direction_label, _azimuth in _specs:
                    _lags, _gamma, _counts = _cached_empirical_variogram(
                        str(variogram_path),
                        variogram_variable,
                        (_stat.st_mtime_ns, _stat.st_size),
                        str(chosen),
                        float(_max_lag),
                        int(_n_pairs),
                        int(_n_bins),
                        float(_azimuth),
                        float(_tolerance),
                    )
                    _results.append(
                        {
                            "direction": _direction_label,
                            "lags": _lags,
                            "gamma": _gamma,
                            "counts": _counts,
                            "fit": fit_variogram(
                                _lags,
                                _gamma,
                                _counts,
                                model=_model,
                                nu=float(_nu),
                                fit_nugget=_fit_nugget,
                            ),
                        }
                    )
            except (ValueError, RuntimeError) as _error:
                st.warning(str(_error))
            else:
                st.session_state["variogram_state"] = {
                    "results": _results,
                    "label": variogram_label,
                    "model": _model,
                }
        _state = st.session_state.get("variogram_state")
        if _state is not None:
            if _state["label"] != variogram_label:
                st.info(
                    f"Showing the variogram computed for {_state['label']}. "
                    "Press **Compute variogram** for the current selection."
                )
            if len(_state["results"]) == 1:
                _fit = _state["results"][0]["fit"]
                _metrics = st.columns(5)
                _metrics[0].metric("Nugget", f"{_fit.nugget:.4g}")
                _metrics[1].metric("Partial sill", f"{_fit.sill:.4g}")
                _metrics[2].metric("Total sill", f"{_fit.total_sill:.4g}")
                _metrics[3].metric("Range", f"{_fit.range:.4g}")
                _metrics[4].metric("Fit RMSE", f"{_fit.rmse:.4g}")
            else:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Direction": result["direction"],
                                "Nugget": result["fit"].nugget,
                                "Partial sill": result["fit"].sill,
                                "Total sill": result["fit"].total_sill,
                                "Range": result["fit"].range,
                                "Fit RMSE": result["fit"].rmse,
                            }
                            for result in _state["results"]
                        ]
                    ).round(4),
                    hide_index=True,
                    width="stretch",
                )
            st.plotly_chart(
                _variogram_figure(
                    _state["results"],
                    f"Variogram · {_state['label']}",
                ),
                width="stretch",
                key="variogram_plot",
            )
            _first_fit = _state["results"][0]["fit"]
            st.caption(
                "Points are binned means of half the squared difference between sampled pixel "
                "pairs; hover shows the pair count per bin. Curves are fitted "
                f"{_VARIOGRAM_LABELS[_state['model']]} models"
                + (f" with ν = {_first_fit.nu:g}" if _state["model"] == "matern" else "")
                + ". The range is where the fitted semivariance reaches the total sill "
                "(spherical) or its practical range (other models); short-lag behaviour is "
                "set by the nugget and, for Matérn, by ν. "
                + (
                    "Per-direction ranges differing systematically indicate geometric "
                    "anisotropy; directions are pixel axes (rows run N–S on north-up grids)."
                    if len(_state["results"]) > 1
                    else "Switch to Directional mode to check for anisotropy between axes."
                )
            )
