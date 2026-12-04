"""Streamlit browser for NetCDF products under ``data/derived``."""

from contextlib import ExitStack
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
    discover_dataset_variables,
    discover_datasets,
    load_dataset_timeline,
    load_run_metadata,
    load_variable_description,
    matching_count_slice,
    open_netcdf,
    spatial_coordinates,
    spatial_variables,
)
from soberana_toolkit.serve.statistics import (
    ALL_PIXELS,
    SCL_CLASS_STYLES,
    all_pixel_series,
    fractional_class_statistics,
)
from soberana_toolkit.timeline import expected_period_starts

S2_NAME = "s2_l2a_monthly"
S1_NAME = "s1_grd_monthly"
PLOT_COUNTS = (1, 2, 4, 6, 8)
MAX_LAG = 6
TOP_N = 10
ICON = Path(__file__).with_name("assets") / "favicon.png"


def _class_label(name: str) -> str:
    return "None (all pixels)" if name == ALL_PIXELS else SCL_CLASS_STYLES[name][0]


@st.cache_data(show_spinner="Calculating SCL-class statistics...")
def _cached_scl_class_statistics(
    product_path: str,
    variable: str,
    product_signature: tuple[int, int],
    class_signatures: tuple[tuple[str, str, int, int], ...],
    time_index: int | None,
    include_histograms: bool,
) -> dict:
    with NETCDF_LOCK, ExitStack() as stack:
        product = stack.enter_context(xr.open_dataset(product_path, decode_coords="all"))
        class_data = {}
        for class_name, class_path, _, _ in class_signatures:
            class_dataset = stack.enter_context(
                xr.open_dataset(class_path, decode_coords="all")
            )
            if class_name not in class_dataset.data_vars:
                raise ValueError(f"{class_path}: missing {class_name!r} data variable")
            class_data[class_name] = class_dataset[class_name]
        if variable not in product.data_vars:
            raise ValueError(f"{product_path}: missing {variable!r} data variable")
        return fractional_class_statistics(
            product[variable],
            class_data,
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
        return _time_dim(dataset[variable]) is not None


def _temporal_variables(files: dict[str, Path]) -> list[str]:
    result = []
    for name in sorted(files):
        stat = files[name].stat()
        if _is_temporal(str(files[name]), name, (stat.st_mtime_ns, stat.st_size)):
            result.append(name)
    return result


def _usable_variables(files: dict[str, Path]) -> list[str]:
    """Variables with at least one finite value in any period; all-nodata ones are hidden."""
    usable = []
    for name in sorted(files):
        path = files[name]
        stat = path.stat()
        if _has_finite_values(str(path), name, (stat.st_mtime_ns, stat.st_size)):
            usable.append(name)
    return usable


def _timeseries_variables(files: dict[str, Path]) -> list[str]:
    """Usable temporal variables; SCL fractions and static rasters are not series."""
    return [
        name
        for name in _usable_variables(files)
        if name not in SCL_CLASS_STYLES and name in _temporal_variables(files)
    ]


def _timeseries_datasets(datasets: list[Path]) -> list[Path]:
    """Datasets offering at least one temporal variable; static products are not choosable."""
    return [
        path
        for path in datasets
        if _timeseries_variables(discover_dataset_variables(path))
    ]


def _time_dim(data: xr.DataArray) -> str | None:
    return next((name for name in ("t", "time") if name in data.dims), None)


def _time_index(values: np.ndarray, chosen: object) -> int:
    days = np.asarray(values).astype("datetime64[D]")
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
        if time_dim is not None:
            data = data.isel(
                {time_dim: _time_index(data[time_dim].values, chosen)}, drop=True
            )
        for dim in [dim for dim in data.dims if dim not in (x_name, y_name)]:
            if data.sizes[dim] != 1:
                raise ValueError(f"unsupported non-spatial dimension {dim!r}")
            data = data.isel({dim: 0}, drop=True)
        return data.transpose(y_name, x_name).load()


def _count_slice(count_path: Path, chosen: object) -> xr.DataArray | None:
    with open_netcdf(count_path) as dataset:
        return matching_count_slice(dataset, count_path.stem, np.datetime64(chosen, "ns"))


def _category_legend(data: xr.DataArray) -> dict[int, str] | None:
    """Class names from a ``code=label;...`` legend attribute, or None for continuous data."""
    raw = data.attrs.get("legend")
    if not raw:
        return None
    return {int(code): label for code, label in (item.split("=", 1) for item in raw.split(";"))}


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
    figure = go.Figure(
        go.Heatmap(
            x=data[x_name].values,
            y=data[y_name].values,
            z=np.asarray(data.values),
            zmin=lower,
            zmax=upper,
            colorscale=stops,
            colorbar={
                "title": "",
                "tickmode": "array",
                "tickvals": codes,
                "ticktext": [categories[code] for code in codes],
                "thickness": 18,
            },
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
        np.allclose(a_steps, np.round(a_steps), atol=1e-6)
        and np.allclose(b_steps, np.round(b_steps), atol=1e-6)
    )


def _paired_values(
    x_path: Path,
    x_variable: str,
    y_path: Path,
    y_variable: str,
    chosen: object,
    scale: bool = True,
) -> tuple[np.ndarray, np.ndarray, int]:
    x = _select_slice(x_path, x_variable, chosen)
    y = _select_slice(y_path, y_variable, chosen)
    if not (_on_same_lattice(x.x.values, y.x.values) and _on_same_lattice(x.y.values, y.y.values)):
        raise ValueError(
            f"{x_variable} and {y_variable} are on different pixel grids; "
            "they cannot be compared pixel by pixel."
        )
    x, y = xr.align(x, y, join="inner")
    if x.size == 0:
        raise ValueError(f"{x_variable} and {y_variable} share no pixels.")
    x_raw = np.asarray(x.values, dtype=float).ravel()
    y_raw = np.asarray(y.values, dtype=float).ravel()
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
    class_signatures: tuple,
    class_name: str,
) -> tuple[list, np.ndarray]:
    if class_name == ALL_PIXELS:
        return _cached_all_pixel_series(product_path, variable, signature)
    stats = _cached_scl_class_statistics(
        product_path, variable, signature, class_signatures,
        time_index=None, include_histograms=False,
    )
    medians = [np.nan if v is None else float(v) for v in stats["classes"][class_name]["medians"]]
    return stats["times"], np.asarray(medians, dtype=float)


def _month_anomalies(times: list, values: np.ndarray) -> np.ndarray:
    months = np.array([int(str(t)[5:7]) for t in times])
    anomalies = np.full(values.shape, np.nan)
    for month in np.unique(months):
        index = months == month
        finite = index & np.isfinite(values)
        if finite.any():
            anomalies[index] = values[index] - np.median(values[finite])
    return anomalies


def _lag_statistics(x: np.ndarray, y: np.ndarray, max_lag: int = MAX_LAG) -> list[dict]:
    rows = []
    for lag in range(max_lag + 1):
        a, b = x[: max(x.size - lag, 0)], y[lag:]
        keep = np.isfinite(a) & np.isfinite(b)
        metrics = _pair_statistics(a[keep], b[keep])
        rows.append({
            "X leads by (months)": lag,
            "Months": int(keep.sum()),
            "Pearson r": None if metrics is None else round(metrics["pearson"], 3),
            "Spearman ρ": None if metrics is None else round(metrics["spearman"], 3),
        })
    return rows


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


def _series_candidates(datasets: list[Path]) -> tuple:
    candidates = []
    for product in datasets:
        files = discover_dataset_variables(product)
        for variable in _timeseries_variables(files):
            path = files[variable]
            stat = path.stat()
            candidates.append(
                (product.name, variable, str(path), stat.st_mtime_ns, stat.st_size)
            )
    return tuple(candidates)


@st.cache_data(show_spinner="Ranking time-series pairs...")
def _cached_ranked_lag_pairs(
    candidates: tuple,
    class_signatures: tuple,
    class_name: str,
    mode: str,
    max_lag: int = MAX_LAG,
    top_n: int = TOP_N,
) -> dict[int, list[dict]]:
    series = {}
    for dataset_name, variable, path, mtime, size in candidates:
        try:
            times, values = _class_series(
                path, variable, (mtime, size), class_signatures, class_name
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


def _aoi_monthly_paths(datasets: list[Path]) -> list[Path]:
    """Climate AOI tables written beside their native-grid products."""
    return [path / "aoi_monthly.nc" for path in datasets if (path / "aoi_monthly.nc").is_file()]


@st.cache_data(show_spinner=False)
def _load_aoi_monthly(path: str, signature: tuple[int, int]) -> xr.Dataset:
    with open_netcdf(path) as dataset:
        return dataset.load()


st.set_page_config(page_title="Soberana Toolkit", page_icon=str(ICON), layout="wide")

data_root = Path("data/derived")
if not data_root.is_dir():
    st.error(f"Derived-data directory not found: {data_root}. Run this app from the repository root.")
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

st.title("Soberana Toolkit")
composite = _composite_caption(anchor)
if composite:
    st.caption(composite)
st.caption(f"Date: {chosen}")

for index in range(n_plots):
    plot_column, histogram_column = st.columns([3, 1])
    data = None
    with plot_column, st.container(border=True):
        product = st.selectbox(
            "Product",
            datasets,
            format_func=lambda path: path.name,
            key=f"product_{index}",
        )
        variable_files = discover_dataset_variables(product)
        variable_names = _usable_variables(variable_files)
        if not variable_names:
            st.warning(f"No variables with data found in {product.name}.")
            continue
        current = st.session_state.get(f"variable_{index}")
        if current not in variable_names:  # product changed since the widget was stored
            current = variable_names[0]
        description = load_variable_description(product.name, current)
        if description is None:
            with open_netcdf(variable_files[current]) as dataset:
                description = dataset[current].attrs.get("description")
        variable = st.selectbox(
            "Variable", variable_names, key=f"variable_{index}",
            help=description,
        )
        try:
            data = _select_slice(variable_files[variable], variable, chosen)
        except ValueError as error:
            st.warning(str(error))
            continue
        bounds = _valid_range(variable, data)
        clipped = _clipped_pixel_count(variable_files[variable], variable, chosen)
        masked = 0
        if bounds is not None:
            data, masked = _mask_outside_range(data, bounds)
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
                f"{variable} — {product.name} — {chosen} — {data.size:,} pixels",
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
        product = _find(datasets, name)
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
s2_files = discover_dataset_variables(s2) if s2 else {}
class_files = {name: s2_files[name] for name in SCL_CLASS_STYLES if name in s2_files}
missing_class_names = sorted(set(SCL_CLASS_STYLES) - class_files.keys())
if s2 is None or not class_files:
    st.info(f"SCL class fractions come from {S2_NAME}; none found.")
else:
    scl_product = st.selectbox(
        "SCL statistics product",
        datasets,
        index=datasets.index(s2),
        format_func=lambda path: path.name,
        key="scl_product",
    )
    scl_files = discover_dataset_variables(scl_product)
    scl_options = [
        name
        for name in _usable_variables(scl_files)
        if name not in SCL_CLASS_STYLES
    ]
    if not scl_options:
        st.info(f"No variables in {scl_product.name} for SCL statistics.")
    else:
        scl_variable = st.selectbox("SCL statistics variable", scl_options, key="scl_variable")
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
            st.info(f"{scl_variable} has no time axis; SCL comparisons need a temporal variable.")
        elif time_index is not None:
            st.subheader(f"{scl_variable} by SCL class · {scl_product.name}")
            st.caption(
                "Pixels contribute fractionally according to each monthly SCL fraction from "
                f"{S2_NAME}—no hard class threshold. Histograms are normalized within each class; "
                "values beyond the 1st and 99th percentiles are included in the outer bins. "
                "Time-series lines show fraction-weighted spatial medians, which are less "
                "sensitive to isolated outliers. Legend support is in fractional pixels."
            )
            if missing_class_names:
                st.warning(
                    "Missing SCL fraction rasters: "
                    + ", ".join(SCL_CLASS_STYLES[name][0] for name in missing_class_names)
                )
            else:
                class_signatures = tuple(
                    (name, str(path), path.stat().st_mtime_ns, path.stat().st_size)
                    for name, path in class_files.items()
                )
                product_stat = variable_path.stat()
                statistics_args = (
                    str(variable_path),
                    scl_variable,
                    (product_stat.st_mtime_ns, product_stat.st_size),
                    class_signatures,
                )
                class_stats = _cached_scl_class_statistics(
                    *statistics_args, time_index=None, include_histograms=False
                )
                class_histograms = _cached_scl_class_statistics(
                    *statistics_args, time_index=time_index, include_histograms=True
                )
                histogram_column, series_column = st.columns(2)
                with histogram_column:
                    histogram = go.Figure()
                    histogram_trace_count = 0
                    for class_name, stats in class_stats["classes"].items():
                        monthly_histogram = class_histograms["classes"][class_name]["histograms"][0]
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
                                    f"{scl_variable}=%{{x}}<br>weighted probability=%{{y:.3f}}"
                                    "<extra>%{fullData.name}</extra>"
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
                                    "%{x}<br>fraction-weighted median=%{y:.4g}"
                                    "<br>fractional pixel support=%{customdata:.1f}"
                                    "<extra>%{fullData.name}</extra>"
                                ),
                            )
                        )
                    series.update_layout(
                        title="Time series · fraction-weighted median",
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
            datasets,
            format_func=lambda path: path.name,
            key=f"stat_{side}_product",
        )
        files = discover_dataset_variables(product)
        names = _usable_variables(files)
        if names:
            variable = st.selectbox(f"{side} variable", names, key=f"stat_{side}_variable")
            pair_choices[side] = (files[variable], variable)

if len(pair_choices) == 2:
    pair_scale = st.checkbox(
        "Scale to [-1, 1]",
        value=True,
        key="pair_scale",
        help="On: drop outliers with the 1.5 × IQR rule, then stretch each variable linearly to "
        "[-1, 1] for comparison. Off: plot the stored values as they are.",
    )
    try:
        x_values, y_values, removed = _paired_values(
            *pair_choices["X"], *pair_choices["Y"], chosen, scale=pair_scale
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
                title=f"{y_label} vs {x_label} · {chosen}{suffix}",
                xaxis_title=x_axis[0],
                yaxis_title=y_axis[0],
                margin={"l": 20, "r": 20, "t": 50, "b": 20},
            )
            figure.update_xaxes(range=list(x_axis[1]))
            figure.update_yaxes(range=list(y_axis[1]))
            st.plotly_chart(figure, width="stretch", key="pair_scatter")
            if pair_scale:
                st.caption(
                    "Outliers removed per variable with the 1.5 × IQR rule for this date before "
                    f"scaling each variable linearly to [-1, 1]; **{removed:,} pixels removed**. "
                    "Correlations use the cleaned, scaled values; slope is in scaled units."
                )
            else:
                st.caption(
                    "Stored values compared as they are, with no outlier removal or scaling. "
                    "Slope is in the variable's own units."
                )


st.divider()
st.subheader("Time series pair · AOI")
timeseries_datasets = _timeseries_datasets(datasets)
if not timeseries_datasets:
    st.info("No temporal datasets with non-SCL variables were found.")
else:
    class_signatures = tuple(
        (name, str(path), path.stat().st_mtime_ns, path.stat().st_size)
        for name, path in class_files.items()
    )
    class_name = st.selectbox(
        "SCL class",
        [*(name for name in SCL_CLASS_STYLES if name in class_files), ALL_PIXELS],
        format_func=_class_label,
        key="ts_class",
        help="Water, Soil and Vegetation weight pixels by the SCL fractions, so the product "
        "must share the Sentinel-2 grid. None takes the median over every valid pixel on the "
        "product's own grid, which lets coarse products such as CHIRPS be compared.",
    )
    if not class_files:
        st.caption(
            f"No SCL class rasters in {S2_NAME}; only the all-pixel series is available."
        )
    ts_columns = st.columns(2)
    ts_choices = {}
    for column, side in ((ts_columns[0], "X"), (ts_columns[1], "Y")):
        with column:
            product = st.selectbox(
                f"{side} product",
                timeseries_datasets,
                index=(
                    timeseries_datasets.index(s2)
                    if s2 in timeseries_datasets
                    else 0
                ),
                format_func=lambda path: path.name,
                key=f"ts_{side}_product",
            )
            files = discover_dataset_variables(product)
            names = _timeseries_variables(files)
            if names:
                variable = st.selectbox(f"{side} variable", names, key=f"ts_{side}_variable")
                ts_choices[side] = (files[variable], variable)

    if len(ts_choices) == 2:
        series = {}
        try:
            for side, (path, variable) in ts_choices.items():
                stat = path.stat()
                times, medians = _class_series(
                    str(path), variable, (stat.st_mtime_ns, stat.st_size),
                    class_signatures, class_name,
                )
                series[side] = (times, medians)
        except ValueError as error:
            st.warning(str(error))
            series = {}
        if len(series) == 2 and series["X"][0] != series["Y"][0]:
            st.warning("X and Y do not share the same monthly timeline.")
        elif len(series) == 2:
            times = series["X"][0]
            x_label, y_label = ts_choices["X"][1], ts_choices["Y"][1]
            mode = st.radio(
                "Series",
                ("Anomaly", "Raw"),
                horizontal=True,
                key="ts_mode",
                help="Anomaly: each value minus the median of its calendar month across years. "
                "Removes the seasonal cycle so only departures from normal are compared.",
            )
            ts_scale = st.checkbox(
                "Scale to [-1, 1]",
                value=True,
                key="ts_scale",
                help="On: drop outliers with the 1.5 × IQR rule, then stretch each series linearly "
                "to [-1, 1]. Off: plot the stored (or anomaly) values as they are.",
            )
            x_values, y_values = series["X"][1], series["Y"][1]
            if mode == "Anomaly":
                x_values = _month_anomalies(times, x_values)
                y_values = _month_anomalies(times, y_values)
            if ts_scale:
                x_plot = _unit_range(x_values)
                y_plot = _unit_range(y_values)
                axis_title = "Scaled to [-1, 1]"
                name_suffix = " (scaled)"
            else:
                # No scaling: X and Y keep their own units, so each gets its own axis.
                x_plot, y_plot = x_values, y_values
                axis_title = "Value"
                name_suffix = ""
            keep = np.isfinite(x_plot) & np.isfinite(y_plot)
            metrics = _pair_statistics(x_plot[keep], y_plot[keep])
            if metrics is None:
                st.info(
                    "Not enough valid months to compare. Anomalies need at least two years of "
                    "data per calendar month; try Raw."
                )
            else:
                cols = st.columns(3)
                cols[0].metric("Months", f"{metrics['n']:,}")
                cols[1].metric(
                    "Pearson r",
                    f"{metrics['pearson']:.3f}",
                    help="Strength of a straight-line relationship between the two monthly "
                    "series, from -1 to 1.",
                )
                cols[2].metric(
                    "Spearman ρ",
                    f"{metrics['spearman']:.3f}",
                    help="Strength of a consistent up-or-down relationship between the two "
                    "monthly series, from -1 to 1, based on ranks.",
                )
            figure = go.Figure()
            figure.add_trace(
                go.Scatter(
                    x=times,
                    y=x_plot,
                    mode="lines+markers",
                    name=f"{x_label}{name_suffix}",
                    yaxis="y",
                )
            )
            figure.add_trace(
                go.Scatter(
                    x=times,
                    y=y_plot,
                    mode="lines+markers",
                    name=f"{y_label}{name_suffix}",
                    yaxis="y" if ts_scale else "y2",
                )
            )
            figure.update_layout(
                title=(
                    f"{'All-pixel' if class_name == ALL_PIXELS else 'Fraction-weighted'} median · "
                    f"{_class_label(class_name)} · {mode.lower()}"
                ),
                yaxis={"title": axis_title},
                margin={"l": 20, "r": 20, "t": 50, "b": 20},
            )
            if not ts_scale:
                figure.update_layout(
                    yaxis2={
                        "title": y_label,
                        "overlaying": "y",
                        "side": "right",
                        "showgrid": False,
                    },
                    yaxis={"title": x_label},
                )
            figure.update_xaxes(type="date")
            st.plotly_chart(figure, width="stretch", key="ts_series")
            st.markdown("**Lag correlation** · does X lead Y?")
            st.dataframe(
                _lag_statistics(x_plot, y_plot), hide_index=True, width="stretch"
            )
            st.caption(
                "Raw monthly series correlate partly because of the shared seasonal cycle; "
                "anomalies remove it. Each month's median uses only the years with data for that "
                "month, so anomalies are noisy on short records. "
                + (
                    "Series are scaled over all months with the same outlier rule as the date "
                    "scatter."
                    if ts_scale
                    else "Series use their stored units, with no outlier removal or scaling."
                )
            )

            if timeseries_datasets and st.button(
                "Find top correlated pairs", key="ts_find"
            ):
                st.session_state["ts_find_active"] = True
            if st.session_state.get("ts_find_active"):
                scan_key = (class_name, mode, MAX_LAG, TOP_N)
                scans = dict(st.session_state.get("ts_find_scans") or {})
                if scan_key not in scans:
                    scans[scan_key] = _cached_ranked_lag_pairs(
                        _series_candidates(timeseries_datasets),
                        class_signatures,
                        class_name,
                        mode,
                    )
                    st.session_state["ts_find_scans"] = scans
                ranked = scans[scan_key]
                st.markdown(
                    f"**Top {TOP_N} correlated pairs across all temporal variables** · ranked "
                    "by |Pearson r| · "
                    f"{_class_label(class_name)} · {mode.lower()}"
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
                    f"Lag 0 compares the same month; lags 1–{MAX_LAG} mean X leads Y by that "
                    "many months. "
                    "Ranking uses the absolute correlation; the sign in the table shows direction. "
                    "Switching Raw/Anomaly or SCL class recomputes the ranking. "
                    "Only temporal variables are scanned — static products are excluded."
                )

