"""Aggregate raster time series and combine layers into a risk index."""

import numpy as np
import rioxarray  # noqa: F401
import xarray as xr
from rasterio.enums import Resampling

REDUCERS = {
    "max": "Maximum over full series",
    "median": "Median over full series",
    "mean": "Mean over full series",
    "min": "Minimum over full series",
    "max_annual_mean": "Maximum annual mean over full series",
    "max_rolling_2year_integral": "Maximum rolling 2-year integral (AUC)",
    "integral": "Integral (AUC; needs a date window)",
    "selected_date": "Value at selected browser date",
}
SCALINGS = {
    "minmax": "Min-max [0, 1]",
    "none": "None",
}
_TIME_DIMS = ("t", "time")


def time_dimension(data: xr.DataArray) -> str | None:
    return next((name for name in _TIME_DIMS if name in data.dims), None)


def reduce_time(
    data: xr.DataArray,
    *,
    reducer: str,
    start: object | None = None,
    end: object | None = None,
    time_value: object | None = None,
    time_dim: str | None = None,
) -> xr.DataArray:
    """Aggregate a temporal raster to one map.

    ``selected_date`` selects one exact timestamp. All reducers except ``integral``
    and ``selected_date`` use the complete time series. The integral is trapezoidal
    area-under-the-curve in value-days over an inclusive date window; adjacent
    intervals with a NaN endpoint are omitted. ``max_annual_mean`` takes the maximum
    annual mean. ``max_rolling_2year_integral`` computes trapezoidal AUC for each
    fully covered, rolling two-calendar-year window, then takes the maximum.
    """
    if reducer == "static":
        return data
    if reducer not in REDUCERS:
        raise ValueError(f"unknown reducer {reducer!r}")
    crs = data.rio.crs
    time_dim = time_dim or time_dimension(data)
    if time_dim is None:
        raise ValueError("a temporal reducer needs a time dimension")

    times = np.asarray(data[time_dim].values).astype("datetime64[ns]")
    if reducer == "selected_date":
        if time_value is None:
            raise ValueError("selected_date requires a time_value")
        selected_time = np.datetime64(time_value, "ns")
        matches = np.flatnonzero(times == selected_time)
        if matches.size != 1:
            raise ValueError(
                f"selected date {time_value} appears {matches.size} times in the time axis"
            )
        return _with_crs(
            data.isel({time_dim: int(matches[0])}, drop=True),
            crs,
        )

    if reducer in {"integral", "max_rolling_2year_integral"} and np.any(
        np.diff(times) <= np.timedelta64(0, "ns")
    ):
        raise ValueError("time coordinates must be strictly increasing")
    if reducer == "integral":
        if start is None or end is None:
            raise ValueError("integral requires a start and end date")
        # End date is inclusive, including daily products with timestamps after midnight.
        keep = (times >= np.datetime64(start, "D")) & (
            times < np.datetime64(end, "D") + np.timedelta64(1, "D")
        )
        selected = data.isel({time_dim: keep})
        selected_times = times[keep]
        if selected.sizes[time_dim] < 2:
            raise ValueError("integral needs at least two periods inside the selected window")
        values = np.asarray(selected.transpose(time_dim, ...).values, dtype=float)
        result_values = _trapezoid_auc(values, selected_times)
        result = selected.isel({time_dim: 0}, drop=True).copy(data=result_values)
        return _with_crs(result, crs)

    if reducer in {"max", "median", "mean", "min"}:
        return _with_crs(getattr(data, reducer)(time_dim, skipna=True), crs)

    years = times.astype("datetime64[Y]").astype(int) + 1970
    if reducer == "max_rolling_2year_integral":
        start_year, end_year = int(years.min()), int(years.max())
        values = np.asarray(data.transpose(time_dim, ...).values, dtype=float)
        windows = []
        for year in range(start_year, end_year - 1):
            start = np.datetime64(f"{year}-01-01", "ns")
            end = np.datetime64(f"{year + 2}-01-01", "ns")
            if times[0] > start or times[-1] < end:
                continue
            keep = (times >= start) & (times <= end)
            if keep.sum() < 2:
                continue
            window_auc = _trapezoid_auc(values[keep], times[keep])
            first = int(np.flatnonzero(keep)[0])
            windows.append(data.isel({time_dim: first}, drop=True).copy(data=window_auc))
        if not windows:
            raise ValueError("no fully covered rolling two-calendar-year window in this series")
        result = xr.concat(windows, dim="_window").max("_window", skipna=True)
        return _with_crs(result, crs)

    annual = [
        data.isel({time_dim: years == year}).mean(time_dim, skipna=True)
        for year in np.unique(years)
    ]
    annual_means = xr.concat(annual, dim=xr.DataArray(np.unique(years), dims="_year"))
    if reducer == "max_annual_mean":
        return _with_crs(annual_means.max("_year", skipna=True), crs)

    raise ValueError(f"unknown reducer {reducer!r}")


def _trapezoid_auc(values: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Trapezoid AUC in value-days, omitting intervals with a NaN endpoint."""
    days = (times - times[0]) / np.timedelta64(1, "D")
    intervals = np.diff(days).reshape((-1,) + (1,) * (values.ndim - 1))
    valid = np.isfinite(values[:-1]) & np.isfinite(values[1:])
    trapezoids = (values[:-1] + values[1:]) * 0.5 * intervals
    result = np.where(valid, trapezoids, 0.0).sum(axis=0)
    result[~valid.any(axis=0)] = np.nan
    return result


def _with_crs(data: xr.DataArray, crs) -> xr.DataArray:
    if crs is None:
        return data
    return data.rio.write_crs(crs)


def scale_values(data: xr.DataArray, method: str) -> xr.DataArray:
    """Stretch finite values to [0, 1]; constant rasters become zero."""
    if method == "none":
        return data
    if method != "minmax":
        raise ValueError(f"unknown scaling {method!r}")
    crs = data.rio.crs
    values = np.asarray(data.values, dtype=float)
    finite = np.isfinite(values)
    if not finite.any():
        return data.astype(float)
    scaled = np.full(values.shape, np.nan, dtype=float)
    lower, upper = float(values[finite].min()), float(values[finite].max())
    if lower == upper:
        scaled[finite] = 0.0
    else:
        scaled[finite] = (values[finite] - lower) / (upper - lower)
    result = data.copy(data=scaled)
    if crs is not None:
        result = result.rio.write_crs(crs)
    return result


def invert_values(data: xr.DataArray) -> xr.DataArray:
    """Negate a layer so low values mean high risk, keeping its CRS."""
    crs = data.rio.crs
    result = -data
    if crs is not None:
        result = result.rio.write_crs(crs)
    return result


def same_grid(first: xr.DataArray, second: xr.DataArray) -> bool:
    if first.rio.crs != second.rio.crs or first.shape != second.shape:
        return False
    return np.array_equal(first.x.values, second.x.values) and np.array_equal(
        first.y.values, second.y.values
    )


def align_to(
    reference: xr.DataArray, data: xr.DataArray, *, method: str = "bilinear"
) -> xr.DataArray:
    """Put a layer on the reference grid; nearest for classes, bilinear for values."""
    if same_grid(reference, data):
        return data
    if data.rio.crs is None and reference.rio.crs is not None:
        data = data.rio.write_crs(reference.rio.crs)
    resampling = Resampling.nearest if method == "nearest" else Resampling.bilinear
    return data.rio.reproject_match(reference, resampling=resampling)


def weighted_sum(
    layers: list[xr.DataArray], weights: list[float], *, strict: bool = True
) -> xr.DataArray:
    """Weighted average of aligned layers, normalized by the total weight.

    With ``strict`` every layer must have a finite value at a pixel, otherwise the
    combined map is NaN there. Without it, missing layers are dropped per pixel and
    the remaining weights are renormalized.
    """
    if not layers or len(layers) != len(weights):
        raise ValueError("give one weight per layer")
    total = float(sum(weights))
    if not np.isfinite(total) or total <= 0:
        raise ValueError("weights must sum to a positive number")
    for layer in layers[1:]:
        if not same_grid(layers[0], layer):
            raise ValueError("layers are not on the same grid")

    stack = xr.concat([layer.astype(float) for layer in layers], dim="_layer")
    weight_map = xr.DataArray(
        np.asarray(weights, dtype=float),
        dims="_layer",
        coords={"_layer": np.arange(len(weights))},
    )
    valid = np.isfinite(stack)
    weighted = stack.fillna(0.0) * weight_map
    denominator = (valid * weight_map).sum("_layer")
    result = weighted.sum("_layer") / denominator
    if strict:
        result = result.where(valid.all("_layer"))
    return result.where(denominator > 0)
