"""Reduce raster layers over time and combine them into a risk index.

The browser's risk-map builder uses these helpers. A layer is reduced over a date
window, optionally inverted so low values mean high risk, scaled to [0, 1], then
combined with weights. All layers must end up on one grid before combining.
"""

import numpy as np
import rioxarray  # noqa: F401
import xarray as xr
from rasterio.enums import Resampling

REDUCERS = {
    "max": "Maximum",
    "median": "Median",
    "mean": "Mean",
    "min": "Minimum",
    "max_annual_mean": "Max of annual means",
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
    start: object,
    end: object,
    reducer: str,
    time_dim: str | None = None,
) -> xr.DataArray:
    """Reduce a temporal raster to one map over the inclusive date window.

    ``reducer`` is a key of :data:`REDUCERS`, or ``"static"`` for a raster without a
    date axis. ``max_annual_mean`` first averages each calendar year, then takes the
    per-pixel maximum across years, matching the multi-year CRSI method.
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
    keep = (times >= np.datetime64(start, "ns")) & (times <= np.datetime64(end, "ns"))
    if not keep.any():
        raise ValueError("no periods fall inside the selected window")
    window = data.isel({time_dim: keep})
    if reducer != "max_annual_mean":
        return _with_crs(getattr(window, reducer)(time_dim, skipna=True), crs)

    years = np.asarray(window[time_dim].values).astype("datetime64[Y]").astype(int) + 1970
    annual = [
        window.isel({time_dim: years == year}).mean(time_dim, skipna=True)
        for year in np.unique(years)
    ]
    result = xr.concat(annual, dim="_year").max("_year", skipna=True)
    return _with_crs(result, crs)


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
