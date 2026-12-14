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
STATISTICS = {
    "mean": "Mean",
    "median": "Median",
    "min": "Minimum",
    "max": "Maximum",
    "p25": "25th percentile",
    "p75": "75th percentile",
    "percentile": "Custom percentile",
    "integral": "Integral (AUC, value-days)",
}
WINDOWS = {
    "full": "Entire series",
    "date_range": "Date window",
    "browser_date": "Browser date",
    "rolling": "Rolling window (months)",
    "calendar_year": "Calendar year",
}
SUMMARIES = {
    "value": "Value of the single window",
    "max": "Maximum across windows",
    "mean": "Mean across windows",
    "median": "Median across windows",
    "latest": "Latest window",
}
_TIME_DIMS = ("t", "time")


def time_dimension(data: xr.DataArray) -> str | None:
    return next((name for name in _TIME_DIMS if name in data.dims), None)


def precipitation_seasons(
    precipitation: xr.DataArray, *, wet_month_count: int = 6
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Find the wettest contiguous calendar-month season from area-mean rainfall."""
    time_dim = time_dimension(precipitation)
    if time_dim is None:
        raise ValueError("precipitation needs a time dimension")
    if not 1 <= wet_month_count <= 11:
        raise ValueError("wet_month_count must be between 1 and 11")

    times = np.asarray(precipitation[time_dim].values).astype("datetime64[ns]")
    if times.size < 12:
        raise ValueError("precipitation needs at least 12 monthly observations")
    calendar_months = times.astype("datetime64[M]")
    if np.unique(calendar_months).size != times.size:
        raise ValueError("precipitation must have at most one observation per calendar month")
    month_ids = calendar_months.astype(int) % 12
    values = np.asarray(
        precipitation.transpose(time_dim, ...).values, dtype=float
    ).reshape(times.size, -1)
    valid_counts = np.isfinite(values).sum(axis=1)
    area_mean = np.divide(
        np.nansum(values, axis=1),
        valid_counts,
        out=np.full(times.size, np.nan),
        where=valid_counts > 0,
    )
    climatology = []
    for month in range(12):
        monthly = area_mean[month_ids == month]
        valid = np.isfinite(monthly)
        climatology.append(monthly[valid].mean() if valid.any() else np.nan)
    climatology = np.asarray(climatology)
    if not np.isfinite(climatology).all():
        raise ValueError("precipitation must cover every calendar month")

    rolling_totals = np.array(
        [
            sum(climatology[(start + offset) % 12] for offset in range(wet_month_count))
            for start in range(12)
        ]
    )
    start = int(np.argmax(rolling_totals))
    wet = tuple((start + offset) % 12 + 1 for offset in range(wet_month_count))
    dry = tuple(month for month in range(1, 13) if month not in wet)
    return wet, dry


def _season_start_month(months: tuple[int, ...]) -> int:
    selected = set(months)
    starts = [
        month
        for month in selected
        if (month - 2) % 12 + 1 not in selected
    ]
    if len(starts) != 1:
        raise ValueError("each season must be a contiguous calendar-month window")
    return starts[0]


def seasonal_time_features(
    data: xr.DataArray,
    *,
    wet_months: tuple[int, ...],
    dry_months: tuple[int, ...],
    min_observations_per_year: int = 1,
    min_years: int = 3,
    exceedance_threshold: float | None = None,
) -> dict[str, xr.DataArray]:
    """Summarize annual seasonal composites, robust trends and optional exceedance."""
    time_dim = time_dimension(data)
    if time_dim is None:
        raise ValueError("seasonal features need a time dimension")
    if not wet_months or not dry_months:
        raise ValueError("wet_months and dry_months must not be empty")
    all_months = (*wet_months, *dry_months)
    if (
        any(month not in range(1, 13) for month in all_months)
        or len(set(wet_months)) != len(wet_months)
        or len(set(dry_months)) != len(dry_months)
        or set(wet_months) & set(dry_months)
        or set(all_months) != set(range(1, 13))
    ):
        raise ValueError("wet_months and dry_months must partition calendar months 1 to 12")
    if min_observations_per_year < 1 or min_years < 1:
        raise ValueError("minimum observation and year counts must be positive")

    times = np.asarray(data[time_dim].values).astype("datetime64[ns]")
    calendar_months = times.astype("datetime64[M]")
    if np.unique(calendar_months).size != times.size:
        raise ValueError("seasonal features need at most one observation per calendar month")
    years = times.astype("datetime64[Y]").astype(int) + 1970
    months = calendar_months.astype(int) % 12 + 1
    if not np.isin(months, (*wet_months, *dry_months)).any():
        raise ValueError("the time series has no observations in the requested seasons")
    crs = data.rio.crs
    features: dict[str, xr.DataArray] = {}

    for season, selected_months in (("wet", wet_months), ("dry", dry_months)):
        composites = []
        composite_years = []
        selected = np.isin(months, selected_months)
        if not selected.any():
            raise ValueError(f"the time series has no observations in the {season} season")
        start_month = _season_start_month(selected_months)
        season_years = years - (months < start_month)
        for year in np.unique(season_years[selected]):
            positions = np.flatnonzero(selected & (season_years == year))
            block = data.isel({time_dim: positions})
            count = block.count(time_dim)
            composite = block.median(time_dim, skipna=True).where(
                count >= min_observations_per_year
            )
            composites.append(composite)
            composite_years.append(int(year))

        stack = xr.concat(
            composites,
            dim=xr.DataArray(composite_years, dims="_year", name="_year"),
        )
        valid_years = stack.count("_year")
        eligible = valid_years >= min_years
        features[f"{season}_median"] = _with_crs(
            stack.median("_year", skipna=True).where(eligible), crs
        )
        lower = stack.quantile(0.25, dim="_year", skipna=True)
        upper = stack.quantile(0.75, dim="_year", skipna=True)
        features[f"{season}_iqr"] = _with_crs((upper - lower).where(eligible), crs)
        features[f"{season}_valid_years"] = _with_crs(valid_years, crs)

        slopes = []
        for first in range(len(composite_years) - 1):
            for second in range(first + 1, len(composite_years)):
                delta_years = composite_years[second] - composite_years[first]
                slopes.append((stack.isel(_year=second) - stack.isel(_year=first)) / delta_years)
        if slopes:
            slope_stack = xr.concat(slopes, dim="_pair")
            trend = slope_stack.median("_pair", skipna=True).where(eligible)
        else:
            trend = stack.isel(_year=0, drop=True) * np.nan
        features[f"{season}_sen_slope_per_year"] = _with_crs(trend, crs)

        season_data = data.isel({time_dim: np.flatnonzero(selected)})
        features[f"{season}_valid_observations"] = _with_crs(
            season_data.count(time_dim), crs
        )
        if exceedance_threshold is not None:
            valid = season_data.notnull()
            fraction = (
                (season_data >= exceedance_threshold).sum(time_dim) / valid.sum(time_dim)
            ).where(valid.sum(time_dim) > 0)
            features[f"{season}_exceedance_fraction"] = _with_crs(fraction, crs)

    return features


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


def aggregate_time(
    data: xr.DataArray,
    *,
    statistic: str,
    window: str,
    summary: str = "value",
    start: object | None = None,
    end: object | None = None,
    time_value: object | None = None,
    months: int | None = None,
    percentile: float | None = None,
) -> xr.DataArray:
    """Compose a time aggregation from a statistic, a window and a summary.

    The statistic reduces one window to a map. ``full`` and ``date_range`` produce
    one window, so their summary is ``value``. ``rolling`` makes one trailing
    window per observed month, spanning that month plus the previous ``months - 1``;
    ``calendar_year`` makes one window per year. Multi-window results are collapsed
    by ``max``, ``mean``, ``median`` or ``latest`` (the window ending last).
    ``integral`` replaces the statistic with trapezoidal AUC in value-days.
    ``browser_date`` ignores the statistic and returns the exact slice.
    """
    if window not in WINDOWS:
        raise ValueError(f"unknown window {window!r}")
    if summary not in SUMMARIES:
        raise ValueError(f"unknown summary {summary!r}")
    if window != "browser_date" and statistic not in STATISTICS:
        raise ValueError(f"unknown statistic {statistic!r}")
    crs = data.rio.crs
    time_dim = time_dimension(data)
    if time_dim is None:
        raise ValueError("time aggregation needs a time dimension")
    times = np.asarray(data[time_dim].values).astype("datetime64[ns]")

    if window == "browser_date":
        if time_value is None:
            raise ValueError("browser_date requires a time_value")
        matches = np.flatnonzero(times == np.datetime64(time_value, "ns"))
        if matches.size != 1:
            raise ValueError(
                f"selected date {time_value} appears {matches.size} times in the time axis"
            )
        return _with_crs(data.isel({time_dim: int(matches[0])}, drop=True), crs)

    single = window in {"full", "date_range"}
    if single and summary != "value":
        raise ValueError("full or date_range windows use summary 'value'")
    if not single and summary == "value":
        raise ValueError(f"{window} needs a summary across windows")

    selections = _window_selections(
        times, window=window, start=start, end=end, months=months
    )
    windows = [
        _reduce_window(
            data.isel({time_dim: selection}),
            statistic=statistic,
            percentile=percentile,
        )
        for selection in selections
    ]
    if single:
        return _with_crs(windows[0], crs)
    if summary == "latest":
        return _with_crs(windows[-1], crs)
    if summary == "median":
        stack = xr.concat(windows, dim="_window")
        return _with_crs(stack.median("_window", skipna=True), crs)

    accumulator = np.asarray(windows[0].values, dtype=float)
    if summary == "max":
        for result in windows[1:]:
            accumulator = np.fmax(accumulator, np.asarray(result.values, dtype=float))
        return _with_crs(windows[0].copy(data=accumulator), crs)

    total = np.where(np.isfinite(accumulator), accumulator, 0.0)
    count = np.isfinite(accumulator).astype(int)
    for result in windows[1:]:
        values = np.asarray(result.values, dtype=float)
        finite = np.isfinite(values)
        total = total + np.where(finite, values, 0.0)
        count = count + finite
    mean = np.where(count > 0, total / count, np.nan)
    return _with_crs(windows[0].copy(data=mean), crs)


def _window_selections(
    times: np.ndarray,
    *,
    window: str,
    start: object | None,
    end: object | None,
    months: int | None,
) -> list[np.ndarray]:
    if window == "full":
        return [np.arange(times.size)]
    if window == "date_range":
        if start is None or end is None:
            raise ValueError("date_range requires a start and end date")
        keep = (times >= np.datetime64(start, "D")) & (
            times < np.datetime64(end, "D") + np.timedelta64(1, "D")
        )
        if not keep.any():
            raise ValueError("no periods inside the selected date window")
        return [np.flatnonzero(keep)]
    if window == "rolling":
        if months is None or int(months) < 1:
            raise ValueError("rolling needs a positive month count")
        month_index = times.astype("datetime64[M]").astype(int)
        return [
            np.flatnonzero(
                (month_index > anchor - int(months)) & (month_index <= anchor)
            )
            for anchor in np.unique(month_index)
        ]
    if window == "calendar_year":
        years = times.astype("datetime64[Y]").astype(int)
        return [
            np.flatnonzero(years == year) for year in np.unique(years)
        ]
    raise ValueError(f"unknown window {window!r}")


def _reduce_window(
    window_data: xr.DataArray, *, statistic: str, percentile: float | None
) -> xr.DataArray:
    time_dim = time_dimension(window_data)
    if time_dim is None:
        raise ValueError("a window needs a time dimension")
    if statistic == "integral":
        times = np.asarray(window_data[time_dim].values).astype("datetime64[ns]")
        if np.any(np.diff(times) <= np.timedelta64(0, "ns")):
            raise ValueError("time coordinates must be strictly increasing")
        values = np.asarray(
            window_data.transpose(time_dim, ...).values, dtype=float
        )
        return window_data.isel({time_dim: 0}, drop=True).copy(
            data=_trapezoid_auc(values, times)
        )
    if statistic in {"p25", "p75", "percentile"}:
        if statistic == "percentile":
            if percentile is None:
                raise ValueError("custom percentile requires a percentile value")
            fraction = float(percentile) / 100.0
        else:
            fraction = 0.25 if statistic == "p25" else 0.75
        if not 0.0 <= fraction <= 1.0:
            raise ValueError("percentile must lie between 0 and 100")
        reduced = window_data.quantile(fraction, dim=time_dim, skipna=True)
        return reduced.squeeze("quantile", drop=True) if "quantile" in reduced.dims else reduced
    if statistic in {"min", "mean", "median", "max"}:
        return getattr(window_data, statistic)(time_dim, skipna=True)
    raise ValueError(f"unknown statistic {statistic!r}")


def common_sample_positions(
    layers: list[xr.DataArray], *, max_samples: int | None = None, seed: int = 0
) -> np.ndarray:
    """Flat pixel indices finite in every layer, optionally subsampled."""
    return _finite_positions(
        _layer_matrix(layers), max_samples=max_samples, seed=seed
    )


def common_samples(
    layers: list[xr.DataArray], *, max_samples: int | None = None, seed: int = 0
) -> np.ndarray:
    """Flattened layer values at pixels finite in every layer, optionally subsampled."""
    matrix = _layer_matrix(layers)
    return matrix[
        _finite_positions(matrix, max_samples=max_samples, seed=seed)
    ]


def _finite_positions(
    matrix: np.ndarray, *, max_samples: int | None, seed: int
) -> np.ndarray:
    positions = np.flatnonzero(np.isfinite(matrix).all(axis=1))
    if max_samples is not None and positions.size > max_samples:
        rng = np.random.default_rng(seed)
        chosen = rng.choice(positions.size, size=max_samples, replace=False)
        positions = positions[np.sort(chosen)]
    return positions


def _layer_matrix(layers: list[xr.DataArray]) -> np.ndarray:
    if not layers:
        raise ValueError("give at least one layer")
    shape = layers[0].shape
    if any(layer.shape != shape for layer in layers[1:]):
        raise ValueError("layers are not on the same grid")
    return np.column_stack(
        [np.asarray(layer.values, dtype=float).ravel() for layer in layers]
    )


def pairwise_correlations(
    layers: list[xr.DataArray], *, max_samples: int = 20000, seed: int = 0
) -> np.ndarray:
    """Pearson correlation between every pair on shared finite pixels.

    The diagonal is one. Pairs with fewer than two shared pixels or a constant
    layer return NaN off the diagonal.
    """
    size = len(layers)
    result = np.eye(size)
    if size < 2:
        return result
    sample = common_samples(layers, max_samples=max_samples, seed=seed)
    if sample.shape[0] < 2:
        result[:] = np.nan
        np.fill_diagonal(result, 1.0)
        return result
    with np.errstate(invalid="ignore", divide="ignore"):
        correlations = np.corrcoef(sample, rowvar=False)
    np.fill_diagonal(correlations, 1.0)
    return correlations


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


def class_stratified_sum(
    class_codes: xr.DataArray,
    rules: dict[int, dict[str, list]],
) -> xr.DataArray:
    """Combine class-specific layers, scaling each layer within its class mask."""
    if not rules:
        raise ValueError("give at least one class rule")
    first_layers = [layer for rule in rules.values() for layer in rule["layers"]]
    if not first_layers:
        raise ValueError("class rules need at least one layer")
    reference = first_layers[0]
    classes = align_to(reference, class_codes, method="nearest")
    result = xr.full_like(reference, np.nan, dtype=float)

    for class_code, rule in rules.items():
        layers = rule["layers"]
        weights = rule["weights"]
        inversions = rule["inversions"]
        scalings = rule["scalings"]
        if not layers or not (
            len(layers) == len(weights) == len(inversions) == len(scalings)
        ):
            raise ValueError(f"class {class_code} needs matching layer settings")
        mask = classes == class_code
        prepared = []
        for layer, invert, scaling in zip(layers, inversions, scalings):
            values = align_to(reference, layer)
            if invert:
                values = invert_values(values)
            values = values.where(mask)
            prepared.append(scale_values(values, scaling))
        combined = weighted_sum(prepared, weights, strict=True).where(mask)
        result = xr.where(mask, combined, result)

    return result
