"""Climatology, seasonal features, and forecast comparison metrics."""

import warnings

import numpy as np
import xarray as xr


def same_month_climatology(
    risk: xr.DataArray, target_month: int, *, min_years: int = 3
) -> tuple[xr.DataArray, xr.DataArray]:
    """Per-pixel median and variance of one calendar month over prior years.

    ``risk`` must end before the target month (callers slice history), so only
    prior years contribute. Both outputs are blank where fewer than
    ``min_years`` finite values exist.
    """
    time_dim = next((name for name in ("t", "time") if name in risk.dims), None)
    if time_dim is None:
        raise ValueError("risk series needs a time dimension")
    if not 1 <= target_month <= 12:
        raise ValueError("target_month must be between 1 and 12")
    times = np.asarray(risk[time_dim].values).astype("datetime64[M]")
    months = times.astype(int) % 12 + 1
    selected = risk.isel({time_dim: np.flatnonzero(months == target_month)})
    values = np.asarray(selected.values, dtype=float)
    counts = np.isfinite(values).sum(axis=0)
    with np.errstate(invalid="ignore"):
        median = np.nanmedian(values, axis=0)
        variance = np.nanvar(values, axis=0, ddof=1)
    template = risk.isel({time_dim: -1}, drop=True)
    median_da = template.copy(data=np.where(counts >= min_years, median, np.nan))
    variance_da = template.copy(data=np.where(counts >= min_years, variance, np.nan))
    median_da.attrs["description"] = (
        f"Median of calendar month {target_month} over prior years in the series."
    )
    variance_da.attrs["description"] = (
        f"Variance of calendar month {target_month} over prior years in the series; "
        "climatology predictive spread proxy."
    )
    return median_da, variance_da


def comparison_metrics(forecast: np.ndarray, observed: np.ndarray) -> dict:
    """Error metrics of a forecast array against observations on shared finite pixels."""
    forecast = np.asarray(forecast, dtype=float)
    observed = np.asarray(observed, dtype=float)
    if forecast.shape != observed.shape:
        raise ValueError("forecast and observed arrays must share a shape")
    valid = np.isfinite(forecast) & np.isfinite(observed)
    if not valid.any():
        return {"pixels": 0, "mae": None, "rmse": None, "bias": None}
    error = forecast[valid] - observed[valid]
    return {
        "pixels": int(valid.sum()),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "bias": float(error.mean()),
    }


def precipitation_seasons(
    precipitation: xr.DataArray, *, wet_month_count: int = 6
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Wettest contiguous calendar-month season from area-mean monthly rainfall."""
    time_dim = next((name for name in ("t", "time") if name in precipitation.dims), None)
    if time_dim is None:
        raise ValueError("precipitation needs a time dimension")
    if not 1 <= wet_month_count <= 11:
        raise ValueError("wet_month_count must be between 1 and 11")

    times = np.asarray(precipitation[time_dim].values).astype("datetime64[M]")
    if times.size < 12 or np.unique(times).size != times.size:
        raise ValueError("precipitation needs unique monthly observations covering a year")
    month_ids = times.astype(int) % 12
    values = np.asarray(precipitation.transpose(time_dim, ...).values, dtype=float).reshape(
        times.size, -1
    )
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
        finite = monthly[np.isfinite(monthly)]
        climatology.append(finite.mean() if finite.size else np.nan)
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
    starts = [month for month in selected if (month - 2) % 12 + 1 not in selected]
    if len(starts) != 1:
        raise ValueError("each season must be a contiguous calendar-month window")
    return starts[0]


def seasonal_risk_features(
    risk: xr.DataArray,
    wet_months: tuple[int, ...],
    dry_months: tuple[int, ...],
    *,
    min_observations_per_year: int = 3,
    min_years: int = 3,
) -> xr.Dataset:
    """Static dry/wet seasonal summaries of a monthly risk series.

    Annual composites are medians within each season-year (a season starting in
    November belongs to that November's year). Seasonal medians require at
    least ``min_years`` valid composites; counts are always reported.
    """
    time_dim = next((name for name in ("t", "time") if name in risk.dims), None)
    if time_dim is None:
        raise ValueError("risk series needs a time dimension")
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

    times = np.asarray(risk[time_dim].values).astype("datetime64[M]")
    years = times.astype("datetime64[Y]").astype(int) + 1970
    months = times.astype(int) % 12 + 1
    variables: dict[str, xr.DataArray] = {}

    for season, selected_months in (("dry", dry_months), ("wet", wet_months)):
        start_month = _season_start_month(selected_months)
        selected = np.isin(months, selected_months)
        if not selected.any():
            raise ValueError(f"risk series has no observations in the {season} season")
        season_years = years - (months < start_month)
        composites = []
        composite_years = []
        for year in np.unique(season_years[selected]):
            positions = np.flatnonzero(selected & (season_years == year))
            block = risk.isel({time_dim: positions})
            count = block.count(time_dim)
            composites.append(
                block.median(time_dim, skipna=True).where(count >= min_observations_per_year)
            )
            composite_years.append(int(year))
        stack = xr.concat(composites, dim=xr.DataArray(composite_years, dims="_year", name="_year"))
        valid_years = stack.count("_year")
        variables[f"{season}_median"] = stack.median("_year", skipna=True).where(
            valid_years >= min_years
        )
        variables[f"{season}_valid_years"] = valid_years
        variables[f"{season}_valid_observations"] = risk.isel(
            {time_dim: np.flatnonzero(selected)}
        ).count(time_dim)

    variables["dry_minus_wet"] = variables["dry_median"] - variables["wet_median"]
    times_days = times.astype("datetime64[D]")
    return xr.Dataset(
        variables,
        attrs={
            "wet_months": str(wet_months),
            "dry_months": str(dry_months),
            "source_window": f"{times_days[0]} to {times_days[-1]} (monthly)",
            "min_observations_per_year": min_observations_per_year,
            "min_years": min_years,
            "description": (
                "Seasonal medians of annual risk composites. Seasons are calendar-month "
                "windows supplied by the caller (see precipitation derivation in the "
                "building script). Heuristic proxy summaries, not measured salinity."
            ),
        },
    )


def climatology_anomalies(
    risk: xr.DataArray, *, time_dim: str = "t", min_years: int = 1
) -> xr.DataArray:
    """Anomalies from expanding same-month prior-year medians.

    For month t, the climatology is the median of the same calendar month in
    earlier years only, so anomaly at t never uses future data. Months without
    at least ``min_years`` finite prior years are NaN.
    """
    if time_dim not in risk.dims:
        raise ValueError(f"risk series has no {time_dim!r} dimension")
    if min_years < 1:
        raise ValueError("min_years must be positive")
    ordered = risk.transpose(time_dim, ...)
    times = np.asarray(ordered[time_dim].values).astype("datetime64[M]")
    months = times.astype(int) % 12 + 1
    values = np.asarray(ordered.values, dtype=float)
    anomalies = np.full(values.shape, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for month in range(1, 13):
            indices = np.flatnonzero(months == month)
            if indices.size < 2:
                continue
            month_values = values[indices]
            for position in range(1, indices.size):
                prior = month_values[:position]
                counts = np.isfinite(prior).sum(axis=0)
                climatology = np.nanmedian(prior, axis=0)
                anomalies[indices[position]] = np.where(
                    counts >= min_years, month_values[position] - climatology, np.nan
                )
    result = ordered.copy(data=anomalies)
    result.attrs = dict(risk.attrs)
    result.attrs["description"] = (
        "Anomaly from expanding same-month prior-year median climatology. "
        "First year and years with too few prior finite values are missing."
    )
    return result.transpose(*risk.dims)
