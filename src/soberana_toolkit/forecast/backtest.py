"""Rolling-origin forecast scoring helpers shared by project backtests."""

import warnings
from collections.abc import Callable, Iterable

import numpy as np
import xarray as xr


def metric_sums(
    prediction: np.ndarray,
    actual: np.ndarray,
    valid: np.ndarray | None = None,
) -> dict:
    """Pixel count and error sums over shared finite pixels."""
    prediction = np.asarray(prediction, dtype=float)
    actual = np.asarray(actual, dtype=float)
    if prediction.shape != actual.shape:
        raise ValueError("prediction and actual arrays must share a shape")
    if valid is None:
        valid = np.isfinite(prediction) & np.isfinite(actual)
    if not valid.any():
        return {
            "pixels": 0,
            "absolute_error_sum": 0.0,
            "squared_error_sum": 0.0,
            "error_sum": 0.0,
        }
    error = prediction[valid] - actual[valid]
    return {
        "pixels": int(valid.sum()),
        "absolute_error_sum": float(np.abs(error).sum()),
        "squared_error_sum": float((error**2).sum()),
        "error_sum": float(error.sum()),
    }


def metrics_from_sums(sums: dict) -> dict:
    """MAE, RMSE, and bias from a :func:`metric_sums` result."""
    pixels = sums["pixels"]
    if not pixels:
        return {"pixels": 0, "mae": None, "rmse": None, "bias": None}
    return {
        "pixels": int(pixels),
        "mae": sums["absolute_error_sum"] / pixels,
        "rmse": float(np.sqrt(sums["squared_error_sum"] / pixels)),
        "bias": sums["error_sum"] / pixels,
    }


def summarise_metrics(origins: list[dict], method: str) -> dict:
    """Pool per-origin metric sums for one method into pixel-month scores."""
    rows = [item[method] for item in origins if item[method]["pixels"]]
    pixels = sum(row["pixels"] for row in rows)
    if not pixels:
        return {"pixel_months": 0, "mae": None, "rmse": None, "bias": None}
    return {
        "pixel_months": pixels,
        "mae": sum(row["absolute_error_sum"] for row in rows) / pixels,
        "rmse": float(np.sqrt(sum(row["squared_error_sum"] for row in rows) / pixels)),
        "bias": sum(row["error_sum"] for row in rows) / pixels,
    }


def monthly_mae(origins: list[dict], method: str) -> np.ndarray:
    """Per-origin MAE for one method, NaN where an origin has no pixels."""
    values = []
    for item in origins:
        row = item[method]
        values.append(row["absolute_error_sum"] / row["pixels"] if row["pixels"] else np.nan)
    return np.asarray(values, dtype=float)


def bootstrap_month_diff(
    monthly_a: Iterable[float],
    monthly_b: Iterable[float],
    *,
    reps: int = 2000,
    seed: int = 42,
) -> dict:
    """Month-block bootstrap CI for mean(MAE_a − MAE_b) over paired months."""
    a = np.asarray(list(monthly_a), dtype=float)
    b = np.asarray(list(monthly_b), dtype=float)
    valid = np.isfinite(a) & np.isfinite(b)
    diffs = a[valid] - b[valid]
    if diffs.size == 0:
        return {
            "mean_diff": None,
            "ci_low": None,
            "ci_high": None,
            "prob_diff_nonnegative": None,
        }
    rng = np.random.default_rng(seed)
    samples = np.array(
        [rng.choice(diffs, size=diffs.size, replace=True).mean() for _ in range(reps)]
    )
    return {
        "mean_diff": float(diffs.mean()),
        "ci_low": float(np.percentile(samples, 2.5)),
        "ci_high": float(np.percentile(samples, 97.5)),
        "prob_diff_nonnegative": float((samples >= 0).mean()),
    }


def interval_coverage(error: np.ndarray, standard_error: np.ndarray, z: float) -> float | None:
    """Fraction of errors within ``±z`` standard errors (normal interval)."""
    error = np.asarray(error, dtype=float)
    standard_error = np.asarray(standard_error, dtype=float)
    valid = np.isfinite(error) & np.isfinite(standard_error) & (standard_error > 0)
    if not valid.any():
        return None
    return float((np.abs(error[valid]) <= z * standard_error[valid]).mean())


def innovation_stats(z_series: np.ndarray) -> dict:
    """Variance and lag-1 autocorrelation of pooled innovations.

    ``z_series`` shape is (origins, pixels); lag-1 pairs consecutive origins
    at the same pixel.
    """
    series = np.asarray(z_series, dtype=float)
    if series.ndim != 2:
        raise ValueError("z_series must be two-dimensional (origins, pixels)")
    finite = series[np.isfinite(series)]
    pairs = [
        (series[i, j], series[i + 1, j])
        for i in range(series.shape[0] - 1)
        for j in range(series.shape[1])
        if np.isfinite(series[i, j]) and np.isfinite(series[i + 1, j])
    ]
    lag1 = None
    if len(pairs) > 2:
        first = np.array([pair[0] for pair in pairs], dtype=float)
        second = np.array([pair[1] for pair in pairs], dtype=float)
        if np.std(first) > 0 and np.std(second) > 0:
            lag1 = float(np.corrcoef(first, second)[0, 1])
    return {
        "variance": float(np.var(finite, ddof=1)) if finite.size > 1 else None,
        "lag1_autocorrelation": lag1,
        "count": int(finite.size),
    }


def stratified_summary(
    values: np.ndarray,
    stratum: np.ndarray,
    *,
    bins: int = 5,
) -> list[dict]:
    """Summarise ``values`` within quantile bins of a per-pixel stratum.

    Rows carry bin index, stratum range, pixel count, and mean/median of the
    values in the bin, over pixels finite in both arrays.
    """
    values = np.asarray(values, dtype=float).ravel()
    stratum = np.asarray(stratum, dtype=float).ravel()
    if values.shape != stratum.shape:
        raise ValueError("values and stratum must share a shape")
    if bins < 1:
        raise ValueError("bins must be positive")
    valid = np.isfinite(values) & np.isfinite(stratum)
    if not valid.any():
        return []
    edges = np.unique(np.nanpercentile(stratum[valid], np.linspace(0, 100, bins + 1)))
    if edges.size < 2:
        return [
            {
                "bin": 0,
                "lo": float(edges[0]),
                "hi": float(edges[0]),
                "count": int(valid.sum()),
                "mean": float(np.mean(values[valid])),
                "median": float(np.median(values[valid])),
            }
        ]
    assignment = np.digitize(stratum[valid], edges[1:-1], right=False)
    selected_values = values[valid]
    rows = []
    for index in range(edges.size - 1):
        in_bin = assignment == index
        if not in_bin.any():
            continue
        bin_values = selected_values[in_bin]
        rows.append(
            {
                "bin": int(index),
                "lo": float(edges[index]),
                "hi": float(edges[index + 1]),
                "count": int(in_bin.sum()),
                "mean": float(np.mean(bin_values)),
                "median": float(np.median(bin_values)),
            }
        )
    return rows


def p0_sensitivity(
    forecast_fn: Callable[[float], np.ndarray],
    scales: Iterable[float] = (0.1, 10.0),
) -> dict:
    """Forecast change when the initial covariance is scaled away from 1."""
    baseline = np.asarray(forecast_fn(1.0), dtype=float)
    result = {}
    for scale in scales:
        change = np.asarray(forecast_fn(float(scale)), dtype=float) - baseline
        finite = np.isfinite(change)
        result[f"scale_{scale:g}"] = {
            "max_abs_change": float(np.nanmax(np.abs(change[finite]))) if finite.any() else None,
            "rms_change": float(np.sqrt(np.mean(change[finite] ** 2))) if finite.any() else None,
        }
    return result


def origin_innovation_summary(z_values: np.ndarray) -> dict:
    """Pooled innovation summary for one origin month across pixels."""
    values = np.asarray(z_values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "variance": None,
            "frac_abs_gt_2": None,
            "frac_abs_gt_3": None,
        }
    return {
        "count": int(finite.size),
        "mean": float(finite.mean()),
        "median": float(np.median(finite)),
        "variance": float(np.var(finite, ddof=1)) if finite.size > 1 else None,
        "frac_abs_gt_2": float((np.abs(finite) > 2).mean()),
        "frac_abs_gt_3": float((np.abs(finite) > 3).mean()),
    }


def innovation_maps(innovation: xr.DataArray, *, time_dim: str = "t") -> xr.Dataset:
    """Per-pixel innovation variance and lag-1 autocorrelation over time.

    Well-calibrated white innovations give variance near 1 and lag-1 near 0.
    Variance needs at least 3 finite values, lag-1 at least 10 finite
    consecutive pairs, else NaN.
    """
    if time_dim not in innovation.dims:
        raise ValueError(f"innovation series has no {time_dim!r} dimension")
    ordered = innovation.transpose(time_dim, ...)
    values = np.asarray(ordered.values, dtype=float)
    spatial_shape = values.shape[1:]
    flat = values.reshape(values.shape[0], -1)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        variance = np.nanvar(flat, axis=0, ddof=1)
    counts = np.isfinite(flat).sum(axis=0)
    variance = np.where(counts >= 3, variance, np.nan)

    first = flat[:-1]
    second = flat[1:]
    pairs = np.isfinite(first) & np.isfinite(second)
    first_clean = np.where(pairs, first, 0.0)
    second_clean = np.where(pairs, second, 0.0)
    n = pairs.sum(axis=0).astype(float)
    sum_first = first_clean.sum(axis=0)
    sum_second = second_clean.sum(axis=0)
    sum_first2 = (first_clean**2).sum(axis=0)
    sum_second2 = (second_clean**2).sum(axis=0)
    sum_cross = (first_clean * second_clean).sum(axis=0)
    numerator = n * sum_cross - sum_first * sum_second
    denominator = np.sqrt(
        np.maximum(n * sum_first2 - sum_first**2, 0.0)
        * np.maximum(n * sum_second2 - sum_second**2, 0.0)
    )
    lag1 = np.divide(
        numerator,
        denominator,
        out=np.full(numerator.shape, np.nan),
        where=(n >= 10) & (denominator > 0),
    )

    def layer(values_flat: np.ndarray, name: str, description: str) -> xr.DataArray:
        result = ordered.isel({time_dim: 0}, drop=True).copy(
            data=values_flat.reshape(spatial_shape)
        )
        result.name = name
        result.attrs = dict(innovation.attrs)
        result.attrs["description"] = description
        return result

    return xr.Dataset(
        {
            "innovation_variance": layer(
                variance,
                "innovation_variance",
                "Per-pixel variance of standardized innovations over time; near 1 if calibrated.",
            ),
            "innovation_lag1": layer(
                lag1,
                "innovation_lag1",
                "Per-pixel lag-1 autocorrelation of standardized innovations; near 0 if white.",
            ),
        },
        attrs={
            "source_window": (
                f"{str(ordered[time_dim].values[0])[:10]} to "
                f"{str(ordered[time_dim].values[-1])[:10]} (monthly)"
            ),
            "interpretation": (
                "Innovation diagnostics for a Kalman filter. Variance near 1 and "
                "lag-1 near 0 indicate a well-specified filter."
            ),
        },
    )
