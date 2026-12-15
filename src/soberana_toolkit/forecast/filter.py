"""Pixelwise one-step seasonal local-trend forecasts and filtered states."""

import warnings

import numpy as np
import rioxarray  # noqa: F401
import xarray as xr
from scipy.special import expit


def _prepare_series(data: xr.DataArray, transform: str):
    time_dim = next((name for name in ("t", "time") if name in data.dims), None)
    if time_dim is None:
        raise ValueError("forecast input needs a monthly time dimension")
    if transform not in {"none", "logit"}:
        raise ValueError("transform must be 'none' or 'logit'")

    times = np.asarray(data[time_dim].values).astype("datetime64[M]")
    if times.size < 2 or np.any(np.diff(times.astype(int)) != 1):
        raise ValueError("forecast input must have consecutive monthly coordinates")
    spatial_dims = tuple(dim for dim in data.dims if dim != time_dim)
    if len(spatial_dims) != 2:
        raise ValueError("forecast input needs exactly two spatial dimensions")

    values = np.array(
        data.transpose(time_dim, *spatial_dims).values,
        dtype=np.float64,
        copy=True,
    )
    spatial_shape = values.shape[1:]
    values = values.reshape(values.shape[0], -1)
    valid = np.isfinite(values)
    if transform == "logit":
        if np.any((values[valid] < 0.0) | (values[valid] > 1.0)):
            raise ValueError("logit transform requires values in [0, 1]")
        bounded = np.clip(values[valid], 1e-4, 1.0 - 1e-4)
        values[valid] = np.log(bounded / (1.0 - bounded))

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        center = np.nanmedian(values, axis=0)
        mad = np.nanmedian(np.abs(values - center), axis=0)
    center = np.where(np.isfinite(center), center, 0.0)
    scale = 1.4826 * mad
    fallback = np.nanstd(values, axis=0)
    scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, fallback)
    scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, 1.0)
    standardized = np.where(valid, (values - center) / scale, 0.0)
    return (
        time_dim,
        spatial_dims,
        spatial_shape,
        times,
        standardized,
        valid,
        center,
        scale,
    )


def _validate_variances(variances) -> None:
    if any(not np.isfinite(value) or value <= 0 for value in variances):
        raise ValueError("state and observation variances must be finite and positive")


def _validate_structure(harmonics: int, trend: bool) -> None:
    if isinstance(harmonics, bool) or not isinstance(harmonics, (int, np.integer)):
        raise TypeError("harmonics must be a positive integer")
    if harmonics < 1:
        raise ValueError("harmonics must be at least 1")
    if not isinstance(trend, (bool, np.bool_)):
        raise TypeError("trend must be boolean")


def _state_layout(harmonics: int, trend: bool) -> tuple[int, int]:
    offset = 1 + (1 if trend else 0)
    return offset + 2 * harmonics, offset


def _design_vector(month: int, *, harmonics: int, trend: bool, angle: float) -> np.ndarray:
    values = [1.0]
    if trend:
        values.append(0.0)
    for k in range(1, harmonics + 1):
        values += [np.cos(k * angle * month), np.sin(k * angle * month)]
    return np.array(values, dtype=float)


def _initial_covariance(
    observation_variance: float, *, harmonics: int, trend: bool, scale: float = 1.0
) -> np.ndarray:
    diagonal = [observation_variance] + ([0.1] if trend else []) + [1.0] * (2 * harmonics)
    return np.diag(diagonal) * scale


def _run_filter(
    standardized: np.ndarray,
    valid: np.ndarray,
    months: np.ndarray,
    *,
    level_variance: float,
    trend_variance: float,
    seasonal_variance: float,
    observation_variance: float,
    initial_covariance: np.ndarray | None = None,
    harmonics: int = 1,
    trend: bool = True,
):
    _validate_structure(harmonics, trend)
    dim, offset = _state_layout(int(harmonics), bool(trend))
    angle = 2.0 * np.pi / 12.0
    transition = np.eye(dim)
    if trend:
        transition[0, 1] = 1.0
    process = np.diag(
        [level_variance]
        + ([trend_variance] if trend else [])
        + [seasonal_variance] * (2 * int(harmonics))
    )
    if initial_covariance is None:
        initial_covariance = _initial_covariance(
            observation_variance, harmonics=int(harmonics), trend=bool(trend)
        )

    steps, pixel_count = standardized.shape
    state = np.zeros((pixel_count, dim), dtype=np.float64)
    covariance = np.broadcast_to(initial_covariance, (pixel_count, dim, dim)).copy()
    initialized = np.zeros(pixel_count, dtype=bool)
    state_series = np.zeros((steps, pixel_count, dim), dtype=np.float32)
    level_var_series = np.zeros((steps, pixel_count), dtype=np.float32)
    innovation_series = np.full((steps, pixel_count), np.nan, dtype=np.float32)
    initialized_series = np.zeros((steps, pixel_count), dtype=bool)

    for time_index in range(steps):
        if time_index:
            active = initialized
            state[active] = state[active] @ transition.T
            covariance[active] = transition @ covariance[active] @ transition.T + process

        observed = valid[time_index]
        new = observed & ~initialized
        state[new, 0] = standardized[time_index, new]
        initialized[new] = True
        update = observed & ~new
        month = int(months[time_index])
        observation = _design_vector(
            month, harmonics=int(harmonics), trend=bool(trend), angle=angle
        )
        if update.any():
            projected = covariance[update] @ observation
            innovation_variance = projected @ observation + observation_variance
            gain = projected / innovation_variance[:, None]
            innovation = standardized[time_index, update] - state[update] @ observation
            innovation_series[time_index, update] = innovation / np.sqrt(innovation_variance)
            state[update] += gain * innovation[:, None]
            covariance[update] -= np.einsum("ni,nj->nij", gain, projected)
            covariance[update] = 0.5 * (covariance[update] + covariance[update].transpose(0, 2, 1))

        state_series[time_index] = state
        level_var_series[time_index] = covariance[:, 0, 0]
        initialized_series[time_index] = initialized

    return {
        "state_series": state_series,
        "level_var_series": level_var_series,
        "innovation_series": innovation_series,
        "initialized_series": initialized_series,
        "state": state,
        "covariance": covariance,
        "initialized": initialized,
        "transition": transition,
        "process": process,
        "angle": angle,
        "offset": offset,
        "dim": dim,
    }


def kalman_forecast(
    data: xr.DataArray,
    *,
    transform: str = "none",
    min_observations: int = 36,
    level_variance: float = 0.02,
    trend_variance: float = 0.001,
    seasonal_variance: float = 0.01,
    observation_variance: float = 0.25,
    p0_scale: float = 1.0,
    harmonics: int = 1,
    trend: bool = True,
) -> xr.Dataset:
    """Forecast one monthly step from observations available through the final month.

    Values are robustly standardized per pixel before filtering. The model uses a
    local linear trend (optional) and annual harmonics. Seasonal amplitude and
    peak month describe the fundamental harmonic. Missing observations only
    trigger the state prediction step.
    """
    if min_observations < 2:
        raise ValueError("min_observations must be at least 2")
    if not np.isfinite(p0_scale) or p0_scale <= 0:
        raise ValueError("p0_scale must be finite and positive")
    _validate_structure(harmonics, trend)
    harmonics = int(harmonics)
    trend = bool(trend)
    _validate_variances((level_variance, trend_variance, seasonal_variance, observation_variance))
    time_dim, spatial_dims, spatial_shape, times, standardized, valid, center, scale = (
        _prepare_series(data, transform)
    )
    observation_count = valid.sum(axis=0)
    months = times.astype(int) % 12
    run = _run_filter(
        standardized,
        valid,
        months,
        level_variance=level_variance,
        trend_variance=trend_variance,
        seasonal_variance=seasonal_variance,
        observation_variance=observation_variance,
        initial_covariance=_initial_covariance(
            observation_variance, harmonics=harmonics, trend=trend, scale=p0_scale
        ),
        harmonics=harmonics,
        trend=trend,
    )
    state = run["state"]
    covariance = run["covariance"]
    initialized = run["initialized"]
    transition = run["transition"]
    process = run["process"]
    angle = run["angle"]
    last_innovation_z = run["innovation_series"][-1].astype(np.float64).copy()

    active = (observation_count >= min_observations) & initialized
    target_month_index = int((times[-1] + np.timedelta64(1, "M")).astype(int) % 12)
    observation = _design_vector(target_month_index, harmonics=harmonics, trend=trend, angle=angle)
    forecast_state = state @ transition.T
    forecast_covariance = transition @ covariance @ transition.T + process
    forecast_standardized = forecast_state @ observation
    state_variance = np.einsum("i,nij,j->n", observation, forecast_covariance, observation)
    forecast_variance = state_variance + observation_variance
    forecast = center + scale * forecast_standardized
    state_variance *= scale**2
    forecast_variance *= scale**2
    level = center + scale * state[:, 0]
    level_variance_out = covariance[:, 0, 0] * scale**2
    offset = run["offset"]
    if trend:
        trend_per_year = state[:, 1] * scale * 12.0
    else:
        trend_per_year = np.zeros(state.shape[0], dtype=np.float64)
    seasonal_amplitude = np.hypot(state[:, offset], state[:, offset + 1]) * scale
    seasonal_peak_month = (np.arctan2(state[:, offset + 1], state[:, offset]) / angle + 1.0) % 12.0
    seasonal_peak_month = np.where(seasonal_peak_month == 0.0, 12.0, seasonal_peak_month)
    latest_observed = valid[-1]
    if transform == "logit":
        forecast = expit(forecast)
        delta = forecast * (1.0 - forecast)
        state_variance *= delta**2
        forecast_variance *= delta**2
    forecast[~active] = np.nan
    state_variance[~active] = np.nan
    forecast_variance[~active] = np.nan
    level[~active] = np.nan
    level_variance_out[~active] = np.nan
    trend_per_year[~active] = np.nan
    seasonal_amplitude[~active] = np.nan
    seasonal_peak_month[~active] = np.nan
    last_innovation_z[~latest_observed] = np.nan
    last_innovation_z[~active] = np.nan

    target_month = times[-1] + np.timedelta64(1, "M")
    template = data.isel({time_dim: -1}, drop=True).transpose(*spatial_dims)

    def output(values: np.ndarray, name: str, description: str) -> xr.DataArray:
        layer = template.copy(data=values.reshape(spatial_shape)).expand_dims(
            {time_dim: [target_month.astype("datetime64[ns]")]}
        )
        layer.name = name
        layer.attrs = dict(data.attrs)
        layer.attrs["description"] = description
        return layer

    return xr.Dataset(
        {
            "forecast": output(
                forecast,
                "forecast",
                "One-month-ahead forecast from filtered history; not a salinity measurement.",
            ),
            "state_variance": output(
                state_variance,
                "state_variance",
                "Variance of the one-step latent-state forecast.",
            ),
            "level": output(level, "level", "Filtered local level at the final input month."),
            "level_variance": output(
                level_variance_out,
                "level_variance",
                "Variance of the filtered local level.",
            ),
            "trend_per_year": output(
                trend_per_year,
                "trend_per_year",
                "Filtered local trend in source units per year.",
            ),
            "seasonal_amplitude": output(
                seasonal_amplitude,
                "seasonal_amplitude",
                "Filtered annual harmonic amplitude in source units.",
            ),
            "seasonal_peak_month": output(
                seasonal_peak_month,
                "seasonal_peak_month",
                "Calendar month of the fitted annual harmonic maximum; 1 to 12.",
            ),
            "innovation_zscore": output(
                last_innovation_z,
                "innovation_zscore",
                "Standardized innovation for the final input month; missing if unobserved.",
            ),
            "forecast_variance": output(
                forecast_variance,
                "forecast_variance",
                "Predictive variance including observation noise.",
            ),
            "observation_count": output(
                observation_count.astype(np.float32),
                "observation_count",
                "Count of finite monthly observations used by the filter.",
            ),
        },
        attrs={
            "model": "local_linear_trend_annual_harmonic_kalman_filter",
            "forecast_origin": str(times[-1]),
            "forecast_month": str(target_month),
            "min_observations": min_observations,
            "p0_scale": p0_scale,
            "annual_harmonics": harmonics,
            "trend": int(trend),
            "transform": transform,
            "state_features_use_filtered_state": 1,
            "smoother_used": 0,
            "interpretation": "forecast of the source proxy series, not calibrated salinity",
        },
    )


def kalman_filter_states(
    data: xr.DataArray,
    *,
    transform: str = "none",
    level_variance: float = 0.02,
    trend_variance: float = 0.001,
    seasonal_variance: float = 0.01,
    observation_variance: float = 0.25,
    harmonics: int = 1,
    trend: bool = True,
) -> xr.Dataset:
    """Causal filtered states for every input month.

    State at month t uses observations through t only. Level, trend, and seasonal
    quantities are in transformed (e.g. logit) units, converted back out of the
    per-pixel robust standardisation but not inverse-transformed. Seasonal
    amplitude and peak month describe the fundamental harmonic.
    """
    _validate_structure(harmonics, trend)
    harmonics = int(harmonics)
    trend = bool(trend)
    _validate_variances((level_variance, trend_variance, seasonal_variance, observation_variance))
    time_dim, spatial_dims, spatial_shape, times, standardized, valid, center, scale = (
        _prepare_series(data, transform)
    )
    months = times.astype(int) % 12
    run = _run_filter(
        standardized,
        valid,
        months,
        level_variance=level_variance,
        trend_variance=trend_variance,
        seasonal_variance=seasonal_variance,
        observation_variance=observation_variance,
        harmonics=harmonics,
        trend=trend,
    )
    angle = run["angle"]
    offset = run["offset"]
    state_series = run["state_series"].astype(np.float64)
    initialized = run["initialized_series"]

    def masked(values: np.ndarray) -> np.ndarray:
        result = values.copy()
        result[~initialized] = np.nan
        return result

    level = masked(center + scale * state_series[:, :, 0])
    level_variance_out = masked(run["level_var_series"].astype(np.float64) * scale**2)
    if trend:
        trend_per_year = masked(state_series[:, :, 1] * scale * 12.0)
    else:
        trend_per_year = masked(np.zeros(state_series.shape[:2], dtype=np.float64))
    seasonal_amplitude = masked(
        np.hypot(state_series[:, :, offset], state_series[:, :, offset + 1]) * scale
    )
    peak = (
        np.arctan2(state_series[:, :, offset + 1], state_series[:, :, offset]) / angle + 1.0
    ) % 12.0
    peak = np.where(peak == 0.0, 12.0, peak)
    seasonal_peak_month = masked(peak)
    innovation = run["innovation_series"].astype(np.float64)
    cumulative_count = np.cumsum(valid, axis=0).astype(np.float32)

    template = data.transpose(time_dim, *spatial_dims)

    def output(values: np.ndarray, name: str, description: str) -> xr.DataArray:
        layer = template.copy(data=values.reshape((times.size, *spatial_shape)))
        layer.name = name
        layer.attrs = dict(data.attrs)
        layer.attrs["description"] = description
        return layer

    return xr.Dataset(
        {
            "level": output(level, "level", "Filtered local level each month, transformed units."),
            "level_variance": output(
                level_variance_out,
                "level_variance",
                "Variance of the filtered local level each month, transformed units.",
            ),
            "trend_per_year": output(
                trend_per_year,
                "trend_per_year",
                "Filtered local trend per year each month, transformed units.",
            ),
            "seasonal_amplitude": output(
                seasonal_amplitude,
                "seasonal_amplitude",
                "Filtered annual harmonic amplitude each month, transformed units.",
            ),
            "seasonal_peak_month": output(
                seasonal_peak_month,
                "seasonal_peak_month",
                "Calendar month of fitted annual harmonic maximum each month; 1 to 12.",
            ),
            "innovation_zscore": output(
                innovation,
                "innovation_zscore",
                "Standardized one-step innovation each month; missing at first observation.",
            ),
            "observation_count": output(
                cumulative_count,
                "observation_count",
                "Cumulative finite monthly observations through each month.",
            ),
        },
        attrs={
            "model": "local_linear_trend_annual_harmonic_kalman_filter",
            "transform": transform,
            "annual_harmonics": harmonics,
            "trend": int(trend),
            "smoother_used": 0,
            "causal": 1,
            "interpretation": (
                "Filtered states use observations through each month only. "
                "Level/trend/amplitude are in transformed units."
            ),
        },
    )
