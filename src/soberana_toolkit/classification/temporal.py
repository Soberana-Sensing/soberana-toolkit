"""Temporal summaries of categorical classification rasters."""

import numpy as np
import xarray as xr


def trailing_class_frequency(
    classes: xr.DataArray,
    class_code: int,
    *,
    window_months: int = 24,
    min_valid_months: int = 18,
    valid_mask: xr.DataArray | None = None,
    time_dim: str = "t",
) -> xr.DataArray:
    """Fraction of valid monthly class maps assigned to ``class_code``.

    Only complete trailing windows are emitted. Code 0 and non-finite cells are
    excluded from the denominator by default. When ``valid_mask`` is provided,
    its finite, nonzero cells define valid observations; code 0 then counts as a
    valid month where the class rule did not match. A value is NaN when valid
    support is below ``min_valid_months``. This is recurrence frequency, not a
    calibrated probability.
    """
    if window_months < 1:
        raise ValueError("window_months must be positive")
    if not 1 <= min_valid_months <= window_months:
        raise ValueError("min_valid_months must be between 1 and window_months")
    if class_code <= 0:
        raise ValueError("class_code must be a mapped class greater than zero")
    if set(classes.dims) != {time_dim, "y", "x"}:
        raise ValueError(f"classes must have exactly {time_dim!r}, 'y', and 'x' dimensions")

    ordered = classes.transpose(time_dim, "y", "x")
    if valid_mask is not None:
        if set(valid_mask.dims) != set(classes.dims):
            raise ValueError("valid_mask must use the same dimensions as classes")
        ordered, valid_mask = xr.align(
            ordered, valid_mask.transpose(time_dim, "y", "x"), join="exact"
        )
    times = np.asarray(ordered[time_dim].values)
    if not np.issubdtype(times.dtype, np.datetime64):
        raise ValueError(f"{time_dim} must contain datetime values")
    if np.isnat(times).any() or np.any(np.diff(times) <= np.timedelta64(0, "ns")):
        raise ValueError(f"{time_dim} values must be finite and strictly increasing")
    month_starts = times.astype("datetime64[M]").astype("datetime64[ns]")
    month_numbers = times.astype("datetime64[M]").astype(np.int64)
    if not np.array_equal(times.astype("datetime64[ns]"), month_starts) or (
        month_numbers.size > 1 and np.any(np.diff(month_numbers) != 1)
    ):
        raise ValueError("time values must be consecutive month starts")

    values = np.asarray(ordered.values)
    if valid_mask is None:
        valid = np.isfinite(values) & (values > 0)
    else:
        mask_values = np.asarray(valid_mask.values)
        valid = np.isfinite(values) & np.isfinite(mask_values) & (mask_values != 0)
    target = valid & (values == class_code)
    valid_cumulative = np.concatenate(
        [np.zeros((1, *values.shape[1:]), dtype=np.int32), valid.cumsum(axis=0)],
        axis=0,
    )
    target_cumulative = np.concatenate(
        [np.zeros((1, *values.shape[1:]), dtype=np.int32), target.cumsum(axis=0)],
        axis=0,
    )
    frequency = np.full(values.shape, np.nan, dtype=np.float32)

    for stop in range(window_months, values.shape[0] + 1):
        start = stop - window_months
        valid_count = valid_cumulative[stop] - valid_cumulative[start]
        target_count = target_cumulative[stop] - target_cumulative[start]
        enough = valid_count >= min_valid_months
        frequency[stop - 1] = np.divide(
            target_count,
            valid_count,
            out=np.full(valid_count.shape, np.nan, dtype=np.float32),
            where=enough,
        )

    result = xr.DataArray(
        frequency,
        dims=ordered.dims,
        coords=ordered.coords,
        name="class_frequency",
        attrs={
            "long_name": f"trailing {window_months}-month class frequency",
            "units": "1",
            "class_code": int(class_code),
            "window_months": int(window_months),
            "min_valid_months": int(min_valid_months),
            "denominator": (
                "finite nonzero valid_mask cells"
                if valid_mask is not None
                else "finite mapped classes excluding code 0"
            ),
            "description": (
                "Share of valid class maps assigned to this code in the complete trailing "
                "window. Code 0 is excluded. This is not a calibrated probability."
            ),
        },
    )
    return result
