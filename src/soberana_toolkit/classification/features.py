"""Causal trailing-window features for per-pixel monthly classification.

Each output month aggregates the window ending at that month, so a prediction
for month M never uses data after M. Months with fewer than ``min_months``
finite observations are NaN.
"""

import warnings
from dataclasses import dataclass

import numpy as np
import xarray as xr
from numpy.lib.stride_tricks import sliding_window_view

STATISTICS = ("mean", "median", "iqr", "min", "max")


@dataclass(frozen=True)
class WindowSpec:
    months: int = 24
    min_months: int = 6
    statistics: tuple[str, ...] = STATISTICS

    def validate(self) -> None:
        if self.months < 1:
            raise ValueError("window months must be positive")
        if not 0 <= self.min_months <= self.months:
            raise ValueError("min_months must be between 0 and window months")
        unknown = set(self.statistics) - set(STATISTICS)
        if unknown:
            raise ValueError(f"unknown statistics: {sorted(unknown)}")


def trailing_features(
    data: xr.DataArray,
    spec: WindowSpec = WindowSpec(),
    *,
    time_dim: str = "t",
    months: np.ndarray | None = None,
    chunk_rows: int = 8,
) -> xr.Dataset:
    """Aggregate a monthly raster over a trailing window at every month.

    ``months`` limits the computed outputs to those time coordinates, which is
    much cheaper when only a training year or the latest month is needed. A
    selected month still needs a complete trailing window in the input.
    """
    spec.validate()
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be positive")
    if time_dim not in data.dims:
        raise ValueError(f"data has no {time_dim!r} dimension")
    if "y" not in data.dims or "x" not in data.dims:
        raise ValueError("data needs y and x dimensions")
    if data.sizes[time_dim] < spec.months:
        raise ValueError(
            f"data has {data.sizes[time_dim]} months, fewer than the {spec.months}-month window"
        )

    ordered = data.transpose(time_dim, "y", "x")
    values = np.asarray(ordered.values, dtype=np.float32)
    if values.ndim != 3:
        raise ValueError("data must have exactly one time dimension")
    n_times, n_rows, n_cols = values.shape
    times = np.asarray(ordered[time_dim].values)
    output_indices = _output_indices(times, months)
    padded = np.concatenate(
        [np.full((spec.months - 1, n_rows, n_cols), np.nan, dtype=np.float32), values]
    )
    outputs = {
        name: np.full((n_times, n_rows, n_cols), np.nan, dtype=np.float32)
        for name in spec.statistics
    }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for start in range(0, n_rows, chunk_rows):
            stop = min(start + chunk_rows, n_rows)
            block = padded[:, start:stop, :]
            windows = sliding_window_view(block, spec.months, axis=0)
            flat = windows[output_indices].reshape(output_indices.size, -1, spec.months)
            count = np.isfinite(flat).sum(axis=-1)
            enough = count >= spec.min_months
            for name in spec.statistics:
                result = _statistic(flat, name)
                result[~enough] = np.nan
                outputs[name][output_indices, start:stop, :] = result.reshape(
                    output_indices.size, stop - start, n_cols
                )

    selected = output_indices if months is not None else slice(None)
    coords = {
        time_dim: times[selected],
        "y": ordered["y"].values,
        "x": ordered["x"].values,
    }
    attrs = {
        "window_months": spec.months,
        "min_months": spec.min_months,
        "source_variable": data.name or "",
    }
    dataset = xr.Dataset(
        {
            f"{data.name or 'value'}_{name}": (
                (time_dim, "y", "x"),
                array[selected],
            )
            for name, array in outputs.items()
        },
        coords=coords,
        attrs=attrs,
    )
    for name in outputs:
        dataset[f"{data.name or 'value'}_{name}"].attrs.update(
            {"statistic": name, "window_months": spec.months}
        )
    return dataset


def _output_indices(
    times: np.ndarray,
    months: np.ndarray | None,
) -> np.ndarray:
    if months is None:
        return np.arange(times.size)
    selected = np.asarray(months)
    found = np.flatnonzero(np.isin(times, selected))
    if found.size != selected.size:
        missing = sorted(set(selected.tolist()) - set(times[found].tolist()))
        raise ValueError(f"months not present in data: {missing}")
    return found


def _statistic(values: np.ndarray, name: str) -> np.ndarray:
    if name == "mean":
        count = np.isfinite(values).sum(axis=-1)
        total = np.nansum(values, axis=-1)
        return np.divide(
            total,
            count,
            out=np.full(total.shape, np.nan, dtype=np.float32),
            where=count > 0,
        )
    if name == "median":
        return np.asarray(np.nanmedian(values, axis=-1), dtype=np.float32)
    if name == "iqr":
        quantiles = np.nanquantile(values, [0.25, 0.75], axis=-1)
        return np.asarray(quantiles[1] - quantiles[0], dtype=np.float32)
    if name == "min":
        return np.asarray(np.nanmin(values, axis=-1), dtype=np.float32)
    if name == "max":
        return np.asarray(np.nanmax(values, axis=-1), dtype=np.float32)
    raise ValueError(f"unknown statistic {name!r}")
