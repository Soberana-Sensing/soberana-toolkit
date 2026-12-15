"""Causal trailing-window features for per-pixel monthly classification.

Each output month aggregates the window ending at that month, so a prediction
for month M never uses data after M. Months with fewer than ``min_months``
finite observations are NaN.
"""

import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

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


def months_in_year(year: int) -> np.ndarray:
    """First-of-month coordinates January to December of ``year``."""
    return np.array([f"{year}-{month:02d}-01" for month in range(1, 13)], dtype="datetime64[D]")


def _entry_parts(entry) -> tuple[str, str]:
    if isinstance(entry, str):
        if "/" not in entry:
            raise ValueError(f"entry must be 'product/variable', got {entry!r}")
        product, variable = entry.split("/", 1)
        return product, variable
    return str(entry["product"]), str(entry["variable"])


def build_feature_stack(
    config: Mapping,
    derived_dir: Path,
    *,
    months: np.ndarray | None = None,
) -> xr.Dataset:
    """Assemble a trailing-window feature stack from config-listed products.

    Config schema::

        {
          "window_months": 24, "min_window_months": 6,
          "statistics": ["mean", "min", "max"],
          "temporal": [{"product": "s2_l2a_monthly", "variable": "NDVI"}, ...],
          "static": ["dem_glo30/dem", ...],
        }

    Entries may also be ``"product/variable"`` strings. Temporal variables are
    read from ``derived_dir/<product>/<variable>.nc`` and aggregated with
    :class:`WindowSpec`. Static variables are broadcast over the output months
    and must share the monthly stack coordinates exactly.
    """
    spec = WindowSpec(
        months=int(config.get("window_months", 24)),
        min_months=int(config.get("min_window_months", 6)),
        statistics=tuple(config.get("statistics", ("mean", "min", "max"))),
    )
    spec.validate()

    pieces = []
    for entry in config.get("temporal", []):
        product, variable = _entry_parts(entry)
        path = derived_dir / product / f"{variable}.nc"
        with xr.open_dataset(path, decode_coords="all") as dataset:
            if variable not in dataset.data_vars:
                raise KeyError(f"{path}: missing {variable!r}")
            data = dataset[variable].load()
        pieces.append(trailing_features(data, spec, months=months))
    if not pieces:
        raise ValueError("config lists no temporal variables")

    base = pieces[0]
    for piece in pieces[1:]:
        base = base.merge(piece)

    times = base["t"].values
    for entry in config.get("static", []):
        product, variable = _entry_parts(entry)
        path = derived_dir / product / f"{variable}.nc"
        with xr.open_dataset(path, decode_coords="all") as dataset:
            if variable not in dataset.data_vars:
                spatial = [
                    name
                    for name, value in dataset.data_vars.items()
                    if "x" in value.dims and "y" in value.dims
                ]
                if not spatial:
                    raise KeyError(f"{path}: no spatial variable")
                variable = spatial[0]
            values = np.asarray(dataset[variable].values, dtype=np.float32)
            static_x = dataset["x"].values
            static_y = dataset["y"].values
        if not np.array_equal(static_x, base["x"].values) or not np.array_equal(
            static_y, base["y"].values
        ):
            raise ValueError(f"{path}: coordinates do not match the monthly stack")
        feature_name = f"{product}_{variable}"
        base[feature_name] = (
            ("t", "y", "x"),
            np.broadcast_to(values, (times.size, *values.shape)).copy(),
            {"source": str(path)},
        )

    base.attrs.update(
        {
            "window_months": spec.months,
            "min_months": spec.min_months,
            "statistics": ",".join(spec.statistics),
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
    )
    return base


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
