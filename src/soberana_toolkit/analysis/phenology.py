"""Per-pixel vegetation phenology from a vegetation-index time series.

Wraps the vendored TIMESAT-style algorithms in :mod:`soberana_toolkit.analysis._phenolopy`
(originally PhenoloPy, Apache-2.0; see that module for the attribution) and adapts them to
this toolkit's conventions: an input ``DataArray`` named by the caller, a ``t`` (or other)
time dimension, and a ``Dataset`` of phenometrics returned without a time dimension.

The index is whatever the caller supplies: NDVI, EVI, NDMI, a moisture series. The metrics
assume a single seasonal cycle per pixel; use them on a series that covers roughly one year,
as in the PRICOS recipe.

Example, from a derived NDVI product:

    import xarray as xr
    from soberana_toolkit.analysis.phenology import phenometrics

    with xr.open_dataset("data/derived/s2_l2a_monthly/NDVI.nc", decode_coords="all") as ds:
        vi = ds["NDVI"].load()
    pheno = phenometrics(vi, time_dim="t", method="first_of_slope")

The returned variables are the PhenoloPy names: ``pos_values``/``pos_times``,
``sos_values``/``sos_times``, ``eos_values``/``eos_times``, ``los_values``,
``vos_values``/``vos_times``, ``mos_values``, ``bse_values``, ``aos_values``,
``roi_values``, ``rod_values``, ``lios_values``, ``sios_values``, ``liot_values``,
``siot_values``. Times are day-of-year integers; values are in index units.

Command line, one config per run:

    python -m soberana_toolkit.analysis.phenology config/phenology/my_site.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import rioxarray  # noqa: F401  (registers the .rio accessor)
import xarray as xr
import yaml

from soberana_toolkit.analysis import _phenolopy as _ph

# Public smoothing names mapped to the vendor's names.
_SMOOTHERS = {"savgol": "savitsky", "savitzky": "savitsky", "gaussian": "symm_gaussian"}
# Public interpolation names mapped to the vendor's names.
_INTERPOLATORS = {"linear": "interpolate_na", "fast_fill": "fast_fill"}

SOS_METHODS = (
    "first_of_slope",
    "median_of_slope",
    "seasonal_amplitude",
    "absolute_value",
    "relative_amplitude",
    "stl_trend",
)


def phenometrics(
    vi: xr.DataArray,
    *,
    time_dim: str = "t",
    interpolate: str | None = "linear",
    smooth: str | None = "savgol",
    window_length: int = 3,
    polyorder: int = 1,
    sigma: int = 1,
    method: str = "first_of_slope",
    peak_metric: str = "pos",
    base_metric: str = "bse",
    factor: float = 0.5,
    abs_value: float = 0.0,
    source_window: str | None = None,
) -> xr.Dataset:
    """Calculate phenometrics from a per-pixel vegetation-index time series.

    Parameters
    ----------
    vi:
        DataArray with a datetime dimension named ``time_dim`` and one or more spatial
        dimensions. NaNs are allowed; all-NaN pixels return NaN metrics.
    time_dim:
        Name of the datetime dimension. Renamed to ``time`` internally.
    interpolate:
        ``"linear"`` (xarray linear interpolation), ``"fast_fill"`` (PhenoloPy's
        previous-observation fill), or ``None`` to skip.
    smooth:
        ``"savgol"``, ``"gaussian"``, or ``None``. Savitzky-Golay is PhenoloPy's default.
    window_length, polyorder, sigma:
        Smoothing parameters. The window is clamped to the series length and gaps are
        linearly filled before filtering, so a short or gappy series does not raise.
    method:
        SOS/EOS method; one of :data:`SOS_METHODS`.
    peak_metric, base_metric, factor, abs_value:
        Passed to PhenoloPy's ``calc_phenometrics``. ``peak_metric`` is ``pos`` or
        ``mos``; ``base_metric`` is ``bse`` or ``vos``.
    source_window:
        Optional free-text date window recorded in the output attributes, for example
        ``"2020-01-01 to 2020-12-31 (Sentinel-2 NDVI, monthly)"``.

    Returns
    -------
    xarray.Dataset
        Phenometrics on the input spatial grid, without a time dimension (times are
        day-of-year values).
    """
    if time_dim not in vi.dims:
        raise ValueError(f"time_dim '{time_dim}' is not a dimension of the input")
    if not np.issubdtype(vi[time_dim].dtype, np.datetime64):
        raise ValueError(f"'{time_dim}' must hold datetime values")
    times = np.asarray(vi[time_dim].values).astype("datetime64[ns]")
    if not times.size:
        raise ValueError("the time dimension must not be empty")
    if np.isnat(times).any():
        raise ValueError("time values must not contain NaT")
    if np.any(np.diff(times) <= np.timedelta64(0, "ns")):
        raise ValueError("time values must be strictly increasing")
    if method not in SOS_METHODS:
        raise ValueError(f"method must be one of {SOS_METHODS}")
    if interpolate is not None and interpolate not in _INTERPOLATORS:
        raise ValueError(f"interpolate must be one of {tuple(_INTERPOLATORS)} or None")
    if smooth is not None and smooth not in _SMOOTHERS:
        raise ValueError(f"smooth must be one of {tuple(_SMOOTHERS)} or None")

    da = vi.rename({time_dim: "time"}) if time_dim != "time" else vi
    da = da.transpose("time", ...)
    ds = da.to_dataset(name="veg_index")

    if interpolate is not None:
        ds = _ph.interpolate(ds, method=_INTERPOLATORS[interpolate])
    if smooth is not None:
        ds = _ph.smooth(
            ds,
            method=_SMOOTHERS[smooth],
            window_length=window_length,
            polyorder=polyorder,
            sigma=sigma,
        )

    out = _ph.calc_phenometrics(
        ds["veg_index"],
        peak_metric=peak_metric,
        base_metric=base_metric,
        method=method,
        factor=factor,
        abs_value=abs_value,
    )

    index_units = str(vi.attrs.get("units", "index"))
    for name in ("lios_values", "sios_values", "liot_values", "siot_values"):
        if name in out:
            out[name].attrs.update(
                {
                    "units": f"{index_units} day",
                    "integration": "trapezoidal using elapsed calendar days",
                    "missing_interval_policy": (
                        "omit intervals with a non-finite endpoint"
                    ),
                }
            )

    out.attrs.update(
        {
            "phenology_source": "PhenoloPy (TIMESAT 3.3), Apache-2.0, vendored 2026-12-08",
            "phenology_method": method,
            "peak_metric": peak_metric,
            "base_metric": base_metric,
            "factor": factor,
            "interpolation": interpolate or "none",
            "smoothing": smooth or "none",
        }
    )
    if smooth == "savgol":
        out.attrs["smoothing_window"] = window_length
        out.attrs["smoothing_polyorder"] = polyorder
    elif smooth == "gaussian":
        out.attrs["smoothing_sigma"] = sigma
    if source_window is not None:
        out.attrs["source_window"] = source_window
    return out


def num_seasons(vi: xr.DataArray, *, time_dim: str = "t") -> xr.DataArray:
    """Count prominent seasonal peaks per pixel (PhenoloPy ``calc_num_seasons``)."""
    if time_dim not in vi.dims:
        raise ValueError(f"time_dim '{time_dim}' is not a dimension of the input")
    da = vi.rename({time_dim: "time"}) if time_dim != "time" else vi
    return _ph.calc_num_seasons(da.transpose("time", ...).to_dataset(name="veg_index"))


def _doy_date(year: int, doy: float | None) -> str | None:
    """Day-of-year to an ISO date string, clamped to the year length."""
    if doy is None:
        return None
    leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    day = int(min(max(round(doy), 1), 366 if leap else 365))
    return str(np.datetime64(f"{year}-01-01") + np.timedelta64(day - 1, "D"))


def annual_phenometrics(
    times,
    values,
    *,
    min_periods: int = 6,
    method: str = "first_of_slope",
    smooth: str | None = "savgol",
    window_length: int = 3,
    polyorder: int = 1,
) -> list[dict]:
    """Phenometrics per calendar year for one 1-D series.

    Useful for a browser or notebook where the user has a single class-median series rather
    than a raster cube. Each year with at least ``min_periods`` finite values is treated as
    one season. ``values`` should be raw index values, not anomalies or scaled units.

    Returns one dict per year with keys ``year``, ``periods``, ``sos``, ``pos``, ``eos`` (ISO
    date strings or None), ``los`` (days), ``peak`` (value), ``sos_value``/``pos_value``/
    ``eos_value`` (marker values for plotting), and ``note`` (why a year has no season).
    """
    days = np.asarray(times).astype("datetime64[D]")
    values = np.asarray(values, dtype=float)
    if days.ndim != 1 or days.shape != values.shape:
        raise ValueError("times and values must be 1-D arrays of equal length")

    years = days.astype("datetime64[Y]").astype(int) + 1970
    rows: list[dict] = []
    for year in np.unique(years):
        select = years == year
        t, v = days[select], values[select]
        periods = int(np.isfinite(v).sum())
        row = {
            "year": int(year),
            "periods": periods,
            "sos": None,
            "pos": None,
            "eos": None,
            "los": None,
            "peak": None,
            "sos_value": None,
            "pos_value": None,
            "eos_value": None,
            "note": "",
        }
        if periods < min_periods:
            row["note"] = f"needs at least {min_periods} periods"
            rows.append(row)
            continue

        da = xr.DataArray(
            v.reshape(-1, 1, 1),
            dims=("time", "y", "x"),
            coords={"time": t, "y": [0.0], "x": [0.0]},
        )
        try:
            out = phenometrics(
                da,
                time_dim="time",
                interpolate="linear",
                smooth=smooth,
                window_length=window_length,
                polyorder=polyorder,
                method=method,
            )
        except (TypeError, ValueError) as error:
            row["note"] = str(error)
            rows.append(row)
            continue

        def scalar(name: str, out=out) -> float | None:
            value = float(out[name].values[0, 0])
            return value if np.isfinite(value) else None

        for key, name in (("sos", "sos_times"), ("pos", "pos_times"), ("eos", "eos_times")):
            row[key] = _doy_date(int(year), scalar(name))
            row[f"{key}_value"] = scalar(f"{key}_values")
        row["los"] = scalar("los_values")
        row["peak"] = row["pos_value"]
        if row["sos"] is None or row["pos"] is None or row["eos"] is None:
            row["note"] = "season could not be resolved"
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text())
    spec = cfg["input"]
    time_dim = cfg.get("time_dim", "t")
    with xr.open_dataset(spec["path"], decode_coords="all") as ds:
        vi = ds[spec["variable"]].load()
    if time_dim not in vi.dims and "time" in vi.dims:
        time_dim = "time"

    pre = cfg.get("preprocess", {})
    out = phenometrics(
        vi,
        time_dim=time_dim,
        interpolate=pre.get("interpolate", "linear"),
        smooth=pre.get("smooth", "savgol"),
        window_length=pre.get("window_length", 3),
        polyorder=pre.get("polyorder", 1),
        sigma=pre.get("sigma", 1),
        method=cfg.get("method", "first_of_slope"),
        peak_metric=cfg.get("peak_metric", "pos"),
        base_metric=cfg.get("base_metric", "bse"),
        factor=cfg.get("factor", 0.5),
        abs_value=cfg.get("abs_value", 0.0),
        source_window=cfg.get("source_window"),
    )
    out.attrs["input"] = f"{spec['path']}:{spec['variable']}"

    out_path = Path(cfg["output"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_netcdf(out_path)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
