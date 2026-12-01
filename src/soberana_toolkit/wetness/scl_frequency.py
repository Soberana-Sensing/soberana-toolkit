"""Water frequency from monthly SCL water fractions, weighted by valid observations.

Each month's fraction is the share of valid observations classified as water, so
sum(fraction * n_valid) / sum(n_valid) is the share of all valid observations that were water.
Months without valid observations are excluded, not counted as dry.
"""

import argparse
from pathlib import Path

import numpy as np
import rioxarray  # noqa: F401
import xarray as xr


def scl_water_frequency(water_fraction: xr.DataArray, n_valid: xr.DataArray) -> xr.Dataset:
    water_fraction, n_valid = xr.align(water_fraction, n_valid, join="exact")
    fraction = np.asarray(water_fraction.values, dtype=float)
    counts = np.asarray(n_valid.values, dtype=float)
    usable = np.isfinite(fraction) & np.isfinite(counts) & (counts > 0)
    weighted = np.where(usable, fraction * counts, 0.0).sum(axis=0)
    total = np.where(usable, counts, 0.0).sum(axis=0)
    wetness = np.where(total > 0, weighted / np.where(total > 0, total, 1.0), np.nan)
    months = usable.sum(axis=0).astype("int16")
    dims = water_fraction.dims[1:]
    coords = {name: water_fraction[name] for name in dims}
    return xr.Dataset(
        {
            "wetness_scl": (dims, wetness, {
                "long_name": "water frequency from SCL",
                "units": "1",
                "description": "Share of valid Sentinel-2 observations classified as water "
                "(SCL class 6), pooled over all usable months and weighted by valid "
                "observations per month. 0 is always dry, 1 is always wet; NaN where no month "
                "had valid observations.",
            }),
            "n_months": (dims, months, {
                "long_name": "usable months",
                "units": "1",
                "description": "Number of months with valid observations at the pixel.",
            }),
        },
        coords=coords,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--derived", type=Path, default=Path("data/derived"))
    parser.add_argument("--out", type=Path, default=Path("data/derived/wetness/scl_water_frequency.nc"))
    args = parser.parse_args(argv)

    s2 = args.derived / "s2_l2a_monthly"
    with xr.open_dataset(s2 / "scl_water.nc", decode_coords="all") as water_ds, \
            xr.open_dataset(s2 / "n_valid.nc", decode_coords="all") as count_ds:
        result = scl_water_frequency(water_ds["scl_water"], count_ds["n_valid"])
        times = water_ds["t"].values.astype("datetime64[D]")
        crs = water_ds.rio.crs
    result.attrs.update({
        "source": f"{s2.name}/scl_water.nc, {s2.name}/n_valid.nc",
        "source_window": f"{times.min()} to {times.max()} (monthly)",
    })
    result = result.rio.write_crs(crs, grid_mapping_name="crs")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_netcdf(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
