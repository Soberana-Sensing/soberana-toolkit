"""PRICOS paddy rice index from Sentinel-2 NDVI/MNDWI and Sentinel-1 VH time series.

Follows Lou et al. (2025), Remote Sensing 17(4):692, doi:10.3390/rs17040692, as reproduced in
FAO UN Handbook ch. 15 (https://fao-eostat.github.io/UN-Handbook/ct_china.html, read 2026-12-02).

NDVI and MNDWI are smoothed with a third-order harmonic fit; VH is used as observed. Phenological
windows (transplanting, peak) are given as day-of-year ranges, not detected from samples.

Run it from the root of the consuming project, with the toolkit installed in that project's
environment:

    python -m soberana_toolkit.rice.prico config/prico/my_site.yaml

The config names the three inputs and the run parameters:

    source_window: "2019-01-01 to 2019-12-31 (Sentinel-1 VH, Sentinel-2 NDVI and MNDWI)"
    inputs:            # one netCDF per variable
      ndvi:   {path: data/derived/s2_l2a_monthly/NDVI.nc,  variable: NDVI}
      mndwi:  {path: data/derived/s2_l2a_monthly/MNDWI.nc, variable: MNDWI}
      vh:     {path: data/derived/s1_grd_monthly/sigma0_vh_db_desc.nc, variable: sigma0_vh_db_desc}
    years: [2019, 2019]                 # inclusive range
    windows:
      transplanting_doy: [135, 166]     # day-of-year, inclusive
      peak_doy: [190, 240]
    threshold: 0.6                      # PRICOS >= threshold becomes paddy = 1
    doy_offset: 0                       # optional day shift applied before doy windows
    timeline: weekly_2016_2025          # optional; season steps come from this timeline
    output: data/derived/prico/my_site.nc

Paths in the config are resolved against the working directory, so `data/derived/...` is the
consuming project's `data/derived/`, not the toolkit repository's. Nothing under `data/derived/`
is scanned or discovered: the three files named in `inputs` are the only data read. Give absolute
paths to run from anywhere else.

Each input must be a netCDF with a dated `t` dimension (monthly composites are what the recipe
expects) and the same spatial dimensions. NDVI and MNDWI are unitless indices in [-1, 1] and VH is
in dB. The spatial grid and CRS are taken from the NDVI file; `t` must be a datetime coordinate
because seasons are sliced by year.

Output is one step per year holding `prico`, the `paddy` mask, and per-season diagnostics (masked
and clipped pixel counts, months missing a composite). PRICOS is an annual product, so its time
axis is the first of January of each season, not the project timeline: the browser resolves a
chosen date to its season year. When `timeline` is set, each season is the set of timeline steps
whose midpoint falls in that year, so a week labelled in December that runs into January is
counted once. Every one of those steps must exist in the inputs, otherwise the run stops and
names the first missing one. Without `timeline`, a season is every step labelled in the calendar
year, which is right for monthly composites but drops the boundary week of a weekly series.

See `examples/config/prico/huachuan_2019.yaml` for a complete config.
"""

import argparse
from pathlib import Path

import numpy as np
import rioxarray  # noqa: F401
import xarray as xr
import yaml

from soberana_toolkit.timeline import expected_period_starts, load_timeline

PERIOD_DAYS = 365.25
EVAL_DOY = np.arange(1, 366)


def harmonic_smooth(values: np.ndarray, doy: np.ndarray, eval_doy: np.ndarray, order: int = 3) -> np.ndarray:
    """Least-squares harmonic fit per pixel. values (T, N) with NaN gaps -> (len(eval_doy), N)."""
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)
    y = np.where(valid, values, 0.0)

    def design(d: np.ndarray) -> np.ndarray:
        cols = [np.ones_like(d, dtype=float)]
        for k in range(1, order + 1):
            w = 2 * np.pi * k * d / PERIOD_DAYS
            cols += [np.cos(w), np.sin(w)]
        return np.stack(cols, axis=1)

    x = design(np.asarray(doy, dtype=float))
    k = x.shape[1]
    gram = np.einsum("tn,ti,tj->nij", valid.astype(float), x, x) + 1e-9 * np.eye(k)
    rhs = np.einsum("tn,ti,tn->ni", valid.astype(float), x, y)
    coef = np.linalg.solve(gram, rhs[..., None])[..., 0]
    coef[valid.sum(axis=0) < k] = np.nan
    return (design(np.asarray(eval_doy, dtype=float)) @ coef.T)


def _extreme(values: np.ndarray, doy: np.ndarray, window: tuple[int, int], use_max: bool):
    """Extreme value within a doy window per pixel, and the doy where it occurs. NaN if none valid."""
    lo, hi = window
    sel = (doy >= lo) & (doy <= hi)
    if not sel.any():
        raise ValueError(f"no observations in doy window {lo}-{hi}")
    v, d = values[sel], doy[sel]
    fill = np.where(np.isfinite(v), v, -np.inf if use_max else np.inf)
    idx = fill.argmax(0) if use_max else fill.argmin(0)
    val = np.take_along_axis(v, idx[None], 0)[0]
    at = d[idx].astype(float)
    empty = ~np.isfinite(val)
    return np.where(empty, np.nan, val), np.where(empty, np.nan, at)


def _mask_outside(values: np.ndarray, lower: float, upper: float) -> tuple[np.ndarray, int]:
    """Set fitted values outside [lower, upper] to NaN; count pixels with any such value."""
    bad = np.isfinite(values) & ((values < lower) | (values > upper))
    return np.where(bad, np.nan, values), int(bad.any(axis=0).sum())


def _window_observed(values: np.ndarray, doy: np.ndarray, window: tuple[int, int]) -> np.ndarray:
    """Pixels with at least one finite observation inside a day-of-year window."""
    lo, hi = window
    inside = (doy >= lo) & (doy <= hi)
    if not inside.any():
        return np.zeros(values.shape[1], dtype=bool)
    return np.isfinite(values[inside]).any(axis=0)


def prico(
    ndvi: np.ndarray,
    mndwi: np.ndarray,
    vh: np.ndarray,
    obs_doy: np.ndarray,
    vh_doy: np.ndarray,
    transplanting: tuple[int, int],
    peak: tuple[int, int],
    threshold: float = 0.6,
) -> dict[str, np.ndarray | int]:
    """PRICOS per pixel. Inputs (T, N) with N flattened pixels; returns (N,) arrays plus counts."""
    ndvi_s, ndvi_masked = _mask_outside(harmonic_smooth(ndvi, obs_doy, EVAL_DOY), -1.0, 1.0)
    mndwi_s, mndwi_masked = _mask_outside(harmonic_smooth(mndwi, obs_doy, EVAL_DOY), -1.0, 1.0)

    p1, _ = _extreme(ndvi_s, EVAL_DOY, transplanting, use_max=False)
    p2, _ = _extreme(ndvi_s, EVAL_DOY, peak, use_max=True)
    p3, _ = _extreme(mndwi_s, EVAL_DOY, transplanting, use_max=True)
    p4, p4_doy = _extreme(np.asarray(vh, dtype=float), np.asarray(vh_doy, dtype=float), transplanting, use_max=False)
    p5, p5_doy = _extreme(np.asarray(vh, dtype=float), np.asarray(vh_doy, dtype=float), peak, use_max=True)

    # Do not take an extreme from a window that has no source observation: that is interpolation, not data.
    ndvi_transplant = _window_observed(ndvi, obs_doy, transplanting)
    ndvi_peak = _window_observed(ndvi, obs_doy, peak)
    mndwi_transplant = _window_observed(mndwi, obs_doy, transplanting)
    p1 = np.where(ndvi_transplant, p1, np.nan)
    p2 = np.where(ndvi_peak, p2, np.nan)
    p3 = np.where(mndwi_transplant, p3, np.nan)

    f_a = 1 - p1**2
    f_b = np.where(p2 > 0, 1 - (1 - p2) ** 2, 0.0)
    # Paper prose and reference code: water (p3 >= 0) scores 1, non-water scores its distance to 0.
    f_c = np.where(p3 >= 0, 1.0, 1 + p3)
    h = p5 - p4
    l = p5_doy - p4_doy
    # l <= 0 means the VH minimum follows the maximum; recipe gives no value there.
    alpha = np.arctan(30 * h / np.where(l > 0, l, np.nan))
    f_h = 2 * alpha / np.pi

    raw = f_a * f_b * f_c * f_h
    clipped = np.isfinite(raw) & ((raw < 0) | (raw > 1))
    index = np.clip(raw, 0.0, 1.0)
    return {
        "prico": index,
        "paddy": np.where(np.isfinite(index), (index >= threshold).astype("float32"), np.nan),
        "p1": p1, "p2": p2, "p3": p3, "p4": p4, "p4_doy": p4_doy, "p5": p5, "p5_doy": p5_doy,
        "f_a": f_a, "f_b": f_b, "f_c": f_c, "f_h": f_h,
        "ndvi_masked": ndvi_masked, "mndwi_masked": mndwi_masked,
        "prico_clipped": int(clipped.sum()),
    }


def _open(spec: dict) -> xr.DataArray:
    with xr.open_dataset(spec["path"], decode_coords="all") as ds:
        da = ds[spec["variable"]].load()
    return da.transpose("t", ...)


def _season_steps(timeline, year: int) -> list[np.datetime64]:
    """Timeline steps belonging to a season, decided by each step's midpoint.

    A week labelled 2025-12-28 runs into 2026; the midpoint keeps it in 2025, so no step is
    counted in two seasons.
    """
    starts = expected_period_starts(timeline)
    if not starts:
        raise ValueError(
            f"timeline '{timeline.name}' period '{timeline.period}' has no fixed step calendar")
    dates = [np.datetime64(d, "D") for d in starts]
    gap = dates[-1] - dates[-2] if len(dates) > 1 else np.timedelta64(1, "D")
    want = np.datetime64(f"{year}-01-01", "Y")
    return [s for s in dates if (s + gap // 2).astype("datetime64[Y]") == want]


def _season(
    da: xr.DataArray, year: int, offset_days: float, bounded: bool,
    steps: list[np.datetime64] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    # With a timeline, take exactly its steps; without one, every step labelled in the year.
    sub = da.sel(t=list(steps)) if steps is not None else da.sel(t=slice(f"{year}-01-01", f"{year}-12-31"))
    doy = (sub["t"].values + np.timedelta64(int(offset_days * 24), "h")).astype("datetime64[D]")
    doy = (doy - doy.astype("datetime64[Y]")).astype(int) + 1
    values = np.asarray(sub.values, dtype=float).reshape(sub.shape[0], -1)
    if bounded:
        values = np.where(np.abs(values) <= 1, values, np.nan)
    return values, doy


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text())
    ndvi_da = _open(cfg["inputs"]["ndvi"])
    mndwi_da = _open(cfg["inputs"]["mndwi"])
    vh_da = _open(cfg["inputs"]["vh"])
    offset = cfg.get("doy_offset", 0)

    spatial = ndvi_da.dims[1:]
    shape = ndvi_da.shape[1:]
    years = list(range(cfg["years"][0], cfg["years"][1] + 1))
    timeline = load_timeline(cfg["timeline"]) if cfg.get("timeline") else None
    if timeline is not None:
        steps = [s for year in years for s in _season_steps(timeline, year)]
        available = set(ndvi_da["t"].values.astype("datetime64[D]"))
        missing = [str(s) for s in steps if s not in available]
        if missing:
            raise ValueError(
                f"{len(missing)} step(s) of timeline '{timeline.name}' are not in "
                f"{cfg['inputs']['ndvi']['path']}, first {missing[0]}; re-run that dataset "
                "or point the config at a file made with this timeline")
    prico_by_year, paddy_by_year = [], []
    ndvi_masked, mndwi_masked, prico_clipped = [], [], []
    missing_ndvi, missing_mndwi = [], []
    for year in years:
        season = _season_steps(timeline, year) if timeline is not None else None
        ndvi, obs_doy = _season(ndvi_da, year, offset, bounded=True, steps=season)
        mndwi, _ = _season(mndwi_da, year, offset, bounded=True, steps=season)
        vh, vh_doy = _season(vh_da, year, offset, bounded=False, steps=season)
        out = prico(
            ndvi, mndwi, vh, obs_doy, vh_doy,
            transplanting=tuple(cfg["windows"]["transplanting_doy"]),
            peak=tuple(cfg["windows"]["peak_doy"]),
            threshold=cfg["threshold"],
        )
        prico_by_year.append(out["prico"].reshape(shape))
        paddy_by_year.append(out["paddy"].reshape(shape))
        ndvi_masked.append(out["ndvi_masked"])
        mndwi_masked.append(out["mndwi_masked"])
        prico_clipped.append(out["prico_clipped"])
        missing_ndvi.append(int((~np.isfinite(ndvi).any(axis=1)).sum()))
        missing_mndwi.append(int((~np.isfinite(mndwi).any(axis=1)).sum()))
        print(
            f"{year}: NDVI masked {out['ndvi_masked']} px, MNDWI masked {out['mndwi_masked']} px, "
            f"PRICOS clipped {out['prico_clipped']} px, missing NDVI months {missing_ndvi[-1]}"
        )

    dims = ("t", *spatial)
    seasons = np.array([f"{y}-01-01" for y in years], dtype="datetime64[ns]")
    coords = {"t": seasons, **{name: ndvi_da[name] for name in spatial}}
    result = xr.Dataset(
        {
            "prico": (dims, np.stack(prico_by_year), {
                "long_name": "PRICOS paddy rice index",
                "units": "1",
                "valid_range": [0.0, 1.0],
                "clipped_pixels": prico_clipped,
                "description": "Product of f(a), f(b), f(c), f(h); closer to 1 means more likely paddy rice. "
                "Clipped to [0, 1]. NaN where a phenological window had no valid observation or l <= 0. "
                "clipped_pixels gives the per-season count clipped before writing.",
            }),
            "paddy": (dims, np.stack(paddy_by_year), {
                "long_name": "paddy rice mask",
                "units": "1",
                "valid_range": [0.0, 1.0],
                "description": f"1 where PRICOS >= {cfg['threshold']}, else 0. "
                "NaN where PRICOS is NaN.",
            }),
            "ndvi_masked_pixels": ("t", np.array(ndvi_masked, dtype="int32"), {
                "long_name": "smoothed NDVI pixels masked as NaN",
                "description": "Pixels whose harmonic NDVI fit left [-1, 1] at any day and were masked.",
            }),
            "mndwi_masked_pixels": ("t", np.array(mndwi_masked, dtype="int32"), {
                "long_name": "smoothed MNDWI pixels masked as NaN",
                "description": "Pixels whose harmonic MNDWI fit left [-1, 1] at any day and were masked.",
            }),
            "prico_clipped_pixels": ("t", np.array(prico_clipped, dtype="int32"), {
                "long_name": "PRICOS pixels clipped to [0, 1]",
                "description": "Finite PRICOS values outside [0, 1] before clipping.",
            }),
            "missing_ndvi_months": ("t", np.array(missing_ndvi, dtype="int32"), {
                "long_name": "months without a valid NDVI composite",
                "description": "Number of monthly steps in the season with no finite NDVI at any pixel.",
            }),
            "missing_mndwi_months": ("t", np.array(missing_mndwi, dtype="int32"), {
                "long_name": "months without a valid MNDWI composite",
                "description": "Number of monthly steps in the season with no finite MNDWI at any pixel.",
            }),
        },
        coords=coords,
        attrs={
            "source": f"{cfg['inputs']['ndvi']['path']}, {cfg['inputs']['mndwi']['path']}, {cfg['inputs']['vh']['path']}",
            "source_window": cfg["source_window"],
            "method": "Lou et al. 2025, PRICOS (doi:10.3390/rs17040692)",
            "range_handling": "Smoothed NDVI and MNDWI outside [-1, 1] are masked as NaN before "
            "phenology; PRICOS is clipped to [0, 1]. A phenology window with no source observation "
            "yields NaN instead of an interpolated extreme.",
        },
    )
    result = result.rio.write_crs(ndvi_da.rio.crs, grid_mapping_name="crs")
    out_path = Path(cfg["output"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_netcdf(out_path)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
