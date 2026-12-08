# Phenology from a vegetation-index time series

`soberana_toolkit.analysis.phenology` derives per-pixel phenometrics from a vegetation-index
series: start, peak and end of season, season length, rates, integrals, and a season count. It is
a thin adapter around a vendored copy of [PhenoloPy](https://github.com/lewistrotter/PhenoloPy),
which implements the TIMESAT 3.3 methods. The vendored source is
`src/soberana_toolkit/analysis/_phenolopy.py`, taken from PhenoloPy `main` as read on 2026-12-08
and modified only for this toolkit's dependencies and xarray/NumPy versions. PhenoloPy is
Apache-2.0; the attribution header stays at the top of that file.

Any continuous index works (NDVI, EVI, NDMI, a moisture series). The examples use NDVI.

## Input requirements

- One `DataArray` with a datetime dimension, by default `t`, plus one or more spatial dimensions.
  NetCDF products written by the toolkit satisfy this.
- A series that covers roughly one seasonal cycle per pixel. The metrics find one peak and one
  trough; a multi-year file without splitting by year will mix seasons. Split by year first, as
  the PRICOS recipe does.
- NaNs are allowed. All-NaN pixels return NaN metrics; interior gaps can be interpolated and are
  linearly filled before smoothing.

Record the acquisition window in `source_window` so the output carries its date.

## Python

```python
import xarray as xr
from soberana_toolkit.analysis.phenology import phenometrics

with xr.open_dataset("data/derived/s2_l2a_monthly/NDVI.nc", decode_coords="all") as ds:
    vi = ds["NDVI"].load()

pheno = phenometrics(
    vi,
    time_dim="t",
    interpolate="linear",
    smooth="savgol",
    window_length=5,
    polyorder=1,
    method="first_of_slope",
    source_window="2020-01-01 to 2020-12-31 (Sentinel-2 NDVI, monthly)",
)
pheno.to_netcdf("data/derived/phenology/site_2020.nc")
```

Relevant arguments:

| Argument | Values | Default |
| --- | --- | --- |
| `time_dim` | datetime dimension name | `t` |
| `interpolate` | `linear`, `fast_fill`, `None` | `linear` |
| `smooth` | `savgol`, `gaussian`, `None` | `savgol` |
| `window_length` / `polyorder` | Savitzky-Golay window (odd) and polynomial order | 3 / 1 |
| `method` | SOS/EOS method, see below | `first_of_slope` |
| `peak_metric` | `pos` (peak of season) or `mos` (middle of season) | `pos` |
| `base_metric` | `bse` (base) or `vos` (valley of season) | `bse` |
| `factor` | 0-1 amplitude threshold for the amplitude methods | 0.5 |

SOS/EOS methods: `first_of_slope`, `median_of_slope`, `seasonal_amplitude`,
`absolute_value`, `relative_amplitude`, `stl_trend`.

The output is a `Dataset` on the input spatial grid, with no time dimension. Times are
day-of-year values.

## Output variables

| Variable | Meaning | Units |
| --- | --- | --- |
| `pos_values`, `pos_times` | peak of season value and day of year | index / doy |
| `vos_values`, `vos_times` | valley of season value and day of year | index / doy |
| `mos_values` | middle of season value | index |
| `bse_values` | base value | index |
| `aos_values` | amplitude of season | index |
| `sos_values`, `sos_times` | start of season value and day of year | index / doy |
| `eos_values`, `eos_times` | end of season value and day of year | index / doy |
| `los_values` | length of season | days |
| `roi_values`, `rod_values` | rate of increase and decrease | index/day |
| `lios_values`, `sios_values` | long and short integral of season | index·day |
| `liot_values`, `siot_values` | long and short integral of the total series | index·day |

Times are float32 so all-NaN pixels can carry NaN.

## Command line

```sh
python -m soberana_toolkit.analysis.phenology config/phenology/huachuan_2019.yaml
```

A complete config is `examples/config/phenology/huachuan_2019.yaml`. Paths resolve against the
working directory, so run it from the consuming project. The config names one input NetCDF and
variable, the preprocessing, the metric options, `source_window`, and the output path.

## Browser

In the Streamlit browser, the **Time series analysis · AOI** section has a **Compute phenology**
button. It takes the selected class-median series (raw stored values, ignoring the anomaly and
scaling plot options), splits it by calendar year, and shows SOS, POS and EOS on the series plus a
table of season dates, length and peak value. Years with fewer than six periods are listed with a
note instead of dates. That path uses `annual_phenometrics`, which wraps `phenometrics` for a
single 1-D series.

## Season count

`num_seasons(vi)` counts prominent peaks per pixel (PhenoloPy `calc_num_seasons`). It is separate
from `phenometrics` because the other metrics describe a single season.

## Limits

- One season per pixel; there is no per-year season separation. Split the series by year.
- The vendored module also contains resampling, outlier removal and segment grouping routines
  that are not exposed. Add them to the adapter only when a task needs them.
- Install the optional dependencies with `pip install -e ".[phenology]"` (SciPy, statsmodels,
  pandas).

## Provenance

Vendored from PhenoloPy `scripts/phenolopy.py`, `main` branch, read 2026-12-08, Apache-2.0. The
licence text is at `LICENSES/PhenoloPy-Apache-2.0.txt`. Changes are listed in the header of
`_phenolopy.py`: Open Data Cube and dask dependencies removed, rioxarray CRS handling, generic
spatial dimensions, NaN-safe smoothing, float day-of-year outputs, and NumPy 2 / current xarray
compatibility. The TIMESAT 3.3 metric definitions are unchanged.
