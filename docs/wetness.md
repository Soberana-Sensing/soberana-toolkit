# SCL water-frequency product

`python -m soberana_toolkit.wetness.scl_frequency` creates a static per-pixel summary from a
project's monthly Sentinel-2 water-class fractions and valid-observation counts. The date window
comes from those inputs; the toolkit does not impose a period. For the example project's monthly
series, that window is 2016-01-01 to 2025-12-31.

## Calculation

For pixel `p` and month `m`, let `f_mp` be the monthly SCL water fraction and `n_mp` the number of
valid observations. A month is usable only if the fraction and count are finite and `n_mp > 0`.
The output is:

```text
wetness_scl(p) = sum_m(f_mp * n_mp) / sum_m(n_mp)
n_months(p)    = count of usable months
```

Because `f_mp` is itself the share of that month's valid observations classified as water, this
weighted mean is the pooled share of all valid observations classified as water across the window.
It is not the unweighted mean of monthly fractions. Months without valid observations are omitted,
not treated as dry.

`wetness_scl` ranges from 0 to 1; NaN means no usable observations over the full input window.
`n_months` counts months with data, not scenes or water detections. `xr.align(..., join="exact")`
requires exact spatial and temporal coordinate agreement between fraction and count inputs.

## Run from the consuming project

The configured Sentinel-2 pipeline must first write `scl_water.nc` and `n_valid.nc` on the same
grid and date window (the example config uses 2016-01-01 to 2025-12-31):

```sh
python -m soberana_toolkit.wetness.scl_frequency \
  --derived data/derived \
  --out data/derived/wetness/scl_water_frequency.nc
```

The output contains the two static rasters, the source date window, and the input CRS. It is a
frequency summary; it does not distinguish permanent water, seasonal inundation, or water depth.
