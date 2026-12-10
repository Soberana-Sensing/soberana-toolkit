# Sentinel-1 GRD pipeline

`soberana_toolkit.openeo.s1_grd_processing` builds a configured openEO graph for
`SENTINEL1_GRD`. The tested example requests VV and VH for 2016-01-01 to 2025-12-31, separated
into ascending and descending branches. Run it from the consuming project root:

```sh
python -m soberana_toolkit.openeo.s1_grd_processing \
  config/datasets/s1_grd_monthly.yaml --check
python -m soberana_toolkit.openeo.s1_grd_processing \
  config/datasets/s1_grd_monthly.yaml --run
```

The graph builder connects to the configured openEO backend, writes `process_graph.json` and
`run_metadata.json`, and optionally checks the graph's process ids against backend support.
`--run` submits the batch job and splits a NetCDF result into one output file per configured band.
Configuration keys are in [Configuration](configuration.md); this page explains the math and order.

## Processing order

Each orbit is processed independently:

```text
load IW GRD VV/VH for one orbit
  -> sar_backscatter calibration / noise removal / orthorectification
  -> per-scene plausibility mask in linear power
  -> optional per-scene incidence-angle normalisation
  -> temporal reduction in linear power
  -> spatial multilook/reprojection in linear power
  -> convert VV and VH to dB
  -> calculate configured derived layers from composite means
```

The backscatter coefficient defaults to `sigma0-ellipsoid`; other supported choices are
`gamma0-ellipsoid`, `gamma0-terrain`, and `beta0`. The elevation model is configurable; the example
uses Copernicus GLO-30 with source acquisitions from 2011–2015. Thermal-noise removal is enabled by
default. CDSE's `SENTINEL1_GRD` does not provide the `sar_backscatter` layover/shadow mask band, so
the example does not request it.

## Why averaging is linear

The backend produces linear power `P`. The dB conversion is:

```text
dB(P) = 10 log10(P)
```

The arithmetic mean in dB is not the dB of mean power:

```text
mean(10 log10(P)) != 10 log10(mean(P))
```

The pipeline averages in linear power both across observations and during spatial multilooking.
This avoids biasing mean intensity low by averaging logarithms. Temporal averaging is also the
multi-temporal speckle filter; no single-image spatial filter is applied.

Configured `valid_range_db` bounds are converted to linear thresholds before masking each scene:

```text
P_min = 10^(dB_min / 10)
P_max = 10^(dB_max / 10)
```

The example's VV window is -30 to 5 dB and VH is -35 to 0 dB. These are plausibility bounds for
invalid edges and extreme artifacts, not a sensor noise-floor correction.

## Incidence-angle normalisation

Optional cosine normalisation is applied per observation before compositing:

```text
P_ref = P * cos(theta_ref) / cos(theta)
```

where `theta` is the configured incidence angle and `theta_ref` defaults to 39 degrees. This is a
Lambertian approximation. For soil, it only partly removes angular dependence; retaining raw
backscatter and angle as a model covariate may be safer. Applying cosine normalisation to gamma0
can correct the cosine dependence twice and emits a warning.

## Derived layers

`sigma0_vv_db` and `sigma0_vh_db` convert the composited linear powers after multilooking. The
example defines:

```text
ratio_vv_vh   = mean(VV) / mean(VH)
diff_vv_vh_db = dB(mean(VV)) - dB(mean(VH))
              = 10 log10(ratio_vv_vh)
```

These are calculated from the ratio/difference of composite means, not from per-scene ratios.
`n_valid` counts unmasked VV observations per temporal period before spatial resampling; after
averaging onto the output grid, a coarse cell can contain a fractional mean count.

Ascending and descending outputs receive `_asc` and `_desc` suffixes. They must not be mixed into
one composite because their viewing geometries and incidence-angle distributions differ. Resampling
uses an intensity-safe method; `average` is the recommended choice. Bilinear, cubic, and Lanczos
interpolation are rejected by the pipeline.

## Output provenance

Each NetCDF band includes its orbit direction and description. `run_metadata.json` records
collection, time window (the example: 2016-01-01 to 2025-12-31), orbit list, coefficient, angle
normalisation, temporal reducer, grid and grid hash, AOI, and job id when run. Keep the per-orbit
files separate when selecting model inputs.

See [Running in projects](using-in-projects.md#sentinel-1-grd-with-openeo) and the tested
[`s1_grd_monthly.yaml`](../examples/config/datasets/s1_grd_monthly.yaml).
