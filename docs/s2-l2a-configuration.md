# Sentinel-2 L2A configuration

This page documents the dataset YAML schema consumed by `soberana_toolkit.openeo.s2_l2a_processing`.
For shared project, grid, timeline and verifier configuration, see [General configuration](configuration.md).
For the processing graph and operation order, see [the S2 pipeline guide](s2-l2a-pipeline.md).

The full example config requests Sentinel-2 data from 2024-01-01 to 2024-12-31: [s2_l2a_monthly.yaml](../examples/config/datasets/s2_l2a_monthly.yaml).

### Top level

| Key | Required | Notes |
|-----|----------|-------|
| `name` | yes | Batch job title and metadata name. The verifier falls back to the file stem. |
| `grid` | yes (*verify*) | Name of a grid in `config/grids/`. |
| `grid_extent` | no | Set to `buffer` for intentionally larger routing inputs; verification checks their pixel lattice without requiring the AOI extent. |
| `timeline` | yes (*verify*) | Name of a timeline in `config/timelines/`. `processing.temporal.aggregate.period` must equal the timeline's period. |
| `source` | yes | See below. |
| `aoi.geojson` | yes | Path to a GeoJSON geometry. It is used for `spatial_extent` and, optionally, clipping. |
| `processing` | no | Masking, spatial, and temporal settings. |
| `indices` | no | Named formulas computed from `source.roles`. |
| `scl_classes` | no | Per-observation SCL class indicators, aggregated into fractions. |
| `output` | yes | Output bands, directory, and format. |

### `source`

| Key | Required | Default | Notes |
|-----|----------|---------|-------|
| `collection` | yes | | openEO collection id, e.g. `SENTINEL2_L2A`. |
| `time_start` | yes | | ISO date. |
| `time_end` | yes | | ISO date, **inclusive**. The pipeline adds one day for openEO's exclusive end. |
| `roles` | yes | | Mapping from formula name to collection band, e.g. `red: B04`. Only these bands and `SCL` are loaded. |
| `native_resolution` | *verify* | | Source pixel size in the grid CRS units (metres for a projected grid). The verifier needs it to apply `resolution_policy` and to reject upsampling. |
| `scale` | no | `1.0` | Multiplies spectral bands before masking. Use `0.0001` to get L2A reflectance. `SCL` is never scaled. |
| `max_cloud_cover` | no | none | Scene-level cloud cover filter, in percent. |
| `backend_url` | no | `openeo.dataspace.copernicus.eu` | |
| `provider`, `citation` | no | | Copied into `run_metadata.json`. |

### `processing.mask.scl`

```yaml
processing:
  mask:
    scl:
      dilation: {kernel1_size: 17, kernel2_size: 77}
```

When it is present, `dilation` is required. Its keys are passed unchanged to the CDSE
`to_scl_dilation_mask` process, so you can use any argument that process accepts. The mask is
built on the native SCL grid and applied to each index and raw band on that band's own lattice,
before any compositing or reprojection. It covers the spectral bands and the `scl_classes`
indicators. Leave `scl` out (or empty) to disable masking. The older plain class-list mask is no
longer supported.

### `processing.spatial`

| Key | Default | Notes |
|-----|---------|---------|
| `resample.method` | `bilinear` | Reprojection of spectral bands and indices. |
| `resample.scl_method` | `average` | Reprojection of SCL class fractions and the `n_images`/`n_valid` counts. |
| `clip_to_aoi` | `false` | Apply `mask_polygon` with the AOI after reprojection. |
| `aggregate_window` | none | `{size: [h, w], reducer: mean, boundary: pad, align: upper-left}`. Experimental in openEO. |

Allowed resampling methods: `near`, `bilinear`, `cubic`, `cubicspline`, `lanczos`, `average`,
`mode`, `max`, `min`, `med`, `q1`, `q3`, `rms`, `sum`.

Reprojection to the grid always happens, whatever is set here: CRS, resolution, and alignment
come from the grid file. It is the last spatial step, after masking, index arithmetic and
temporal aggregation, so the composite is built at native resolution and resampled once.

The commented block in the example config documents the three knobs, it does not disable them.
Leaving `spatial` out keeps the defaults in the table above: `bilinear` for bands and indices,
`average` for class fractions and counts, no AOI clip, no spatial window. Uncomment a key only to
change one of those decisions. `aggregate_window` is a spatial mean on the composited values, so
it blurs across field edges; it is unrelated to the SCL mask, which only removes cloudy pixels
and their dilation.

`average` is the default for class fractions and counts because they are continuous values once
aggregated. A `near` reprojection would copy a single native value instead of averaging the
native pixels under the grid pixel.

### `processing.temporal`

```yaml
processing:
  temporal:
    aggregate: {period: month, reducer: median}
    gap_fill: linear
```

| Key | Notes |
|-----|-------|
| `aggregate.period` | `hour`, `day`, `week`, `dekad`, `month`, `season`, `tropical-season`, `year`, `decade`, `decade-ad`. |
| `aggregate.intervals` | List of `[start, end]` pairs. Takes precedence over `period`. |
| `aggregate.labels` | Optional, one label per interval. |
| `aggregate.reducer` | Required with `aggregate`: `mean`, `median`, `min`, `max`, `sum`, `sd`, `variance`, `first`, `last`, `count`, `product`. SCL class layers always use `mean`, which gives a fraction. |
| `gap_fill` | `linear` only. Interpolates along `t` and leaves the count bands alone. |

A temporal aggregate also adds two count bands:

- `n_images`: source observations selected in each period, before per-pixel masking. It is
  always written.
- `n_valid`: unmasked observations at each pixel. Set `output.n_valid: false` to leave it out.

### `indices`

```yaml
indices:
  NDVI:
    formula: safe_div(nir - red, nir + red)
    description: Normalized difference vegetation index.
```

Formulas can use role names, earlier index names (in file order), numbers, `+ - * / **`, unary
minus, parentheses, and these functions:

| Function | Meaning |
|----------|---------|
| `sqrt(x)`, `abs(x)`, `ln(x)`, `log10(x)`, `exp(x)` | as named |
| `sqrt_clip(x)` | `sqrt(max(x, 0))` |
| `safe_div(a, b)` | `a / b`, nodata where `b == 0` |

Formulas are parsed against this whitelist and never passed to `eval`, so anything else is
rejected: attribute access, comparisons, other calls, and string literals.

The pipeline evaluates formulas over plain single-band cubes, so parsed terms combine freely:
`nir + safe_div(a, b)` is valid. (Calling `eval_formula` directly with openEO band-math cubes is
different: `safe_div` leaves band-math mode and that combination raises `BandMathException`. The
pipeline does not use that mode.)

`description` becomes the variable and file `description` attribute in the NetCDF output. The
browser shows it under the map.

### `scl_classes`

```yaml
scl_classes:
  scl_vegetation: 4
  scl_soil: 5
  scl_water: 6
```

Each entry becomes a 0/1 indicator per observation. It is masked like the spectral bands,
aggregated with `mean` at native SCL resolution, then reprojected with `scl_method`, so the
monthly value is the fraction of valid observations in those classes. A value can be one class
code or a list of codes. Names must not clash with roles or indices. The browser groups the
`SCL_CLASS_STYLES` fraction files (`scl_water`, `scl_soil`, `scl_vegetation`) into one
classification. It also offers any spatial raster with a `code=label` `legend` attribute as
another classification, which is how the GeoSenegal OCCSOL maps (reference years 2015 and 2020)
feed the same comparisons.

### `output`

| Key | Required | Default | Notes |
|-----|----------|---------|-------|
| `bands` | yes | | Roles, indices, or `scl_classes` names to save. Each name becomes a file name, so it cannot contain `/` or be `.`/`..`. |
| `dir` | *verify* | `out` | Where the graph, metadata, and products are written. The verifier requires it. |
| `format` | no | `NetCDF` | NetCDF results are split into one `<band>.nc` per band. Other formats are downloaded as the backend returns them. |
| `options` | no | | Passed to `save_result`. |
| `job_options` | no | | Passed to `create_job`, e.g. executor memory. |
| `n_valid` | no | `true` | Only meaningful with a temporal aggregate. |
| `descriptions` | no | | `{band: text}`. Overrides index descriptions and the defaults for the count bands. |
## What a run writes

Inside `output.dir`:

| File | When |
|------|------|
| `process_graph.json` | Every invocation, including `--check` and a plain dry build. |
| `run_metadata.json` | Every invocation. Grid name, path, and SHA-256, CRS, resolution, dates, AOI, bands, config path, timestamp, and `job_id` after `--run`. |
| `<band>.nc` | `--run` with NetCDF output. Each file has one variable, the grid CRS as a `crs` grid mapping, and its description. |
