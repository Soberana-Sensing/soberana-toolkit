# Configuration reference

A consuming project describes its work in two kinds of YAML file:

| File | Read by | Purpose |
|------|---------|---------|
| `config/grids/<name>.yaml` | `grid.load_grid`, the pipeline, the verifier | CRS, pixel size, alignment |
| `config/timelines/<name>.yaml` | `timeline.load_timeline`, the verifier | temporal period and window |
| `config/datasets/<name>.yaml` | The named processing module and the verifier | source, dates, AOI, processing, outputs; schemas vary by module |
| `config/project.yaml` | the verifier | the project's grid, timeline and dataset list |

All relative paths (grids directory, AOI, output directory) are resolved against the current
working directory, so run toolkit commands from the consuming project's root. A complete, tested
example lives in [`examples/`](../examples/); `tests/test_examples.py` builds it on every test run.

Never put credentials in `config/`. openEO authentication goes through the OIDC device flow at
run time.

## Project manifest

`config/project.yaml` is optional. When it exists, `python -m soberana_toolkit.verify` checks it
instead of scanning every dataset config, and the manifest decides which datasets belong to the
project.

```yaml
name: salinization-monitor
grid: utm28_30m
timeline: monthly_2016_2025
datasets:
  - s2_l2a_monthly
```

| Key | Required | Notes |
|-----|----------|-------|
| `name` | yes | Project name, used in findings. |
| `grid` | yes | Every listed dataset must name this grid. |
| `timeline` | yes | Every listed dataset must name this timeline. |
| `datasets` | yes | Dataset names, resolved as `config/datasets/<name>.yaml`. |

Every listed dataset must name the manifest's grid and timeline, so all products share one space
and one time axis. A dataset config in `config/datasets/` that is not listed produces a warning.
`--dataset-config` still checks explicit files and ignores the manifest.

Copy `examples/config/project.yaml` as a starting point.

## Grid file example

```yaml
name: utm28_30m
crs: EPSG:32628
resolution: 30
resolution_policy: grid_only
align: upper-left
# Optional fixed pixel-edge bounds in the grid CRS.
extent: {west: 500000, south: 1000000, east: 501200, north: 1001200}
```

| Key | Required | Values | Notes |
|-----|----------|--------|-------|
| `name` | yes | string | Recorded in `run_metadata.json`. Match the file stem so `grid: <name>` finds it. |
| `crs` | yes | `EPSG:<code>`, integer code, or WKT | `EPSG:` strings become integer codes for the backend; anything else passes through. |
| `resolution` | yes | positive number | Pixel size in CRS units. |
| `resolution_policy` | yes | `native_or_grid`, `grid_only` | `native_or_grid` uses `max(resolution, source.native_resolution)`; `grid_only` always emits the configured pixel size. |
| `align` | yes | `upper-left`, `upper-right`, `lower-left`, `lower-right` | Passed to `resample_spatial`. |
| `extent` | no | west/south/east/north | Fixed pixel-edge bounds in CRS units; requires `grid_only`. Outputs are reindexed to the same ascending x/y centres and dimensions; values outside source coverage remain nodata. |

Grids are looked up by name in `config/grids/`. Set `SOBERANA_TOOLKIT_GRIDS` to use another
directory, or pass a path ending in `.yaml`/`.yml` to `load_grid` directly. The SHA-256 of the
grid file is written into `run_metadata.json`, so any change to it shows up in provenance.
When `extent` is set, verification checks CRS, pixel size, coordinates, axis order, and dimensions
against that exact lattice. Use `grid_extent: buffer` only for larger routing inputs; those must
share the pixel lattice but intentionally have a different extent.

A raster finer than `source.native_resolution` is upsampled. That is valid for display and never
for statistics, models, or calibration. Declare such a dataset `output.visualization_only: true` to
turn the finding into a warning; without it, verification errors. `--scan-derived` reads the
per-file `usage` and `native_resolution` attributes, so unregistered upsampled rasters are caught
too. Downsampling a finer source is always allowed.

## Dataset file

The key set in this section is for the Sentinel-2 pipeline. Sentinel-1, terrain and Earth Engine
modules use the same project-owned `config/datasets/` directory but have their own source schemas;
see [Running in projects](using-in-projects.md) and [Earth Engine products](earth-engine.md).
Keys marked *verify* are also read by `python -m soberana_toolkit.verify`.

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

### Processing order

```text
load bands + SCL -> scale -> build dilated SCL mask -> index formulas at native band resolution
-> temporal aggregation -> gap fill -> reproject to the grid -> AOI clip -> spatial window
```

Indices run per observation, before compositing, on the native lattice of the bands in each
formula. When a formula mixes band resolutions, every operand is resampled to the coarsest band
in that formula with `average`; nothing is upsampled to invent detail. For example, NDVI from
B04 and B08 stays at 10 m, while NDMI from B08 (10 m) and B11 (20 m) is computed at 20 m.
Native pixel sizes come from the collection metadata (`gsd`); `source.native_resolution` is the
fallback when the backend does not publish them.

Only the temporal composite is reprojected to the grid. This keeps cloud masking and index
arithmetic ahead of compositing, the order used in Sentinel-2 compositing practice, and avoids
building the composite from reflectance pixels that were already mixed by resampling.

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

## Timeline file

```yaml
# config/timelines/monthly_2016_2025.yaml
name: monthly_2016_2025
period: month          # openEO period name, same list as processing.temporal.aggregate.period
start: 2016-01-01      # first period starts here
end: 2025-12-31        # inclusive
```

A timeline is the only place a temporal period is set. Every dataset in a project names one
timeline, so products share the same time steps. The verifier rejects a dataset whose
`processing.temporal.aggregate.period` differs from its timeline. It also checks the time axis of
each product: every period the timeline covers must appear once, at its period start.

Checked periods are `day`, `week`, `dekad`, `month` and `year`, because they have a fixed calendar
rule. `hour`, `season`, `tropical-season` and `decade` are not checked yet. Custom `intervals` are
not supported by timelines either, so a dataset that uses them fails the check.

A week is labelled by the Sunday that opens it, because that is what CDSE returns from
`aggregate_temporal_period` with `period: week`. A timeline starting 2016-01-01 therefore begins
at 2015-12-27, the Sunday of the week holding New Year's Day, not at the ISO Monday 2015-12-28.

The browser reads the same timeline. Its time slider lists every period in the timeline, not only
the periods present in the selected product. A period with no data shows a warning and an empty
page, so switching products keeps the same date selected.

Yearly products such as PRICOS sit on one step per season, at 1 January. That date is not in a
weekly or monthly timeline, so the browser resolves the selected date to its season year instead
of matching the date exactly. A product with a single step per year therefore opens for any date
in that year.

Copy `examples/config/timelines/monthly_2016_2025.yaml` as a starting point for a 2016-01-01 to
2025-12-31 monthly project.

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
| `visualization_only` | no | `false` | For the climate extractor: accept a grid finer than `source.native_resolution` as a display layer. Such rasters are tagged `usage: visualization_only` and the verifier reports them as warnings, never as analysis input. |
| `non_spatial` | no | | NetCDF files in this directory that have no x/y grid, such as AOI summaries. Excluded from dataset verification. |

## What a run writes

Inside `output.dir`:

| File | When |
|------|------|
| `process_graph.json` | Every invocation, including `--check` and a plain dry build. |
| `run_metadata.json` | Every invocation. Grid name, path, and SHA-256, CRS, resolution, dates, AOI, bands, config path, timestamp, and `job_id` after `--run`. |
| `<band>.nc` | `--run` with NetCDF output. Each file has one variable, the grid CRS as a `crs` grid mapping, and its description. |
