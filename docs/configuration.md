# Configuration reference

A consuming project describes its work in four kinds of YAML files:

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

## Timeline file

```yaml
# config/timelines/monthly_2016_2025.yaml
name: monthly_2016_2025
period: month          # openEO period name, same list as processing.temporal.aggregate.period
start: 2016-01-01      # first period starts here
end: 2025-12-31        # inclusive
```

A timeline is the only place a temporal period is set. Every temporal dataset names one timeline,
so temporal products share the same time steps. The verifier rejects a dataset whose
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

## Dataset configuration

Dataset YAML files share a project directory but not one universal schema. Each processing module
validates the keys it consumes. Do not copy a Sentinel-2 `source` or `processing` block into a
Sentinel-1, terrain, or Earth Engine config without checking that module's guide.

Common project-facing fields are:

| Field | Role |
|---|---|
| `name` | Product/run name used in output metadata. |
| `grid` | Named CRS, resolution, alignment policy, and optional fixed extent. |
| `timeline` | Shared period window for temporal products. Required by project manifests. |
| `aoi` | Project GeoJSON input, where that processor uses an AOI. |
| `source` | Module-specific collection, asset, date window, resolution, citation and provider. |
| `processing` | Module-specific calculations and resampling. |
| `output.dir` | Project-relative output directory for products and run metadata. |

Standalone static dataset configs set `static: true`; when verified individually they do not need a
timeline. A project manifest currently requires every listed dataset to match its grid and timeline.

The verifier also reads `source.native_resolution`, `output.visualization_only`, `output.non_spatial`,
and `grid_extent`. Coarse rasters placed on finer grids must be marked visualization-only and must
not be used for models, statistics, or calibration. `non_spatial` lists files in an output directory
that are summaries rather than spatial rasters. These flags describe verifier behavior; they are not
processing steps.

Module-specific config references:

- [Sentinel-2 L2A](s2-l2a-configuration.md)
- [Sentinel-1 GRD](s1-grd-pipeline.md) and [example config](../examples/config/datasets/s1_grd_monthly.yaml)
- [GLO-30 terrain](terrain.md) and [example config](../examples/config/datasets/dem_glo30.yaml)
- [Earth Engine products](earth-engine.md)
- [PRICOS](pricos.md), [phenology](phenology.md), and [GeoSenegal](geosenegal.md)

## Verification and provenance

Run `python -m soberana_toolkit.verify` from the consuming project root. It checks project manifests
or registered dataset outputs against the configured grid and timeline. `--dataset-config` checks a
chosen config; `--grid` checks explicit NetCDF files; `--scan-derived` checks unregistered spatial
NetCDF files. Verification reports findings and never repairs files.

Processors write `run_metadata.json` beside their outputs with source identifiers, dates, AOI, grid
and processing parameters. Keep that metadata with the products so each result can be reproduced.
