# soberana-toolkit

Reusable tooling for Soberana Sensing Earth-observation work.

This is a shared library for the pieces we use more than once: openEO pipelines, alignment checks that keep every product on a named grid, and a small browser for
inspecting what a pipeline produced. 

A job generally looks like this:

1. Describe the area, period, collection, and analysis in YAML.
2. Build an openEO process graph from it and run it on a backend.
3. Write the result as one NetCDF per band, on a named grid, with provenance metadata.
4. Verify the products sit on the grid they claim.
5. Browse them locally.

## How the pieces connect

```mermaid
flowchart TD
    subgraph Config["Consuming project configuration"]
        DatasetConfig["config/datasets/&lt;name&gt;.yaml<br/>source, dates, AOI path, processing, indices, output bands"]
        GridConfig["config/grids/&lt;grid&gt;.yaml<br/>CRS, resolution, alignment"]
        AOI["data/aoi/&lt;area&gt;.geojson<br/>area of interest"]
    end

    subgraph Toolkit["Toolkit package"]
        Pipeline["Processing module<br/>for example soberana_toolkit.openeo.s2_l2a_processing"]
        GridModule["soberana_toolkit.grid<br/>load_grid()"]
    end

    subgraph ProjectOutputs["Consuming project outputs"]
        Graph["process_graph.json"]
        Backend["openEO backend"]
        Split["Split downloaded NetCDF<br/>into one file per output band"]
        Outputs["data/derived/&lt;name&gt;/<br/>&lt;band&gt;.nc files"]
        Metadata["run_metadata.json"]
    end

    subgraph Verification["Toolkit verification"]
        Verify["soberana_toolkit.verify"]
        Findings["CRS, pixel size, axes,<br/>and time-axis findings"]
    end

    DatasetConfig --> Pipeline
    AOI --> Pipeline
    GridConfig --> GridModule
    GridModule --> Pipeline
    Pipeline --> Graph
    Pipeline -->|"--run"| Backend
    Backend --> Split
    Split --> Outputs
    Pipeline --> Metadata
    DatasetConfig --> Verify
    GridModule --> Verify
    Outputs --> Verify
    Verify --> Findings
```

The dataset config and grid stay in the consuming project. Both feed the processing module and
the verifier. The dataset config also tells the verifier where to find products. `process_graph.json`
is written when the graph is built. The NetCDF products need `--run`. For the Sentinel-2 steps,
see [`docs/s2-l2a-pipeline.md`](docs/s2-l2a-pipeline.md).

## Installation

Install the toolkit into the consuming project's environment:

```sh
python -m pip install -e /path/to/soberana-toolkit            # core
python -m pip install -e "/path/to/soberana-toolkit[serve]"   # + the browser
python -m pip install -e "/path/to/soberana-toolkit[hydrology]" # + HAND processing
python -m pip install -e "/path/to/soberana-toolkit[phenology]" # + phenology metrics
python -m pip install -e "/path/to/soberana-toolkit[gee]"     # + Google Earth Engine API
python -m pip install -e "/path/to/soberana-toolkit[geosenegal]" # + shapefile helpers
python -m pip install -e "/path/to/soberana-toolkit[classification]" # + classifier
```

Python 3.10 or later. Core dependencies are openEO, xarray, rioxarray, netCDF4, pyproj, NumPy,
and PyYAML. The `gee` extra adds Earth Engine; `serve` adds Streamlit, Plotly and scikit-learn;
`classification` adds scikit-learn; `hydrology` adds PyFlwDir; `phenology` adds SciPy, statsmodels
and pandas; `geosenegal` adds GeoPandas and Pyogrio.

## HAND from a DEM

The HAND command accepts a static NetCDF elevation raster on a projected metre grid. It fills
depressions, derives D8 flow directions and upstream area, marks channel cells above a chosen
upstream-area threshold, then measures elevation above the first downstream channel cell **on the
depression-filled surface**. The output contains `HAND`, `channel_mask`, `upstream_area_km2`, and
`conditioning_delta_m`. Valid-data edges are treated as outlets, so use a buffered DEM rather than
one clipped to the AOI. By default all depressions are filled; `--max-fill-depth-m` leaves deeper
depressions unresolved, and cells whose downstream path ends in such a pit are written as nodata
because they have no channel to measure against. Pass `--reference-grid` with the consuming
project's AOI NetCDF to route over the buffer, then keep the reference raster's exact coordinates,
dimensions and axis order. Add `--clip-aoi` with the original GeoJSON to also mask cells outside the
AOI polygon; omit it when the product should stay valid over the whole rectangle. Pass `--grid` to
name the project grid (from `config/grids/`); its CRS is used to reproject the GeoJSON before
clipping, so the polygon CRS is never hardcoded. Use `--overwrite` to replace an existing output.

For the Copernicus GLO-30 DEM with source acquisitions from 2011–2015, for example:

```sh
python -m soberana_toolkit.hydrology.hand \
  data/interim/hand/dem_buffer.nc data/derived/terrain/HAND.nc \
  --variable dem --elevation-units m --stream-threshold-km2 0.5 \
  --reference-grid data/derived/terrain/dem.nc \
  --reference-variable dem --overwrite
```

Add `--clip-aoi data/aoi/site.geojson --grid utm28_30m` to mask to a polygon as well. Without
`--grid`, the clip falls back to the CRS of the routed raster, which is the reference grid's CRS.

The `0.5 km2` stream threshold is illustrative, not a recommended cutoff. Choose it for the
consuming project and inspect the output channel mask and conditioning delta before interpreting
HAND values. Depression filling follows Wang and Liu (2006); HAND follows downstream D8 paths.

## Phenology from a vegetation index

`soberana_toolkit.analysis.phenology` turns a per-pixel vegetation-index series into phenometrics
using the TIMESAT 3.3 methods: peak, start, end and length of season, valley, base, amplitude,
rates of increase and decrease, and integrals. The algorithms are a vendored, adapted copy of
[PhenoloPy](https://github.com/lewistrotter/PhenoloPy) (Apache-2.0, vendored 2026-12-08); the
input can be NDVI, EVI, NDMI, or any continuous series.

```sh
python -m soberana_toolkit.analysis.phenology config/phenology/site_2020.yaml
```

The config names one input NetCDF and variable, the preprocessing, the SOS/EOS method, and the
output path; see [`docs/phenology.md`](docs/phenology.md) and
`examples/config/phenology/huachuan_2019.yaml`. The metrics assume one seasonal cycle per pixel,
so split multi-year products by year first.

## Risk maps from weighted layers

The browser can combine one or more raster layers into one heuristic risk index. Each temporal
layer composes a statistic (mean, median, min, max, percentile or trapezoidal area-under-the-curve)
with a window (entire series, date window, browser date, rolling months or calendar year), then
summarizes rolling and annual windows by max, mean, median or latest. Static rasters such as HAND
skip temporal aggregation. Layers can be inverted, scaled to [0, 1], then averaged with weights.
The recipe and formula are shown with the map, along with a Pearson correlation matrix and scatter
plots for detecting collinear layers, and the recipe can be downloaded as YAML. Scatter points can
optionally be coloured by a selected class map such as `geosenegal_occsol`; binary masks such as
channel/not-channel are excluded as class sources. The risk map itself is never restricted by that
class. Single-slice products (for example a one-month snapshot) can be plotted with the risk
colour scale, and any two maps — built weighted maps and snapshots in any combination — can be
differenced to show left minus right with shared-pixel difference statistics.

This is an exploratory overlay, not a calibrated salinity model. See
[`docs/risk-map.md`](docs/risk-map.md) for the pipeline, the multi-year CRSI reducer, and the
limits.

## Project layout

Each consuming project keeps its own layout as:

```
config/
  grids/        named grids: CRS, pixel size, alignment policy
  datasets/     dataset source, processing, and output configuration
data/
  raw/          data as delivered or downloaded
  interim/      reshaped intermediates
  derived/      pipeline outputs, one directory per dataset
  aoi/          area-of-interest GeoJSON, one per site
```

Run toolkit commands from the project root: config, AOI, and output paths are resolved against
the current working directory. Large data files are not tracked. `config/` never holds
credentials; keep secrets in the environment or a local, git-ignored file.

[`examples/`](examples/) is a minimal project with one grid, one Sentinel-2 config yaml, and an
AOI. Copy it as a starting point.

## Configuration

Shared project, grid, timeline and verifier settings are documented in
**[docs/configuration.md](docs/configuration.md)**. Processor-specific YAML keys live in each
pipeline's guide; for Sentinel-2 see
**[docs/s2-l2a-configuration.md](docs/s2-l2a-configuration.md)**. In short:

```yaml
# config/grids/utm28_30m.yaml
name: utm28_30m
crs: EPSG:32628
resolution: 30
resolution_policy: native_or_grid
align: upper-left
```

```yaml
# config/datasets/s2_l2a_monthly.yaml (abridged)
name: s2_l2a_monthly
grid: utm28_30m
source:
  collection: SENTINEL2_L2A
  time_start: 2024-01-01
  time_end: 2024-12-31
  native_resolution: 10
  scale: 0.0001
  roles: {red: B04, nir: B08}
aoi: {geojson: data/aoi/site.geojson}
processing:
  mask: {scl: {dilation: {kernel1_size: 17, kernel2_size: 77}}}
  temporal: {aggregate: {period: month, reducer: median}}
indices:
  NDVI: {formula: "safe_div(nir - red, nir + red)"}
scl_classes: {scl_water: 6, scl_soil: 5, scl_vegetation: 4}
output:
  dir: data/derived/s2_l2a_monthly
  bands: [NDVI, scl_water, scl_soil, scl_vegetation]
```

## Grids and alignment

Every product sits on a named grid from `config/grids/`. The grid is the only place a CRS or a
pixel size is set. Dataset configs name the grid and inherit the rest, so nothing can contradict
it.

`resolution_policy: native_or_grid` makes the effective pixel size the larger of the grid
resolution and the source's native resolution. Data finer than the grid is coarsened onto it;
data coarser than the grid keeps its native resolution. Pixel size never shrinks, so no product
claims detail it does not have.

Use `resolution_policy: grid_only` when every output must have one pixel size, and add fixed
`extent` bounds to the grid when every output must also share the same coordinates and dimensions.
Coarser source data can be reprojected to that lattice for overlay, but does not gain finer
information. That reprojection is upsampling, so it is display-only: a dataset that puts a coarse
source on a finer grid must declare `output.visualization_only: true`; the verifier then accepts it
as a warning. Undeclared upsampling is an error, and the climate extractor refuses to build one.
Downsampling a finer source is always allowed. `soberana_toolkit.verify` checks the exact lattice;
`--scan-derived` also checks unregistered rasters under a derived-data directory.

## Land-cover classification

`soberana_toolkit.classification` holds reusable taxonomy, label, feature-window, fitting,
prediction-matrix, model-artifact, and comparison helpers. `taxonomy` maps source legends onto a
canonical class set; `features` builds causal trailing-window statistics; `model` assembles training
tables and spatial-block cross-validation; `compare` computes confusion metrics.

```python
from soberana_toolkit.classification.features import WindowSpec, trailing_features

features = trailing_features(
    ndvi,
    WindowSpec(months=24, min_months=6, statistics=("mean", "min", "max")),
)
```

Code 0 is nodata/unmapped and excluded. Comparison metrics are diagnostic, not a validation
protocol. Spatially autocorrelated reference labels inflate agreement, so accuracy claims need
spatial-block evaluation and an independent sample. The consumer project owns label selection,
features, model validation, prediction rasters, and their provenance. See
[`docs/classification.md`](docs/classification.md) and
[`docs/products-and-mathematics.md`](docs/products-and-mathematics.md).

## Product and project guides

| Need | Guide |
|---|---|
| Install and run toolkit components in another project | [Running in projects](docs/using-in-projects.md) |
| Browse each product, outputs, and calculations | [Products and mathematics](docs/products-and-mathematics.md) |
| Project manifest, grids and timelines | [General configuration](docs/configuration.md) |
| Sentinel-2 dataset YAML | [S2 configuration](docs/s2-l2a-configuration.md) |
| Sentinel-2 processing | [S2 pipeline](docs/s2-l2a-pipeline.md) |
| Sentinel-1 | [S1 GRD pipeline](docs/s1-grd-pipeline.md) |
| Slope and HAND | [Terrain derivatives](docs/terrain.md) |
| Earth Engine, Dynamic World, static images, climate | [Earth Engine products](docs/earth-engine.md) |
| GeoSenegal archive and polygon rasterisation | [GeoSenegal](docs/geosenegal.md) |
| Land-cover classification helpers | [Classification](docs/classification.md) |
| PRICOS paddy index | [PRICOS](docs/pricos.md) |
| SCL water frequency | [Wetness](docs/wetness.md) |
| Phenology | [Phenology](docs/phenology.md) |
| Browser statistics and lag analysis | [Browser analysis](docs/browser-analysis.md) |
| Raster K-means | [Clustering](docs/clustering.md) |
| Exploratory weighted risk map | [Risk maps](docs/risk-map.md) |

Components with a command-line interface include configured openEO/GEE pipelines, HAND,
phenology, PRICOS, wetness, and verification. GeoSenegal rasterisation and land-cover prediction
are project-orchestrated uses of library functions; K-means and risk maps currently run in the
browser and do not write analytical rasters. The [project guide](docs/using-in-projects.md)
distinguishes these entry points and shows the commands.

## Running the Sentinel-2 pipeline

```sh
python -m soberana_toolkit.openeo.s2_l2a_processing config/datasets/s2_l2a_monthly.yaml
python -m soberana_toolkit.openeo.s2_l2a_processing config/datasets/s2_l2a_monthly.yaml --check
python -m soberana_toolkit.openeo.s2_l2a_processing config/datasets/s2_l2a_monthly.yaml --run
```

| Invocation | Effect |
|------------|--------|
| no flag | Build the graph and write `process_graph.json` and `run_metadata.json` to `output.dir`. |
| `--check` | Also list any processes in the graph that the backend doesn't support. |
| `--run` | Submit a batch job, wait for it, download the result, and split NetCDF into `<band>.nc`. |

Every invocation connects to `source.backend_url` and authenticates through OIDC, including the
dry build without flags.

The processing order is: load the needed bands plus `SCL` → scale → dilated SCL cloud/shadow
mask on the native grid → index formulas per observation at native band resolution → temporal
aggregation → optional gap fill → reproject to the grid → optional AOI clip → optional spatial
window → save. Each index is computed at the coarsest native resolution among the bands in its
formula, so a 20 m band is never upsampled to 10 m to invent detail. Only the composite is
reprojected to the grid. [`docs/s2-l2a-pipeline.md`](docs/s2-l2a-pipeline.md) shows the graph.

Temporal composites write two count products by default:

- `n_images.nc`: source observations selected for each period, before per-pixel masking.
- `n_valid.nc`: unmasked observations that contributed at each pixel. Set
  `output.n_valid: false` to leave it out.

Both counts are made at native resolution and averaged onto the grid by the final reprojection,
so they report the mean number of observations per native pixel under each grid pixel.

`run_metadata.json` records the grid name, path, and SHA-256, along with CRS, resolution,
dates, AOI, bands, config path, generation time, and the job id after `--run`. Any output can
be traced back to the definitions that produced it. The dataset YAML is the source of truth;
there is no separate inventory to keep in sync.

## Verifying products

```sh
python -m soberana_toolkit.verify                                              # every config/datasets/*.yaml
python -m soberana_toolkit.verify --dataset-config config/datasets/<dataset>.yaml
python -m soberana_toolkit.verify --grid <grid-name> path/to/product.nc
```

For each NetCDF, the verifier checks that:

- the CRS matches the grid,
- pixels are square and match the size the grid policy expects,
- nothing was upsampled below `source.native_resolution`,
- the x and y axes are evenly spaced and monotonic,
- the time axis is decoded, strictly increasing, and free of `NaT`.

In dataset mode it checks every top-level `.nc` in `output.dir`, using
`source.native_resolution` from the config.

The output is one finding per line plus a count. Errors exit with status 1. Warnings, such as
a static layer with no time axis or an output that doesn't exist yet, only fail with
`--strict`. `--json findings.json` also writes the findings as JSON. The verifier only reports;
it never modifies files.

## Browsing derived products

```sh
python -m pip install -e "/path/to/soberana-toolkit[serve]"
python -m streamlit run /path/to/soberana-toolkit/src/soberana_toolkit/serve/app.py
```

Run it from the consuming project root; the browser then reads products under `data/derived/`.
When the project lives in a subdirectory, set `SOBERANA_TOOLKIT_DERIVED` to its absolute
`data/derived` directory in the shell before launching. The browser never runs processing.
A product with a single time slice is treated as a static snapshot labelled with its slice date;
the date slider does not select it.

- **Variable selection.** The sidebar lists every product with its variables. Tick or untick a
  product to take all or none of its variables, tick single variables, or use **All variables** at
  the top. Hover a product for its source, period and grid; hover a variable for its description.
  Only ticked variables appear in the product and variable selectors below, and only they are
  plotted, compared by class, paired on a date, or scanned when ranking correlated time series.
- **Product and variable.** NetCDF files are grouped by their parent directory (for example
  `s2_l2a_monthly`). Pick a product, then a raster variable. Time-series rasters get a month
  slider; static rasters need none.
- **Map.** A heatmap of the selected slice, stretched to the 2nd–98th percentile, with the
  variable's description and units when the file records them.
- **Description and formula.** The details panel shows the output description and, for
  configured indices, the formula from `config/datasets/<dataset>.yaml`.
- **Counts.** When sibling `n_images.nc` and `n_valid.nc` exist, you also get the month's
  source-image count and a per-pixel map of valid observations.
- **Class comparison.** Pick a classification, then a product and variable. Sources are the SCL
  fractions from `s2_l2a_monthly` when they exist, plus any spatial raster carrying a
  `code=label` legend attribute, such as the GeoSenegal OCCSOL maps for reference years 2015 and
  2020. You get a histogram for the month and a monthly time series per class. SCL pixels count
  toward each class in proportion to their monthly fraction; a categorical map gives every pixel
  one hard class and ignores pixels outside it. Lines show class medians, which resist isolated
  extremes. Histograms span the 1st–99th percentile, and outliers are folded into the outer bins.
  The pixel-pair scatter can use the same classes, so both variables are compared only within
  one class; for SCL a pixel joins the class with its largest fraction.
- **K-means clusters.** Clusters the selected date's pixels using at least two chosen
  variables, fits on a reproducible sample, and predicts labels for all valid pixels. It shows a
  discrete cluster map, per-cluster pixel counts, shares, and original-value medians, and writes
  no files. The elbow estimate plots within-cluster sum of squares for k=2–10 on a sample as a
  heuristic, not a definitive choice of k. Feature separation is a descriptive score of each
  robust-scaled input's relative between-cluster separation, not a native or causal K-means
  importance. The class-comparison selector switches between fraction-weighted or categorical
  class groups and hard K-means assignments; K-means histograms use unweighted pixels and cover
  the selected date only, since the model is fit to one date.
- **Performance.** Discovery reads only NetCDF metadata. The map and histogram read one month's
  slice. The time series streams one month at a time and is cached, so moving the slider only
  recomputes the histogram.

## Development

```sh
python3.12 -m venv soberana-toolkit-venv
./soberana-toolkit-venv/bin/python -m pip install -e ".[dev,serve]"
./soberana-toolkit-venv/bin/python -m pytest
```

The tests run offline in about 20 seconds; openEO graphs are built against a stub connection.
See [CONTRIBUTING.md](CONTRIBUTING.md) for the test layout, fixtures, and working rules.
`main` is protected, so changes land through pull requests, and GitHub Actions runs the suite on
every push and pull request.
