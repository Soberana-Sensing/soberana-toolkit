# Running the toolkit in a consuming project

The toolkit is a library, not a second project tree. Keep each project's AOI, dates, source
decisions, YAML configs, raw inputs, and derived products in that project. Install the toolkit into
the project's Python environment and run commands from its root so relative paths resolve there.

The commands below use the tested examples: Sentinel-2 composites for 2024-01-01 to 2024-12-31,
monthly project timelines from 2016-01-01 to 2025-12-31, and the Huachuan PRICOS example for
2019-01-01 to 2019-12-31. Replace site-specific paths and date windows with the consuming
project's actual inputs; record dates in its configs and output metadata.

## 1. Install

From the consuming project root, activate that project's virtual environment and install the
toolkit. Do not install into system Python.

```sh
python -m pip install -e "/path/to/soberana-toolkit"
```

Install optional capabilities only when that project uses them:

```sh
python -m pip install -e "/path/to/soberana-toolkit[gee]"          # Earth Engine products
python -m pip install -e "/path/to/soberana-toolkit[hydrology]"    # HAND routing
python -m pip install -e "/path/to/soberana-toolkit[phenology]"    # phenology metrics
python -m pip install -e "/path/to/soberana-toolkit[geosenegal]"   # GeoSenegal shapefile helpers
python -m pip install -e "/path/to/soberana-toolkit[classification]" # classifier helpers
python -m pip install -e "/path/to/soberana-toolkit[serve]"        # Streamlit browser and K-means
```

Extras can be combined, for example
`".[gee,hydrology,phenology,geosenegal,classification,serve]"`. The core
package requires Python 3.10 or later.

## 2. Establish the project contract

Copy the relevant examples into the consuming project. At minimum, define:

```text
config/
  project.yaml             # recommended: shared grid, timeline, dataset list
  grids/<grid>.yaml        # CRS, pixel size, resolution policy, optional exact extent
  timelines/<period>.yaml # period and inclusive start/end
  datasets/<name>.yaml     # source, processing, output and provenance
data/
  aoi/<site>.geojson
  raw/
  interim/
  derived/
```

The full tested example is under [`../examples/`](../examples/). Copy its
`config/grids/utm28_30m.yaml`, `config/timelines/monthly_2016_2025.yaml`,
`config/project.yaml`, and the dataset config relevant to the product. Replace the example AOI with
the consuming project's GeoJSON, and set each dataset's dates, source resolution, bands, and output
directory. A project may use more than one named grid for data with different native resolution.

Keep credentials out of YAML and version control. Paths are relative to the project root.
Configuration details and validation rules are in [Configuration](configuration.md).

## 3. Authenticate only for remote sources

### Copernicus Data Space openEO

The openEO commands authenticate through the backend's OIDC flow. They connect even when only
building a graph or checking process support. The Sentinel-2 example config covers
2024-01-01 to 2024-12-31; the Sentinel-1 example covers 2016-01-01 to 2025-12-31.

### Google Earth Engine

Install the `gee` extra, authenticate once on the machine, and set the Cloud project in the shell:

```sh
earthengine authenticate
export EE_PROJECT="<registered-earth-engine-project-id>"
```

Configs use `${EE_PROJECT}`. Do not place its value or Earth Engine credentials in a tracked file.
See [Earth Engine credentials](earth-engine.md#credentials).

## 4. Build remote raster products

### Sentinel-2 L2A with openEO

```sh
python -m soberana_toolkit.openeo.s2_l2a_processing \
  config/datasets/s2_l2a_monthly.yaml --check
python -m soberana_toolkit.openeo.s2_l2a_processing \
  config/datasets/s2_l2a_monthly.yaml --run
```

The no-flag form builds and writes `process_graph.json` and `run_metadata.json` without submitting a
batch job. `--check` also compares graph process ids with the backend. `--run` submits the job,
downloads its NetCDF, and splits it into per-variable files. The example's Sentinel-2 source window
is 2024-01-01 to 2024-12-31. Sentinel-2-specific YAML keys are documented in
[S2 L2A configuration](s2-l2a-configuration.md); processing order and count-band meanings are in
the [S2 pipeline guide](s2-l2a-pipeline.md).

### Sentinel-1 GRD with openEO

```sh
python -m soberana_toolkit.openeo.s1_grd_processing \
  config/datasets/s1_grd_monthly.yaml --check
python -m soberana_toolkit.openeo.s1_grd_processing \
  config/datasets/s1_grd_monthly.yaml --run
```

The example's Sentinel-1 window is 2016-01-01 to 2025-12-31. VV and VH, ascending and descending,
and their outputs are handled in separate orbit branches. The config requires both VV and VH; edit
orbit states and the collection window to match the AOI's actual acquisitions. See
[Sentinel-1 processing](s1-grd-pipeline.md).

### Copernicus GLO-30 terrain with openEO

```sh
python -m soberana_toolkit.openeo.dem_glo30_processing \
  config/datasets/dem_glo30.yaml --run
```

The example uses the Copernicus GLO-30 DEM with source acquisitions from 2011–2015. It writes the
configured static bands (the example requests `dem` and `slope_deg`; it also demonstrates TPI
radii). Use a projected grid in metres. See [Terrain derivatives](terrain.md).

### Dynamic World with Earth Engine

```sh
python -m soberana_toolkit.gee --config config/datasets/dynamic_world.yaml
```

The example requests Dynamic World probabilities from 2016-01-01 to 2025-12-31. It writes one
monthly raster per selected probability band and `n_valid`. Selecting all nine bands is optional;
request only what the project needs. A class label map is a separate `argmax` operation, not the
probability raster itself.

### Static Earth Engine image

```sh
python -m soberana_toolkit.gee.static_image \
  --config config/datasets/deltadtm.yaml
```

This example exports DeltaDTM v1.1, published in 2024 with no single acquisition date published.
Its documented source windows include Copernicus GLO-30 acquisitions from 2011–2015, ICESat-2
ATL08 observations from 2018-10-14 to 2023-06-22, GEDI L2A observations from 2019-04-18 to
2023-03-16, and ESA WorldCover 2021. Configure the image asset, band, units, invalid sentinel
values, and provenance for the actual source. The exporter writes the raster, a validity mask, and
`run_metadata.json`; optional slope uses the same validated kernels as the terrain pipeline.

### Climate products with Earth Engine

```sh
python -m soberana_toolkit.gee.climate \
  --config config/datasets/chirps_monthly.yaml
python -m soberana_toolkit.gee.climate \
  --config config/datasets/era5_land_monthly.yaml
```

The examples request CHIRPS daily precipitation and ERA5-Land hourly variables for
2016-01-01 to 2025-12-31. Each writes per-variable monthly rasters, a daily AOI table, a monthly
AOI table, and provenance metadata. Configure sums for accumulations and means for state variables.
The extractor rejects finer-than-native grids for analytical use; an explicitly declared
visualization-only reprojection is the exception. See [Climate series](earth-engine.md#climate-series-chirps-and-era5-land).

## 5. Build local products and analyses

### HAND from a buffered DEM

```sh
python -m soberana_toolkit.hydrology.hand \
  data/interim/hand/dem_buffer.nc data/derived/terrain/HAND.nc \
  --variable dem --elevation-units m --stream-threshold-km2 0.5 \
  --reference-grid data/derived/terrain/dem.nc \
  --reference-variable dem --overwrite
```

The example illustrates GLO-30 source acquisitions from 2011–2015, not a recommended channel
threshold. Route on a buffered elevation surface; valid raster edges are outlets. Use
`--clip-aoi data/aoi/<site>.geojson` only when the output should be masked to the AOI polygon. The
algorithm and diagnostic layers are described in [Terrain: HAND](terrain.md#hand).

### SCL water-frequency raster

After the configured Sentinel-2 run has written `scl_water.nc` and `n_valid.nc`, run:

```sh
python -m soberana_toolkit.wetness.scl_frequency \
  --derived data/derived \
  --out data/derived/wetness/scl_water_frequency.nc
```

The output date window is taken from the input Sentinel-2 time axis, for example the example
project's monthly timeline 2016-01-01 to 2025-12-31. The calculation weights each monthly water
fraction by its valid-observation count. See [SCL water frequency](wetness.md).

### Phenology

```sh
python -m soberana_toolkit.analysis.phenology \
  config/phenology/huachuan_2019.yaml
```

The example uses monthly Sentinel-2 NDVI for 2019-01-01 to 2019-12-31 and assumes one season per
pixel. Split multi-year inputs into one-year runs. See [Phenology](phenology.md).

### PRICOS

```sh
python -m soberana_toolkit.rice.prico config/prico/huachuan_2019.yaml
```

The example uses 2019 Sentinel-2 NDVI/MNDWI and Sentinel-1 VH. Its transplanting and peak windows
are day-of-year ranges to calibrate for that site's 2019 crop calendar; they are not universal
defaults. See [PRICOS](pricos.md).

### GeoSenegal polygon rasterisation

The toolkit provides `geosenegal.catalogue` to list/read shapefile members in ZIP archives and
`geosenegal.rasterise.rasterise_classes` to burn a project's coded polygons onto its grid. There
is deliberately no generic command: source archive names, member paths, class field, and target
taxonomy differ by project. The project owns a thin script that selects those values, then calls
the reusable functions. See [GeoSenegal](geosenegal.md). The example reference years are 2015 and
2020; their acquisition date is not published.

### Classification workflow

There is no general classification CLI because label sources, canonical taxonomy, features, fit
strategy, and output schema are project decisions. The toolkit supplies reusable pieces. Example
pattern for Géo Sénégal reference labels from 2015 and 2020 with Sentinel features dated
2016-01 through 2025-12:

```python
import xarray as xr
from soberana_toolkit.classification.features import WindowSpec, trailing_features
from soberana_toolkit.classification.labels import canonical_labels
from soberana_toolkit.classification.model import build_training_table, new_classifier
from soberana_toolkit.classification.taxonomy import TAXONOMY_V1

labels = canonical_labels(
    "data/derived/geosenegal_occsol_2020/occsol.nc",
    variable="occsol",
    taxonomy=TAXONOMY_V1,
    source="geosenegal_occsol",
)
with xr.open_dataset("data/derived/s2_l2a_monthly/NDVI.nc") as source:
    ndvi = source["NDVI"].load()
months = ndvi["t"].sel(t=slice("2020-01-01", "2020-12-01")).values
features = trailing_features(
    ndvi,
    WindowSpec(months=24, min_months=6, statistics=("mean", "min", "max")),
    months=months,
)
table = build_training_table(features, labels, months=months)
model = new_classifier().fit(table.features, table.labels)
```

Use the full feature stack and exact feature order at inference, persist model metadata, and evaluate
with spatial blocks and an independent sample. The example code is only a single-feature sketch,
not a validated model recipe. See [Classification](classification.md).

## 6. Verify and inspect

Run the alignment gate after products have been written:

```sh
python -m soberana_toolkit.verify
python -m soberana_toolkit.verify \
  --dataset-config config/datasets/s2_l2a_monthly.yaml
python -m soberana_toolkit.verify \
  --grid utm28_30m data/derived/s2_l2a_monthly/NDVI.nc
```

The no-argument form checks `config/project.yaml` when present, otherwise dataset configs under
`config/datasets/`. The verifier reports; it never repairs a product.

For browser exploration, install `serve` and run from the project root:

```sh
python -m streamlit run \
  /path/to/soberana-toolkit/src/soberana_toolkit/serve/app.py
```

The browser discovers NetCDF products under the consuming project's `data/derived/`. When the
project lives in a subdirectory, set `SOBERANA_TOOLKIT_DERIVED` to its absolute `data/derived`
directory. It provides
maps, class-conditional statistics, time-series analysis, K-means clustering, and an exploratory
weighted risk map. K-means and risk maps are in-memory views; they do not write analytical rasters.
See [Browsing derived products](../README.md#browsing-derived-products).

## Reproducibility and boundaries

- Keep each product's source window, grid, resolution, processing choices, and provenance with the
  project config and output metadata.
- A toolkit API is not automatically a supported end-to-end CLI. GeoSenegal rasterisation and
  land-cover prediction need project-owned orchestration.
- Do not use display-upsampled climate rasters for modelling or statistics.
- Do not call raw classifier `predict_proba` output calibrated confidence unless a calibration
  method has actually been fitted and evaluated.
