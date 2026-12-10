# Sentinel-2 L2A pipeline: graph and metadata

This page covers `soberana_toolkit.openeo.s2_l2a_processing`. It explains the openEO graph the
module builds, the order of its steps, and the `run_metadata.json` it writes. The general
config-to-product flow is in [`README.md`](../README.md#how-the-pieces-connect). Shared project,
grid and timeline settings are in [`configuration.md`](configuration.md); Sentinel-2 dataset keys
are in [`s2-l2a-configuration.md`](s2-l2a-configuration.md).

## Processing order

```text
load bands + SCL -> scale -> dilated SCL mask -> indices per observation (native resolution)
-> temporal aggregation -> gap fill -> reproject to the grid -> AOI clip -> spatial window
```

- Masks and indices run per observation, before compositing.
- Each index runs on the coarsest native resolution among the bands in its formula. An operand at
  a finer resolution is resampled with `average`. No band is upsampled.
- The temporal composite runs at native resolution.
- Only the composite is reprojected to the grid. Reprojection uses `resample.method` for
  indices and raw bands, and `resample.scl_method` for SCL fractions and counts.

## Process graph

The chart shows the shape of the graph written to `process_graph.json`. Node ids and counts
depend on the config. The chart names process ids, not node numbers. The example config is
`examples/config/datasets/s2_l2a_monthly.yaml`, with source window 2024-01-01 to 2024-12-31.

```mermaid
flowchart TD
    Load["load_collection: SENTINEL2_L2A<br/>2024-01-01 to 2024-12-31 (end exclusive in graph)<br/>AOI + cloud cover <= 15%"]
    Load --> Spectral["filter_bands: role bands<br/>scale by 0.0001, one cube per role"]
    Load --> SCLInput["filter_bands: SCL"]
    SCLInput --> Dilate["to_scl_dilation_mask<br/>on native SCL grid"]

    Spectral --> Formula["Index formulas, per observation<br/>merge_cubes arithmetic on single-band cubes<br/>operands at finer resolution: resample_cube_spatial (average)"]
    Formula --> IndexMask["mask per index<br/>mask cube resampled (near) if resolutions differ"]
    Dilate --> IndexMask
    IndexMask --> IndexMonths["aggregate_temporal_period<br/>monthly median, native resolution"]

    Load --> SCLClasses["filter_bands + equality<br/>SCL class indicators: water, vegetation, soil"]
    SCLClasses --> ClassMask["mask with dilated SCL mask"]
    Dilate --> ClassMask
    ClassMask --> ClassMonths["aggregate_temporal_period<br/>monthly mean (class fractions)"]

    Spectral --> RoleMask["mask raw roles<br/>(only when output.bands lists a role)"]
    Dilate --> RoleMask
    RoleMask --> RoleMonths["aggregate_temporal_period<br/>monthly median"]

    Spectral --> Valid["first role band, masked"]
    Dilate --> Valid
    Valid --> ValidMonths["aggregate_temporal_period<br/>monthly count: n_valid"]

    Load --> SceneCount["replace_nodata on SCL<br/>no mask applied"]
    SceneCount --> SceneMonths["aggregate_temporal_period<br/>monthly count: n_images"]

    IndexMonths --> Gap["apply_dimension: array_interpolate_linear<br/>optional gap fill, not for counts"]
    ClassMonths --> Gap
    RoleMonths --> Gap
    Gap --> IndexGrid["resample_spatial<br/>grid CRS and pixel size, method"]
    ValidMonths --> CountGrid["resample_spatial<br/>grid CRS and pixel size, scl_method"]
    SceneMonths --> CountGrid
    Gap --> ClassGrid["resample_spatial<br/>grid CRS and pixel size, scl_method"]

    IndexGrid --> Merge["merge_cubes<br/>all bands on the grid"]
    ClassGrid --> Merge
    CountGrid --> Merge
    Merge --> Clip["mask_polygon<br/>optional AOI clip"]
    Clip --> Save["save_result: NetCDF"]
    Save --> Download["Script downloads the combined NetCDF"]
    Download --> Split["Local split in s2_l2a_processing.py"]
    Split --> Files["One .nc per output band<br/>for example NDVI.nc, scl_water.nc, n_valid.nc"]
```

The last three boxes run in the script after the openEO job finishes. The splitter is not an
openEO process. The chart omits the individual addition, multiplication and division nodes in
each index formula.

Without temporal aggregation, the graph has no monthly steps. The count bands are not added
either. Without gap fill, the `apply_dimension` step is not added.

## run_metadata.json

`run_metadata.json` summarises the inputs and settings of one run. It is not a processing graph.
The chart below uses the example config. Its dates are 2024-01-01 to 2024-12-31.

```mermaid
flowchart LR
    Config["config/datasets/s2_l2a_monthly.yaml<br/>dataset name, source, dates, AOI,<br/>temporal settings, requested bands"]
    Grid["config/grids/utm28_30m.yaml<br/>grid name, CRS, resolution, policy"]
    Hash["SHA-256 of grid definition"]
    Meta["run_metadata.json"]
    Config --> Meta
    Grid --> Meta
    Grid --> Hash --> Meta
    Meta --> Identity["SENTINEL2_L2A<br/>Copernicus Data Space via openEO"]
    Meta --> Period["2024-01-01 to 2024-12-31<br/>monthly median"]
    Meta --> Spatial["EPSG:32628<br/>30 m, native_or_grid"]
    Meta --> Selection["requested bands + n_valid + n_images<br/>NetCDF"]
    Meta --> Provenance["AOI path + config path<br/>generation timestamp, job_id after --run"]
```

The metadata keys did not change with the processing-order fix. The run settings they record do
not depend on step order. A run made before the fix describes the same inputs. Its pixel values
differ, because they came from the old order.
