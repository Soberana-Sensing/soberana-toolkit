# Terrain derivatives: slope and HAND

Two terrain products come out of a static elevation raster: **slope**, the local gradient of the
surface, and **HAND** (height above nearest drainage), which needs flow routing and a channel mask.
Both require a projected CRS in metres. Deriving slope from a geographic grid mixes degrees with
metres; deriving flow directions from one is worse.

Which surface matters as much as the algorithm. A digital surface model (DSM) such as Copernicus
GLO-30 includes canopy and buildings, so it adds slope wherever vegetation or structures stand. A
bare-earth model such as DeltaDTM removes most of that, but not all of it, and it carries its own
uncertainty in tidal flats and wetlands. The product provenance is in the source NetCDF attributes
and in the consuming project's data notes.

## Slope

Implemented in two places:

- `soberana_toolkit.openeo.dem_glo30_processing` builds the slope layer on an openEO backend
  together with the DEM.
- `soberana_toolkit.gee.static_image` computes the slope locally after a Google Earth Engine image
  has been reprojected onto the project grid.

Both use the same kernel definitions and the same output convention: degrees from horizontal,
where 0° is flat and 90° is vertical.

### Pipeline

```text
load elevation and mask source sentinels
  -> reproject to the projected grid at the derivative resolution (bilinear)
  -> convolve two 3x3 gradient kernels
  -> slope = atan(hypot(dz/dx, dz/dy)) in degrees
  -> mask invalid footprints
  -> average to the final grid if derivatives were computed finer than it
  -> trim padding, optionally clip to the AOI
```

### Kernels

Rows run north to south. For a 3x3 window

```text
z1 z2 z3
z4 z5 z6
z7 z8 z9
```

the two supported methods are:

| Method | dz/dx | dz/dy | Divisor |
|---|---|---|---|
| `horn` | `(z3 + 2*z6 + z9) - (z1 + 2*z4 + z7)` | `(z1 + 2*z2 + z3) - (z7 + 2*z8 + z9)` | `8 * pixel_size` |
| `zevenbergen_thorne` | `z6 - z4` | `z2 - z8` | `2 * pixel_size` |

Horn weights all eight neighbours and damps DEM noise, which is why it is the default. The
Zevenbergen–Thorne form uses only the four edge-neighbours; it is better on smooth, well-behaved
surfaces and noisier on rough ones. The magnitude is taken before conversion, so kernel sign
conventions do not matter. Aspect is not produced: it needs the kernel orientation convention of
the backend to be validated on a known tilted plane, and only slope magnitude is currently trusted.

### Derivative scale

The openEO builder has `processing.terrain.derivative_scale`:

| Value | Meaning |
|---|---|
| `native` | Compute derivatives at `min(source native, grid)` metres, then average to the grid. Keeps local relief; a coarse grid receives mean local slope. |
| `grid` | Resample the DEM to the grid first, then take derivatives. This is the slope of the smoothed coarse surface and is generally lower. |

At a 30 m source and a 30 m grid the two are the same. They differ when the grid is coarser than
the source.

The Earth Engine static exporter always computes on the final reference lattice: it reprojects the
source to the exact grid coordinates, then runs the kernels in NumPy. There is no derivative-scale
choice there.

### Nodata rules

- **openEO builder:** with `processing.mask.below_m` set, sea or low-elevation pixels are masked
  before the derivatives and that mask is dilated by the kernel footprint. With `derivative_scale:
  native` the derivative layer is also averaged to the grid.
- **Earth Engine exporter:** a slope cell is written only when the centre and all eight
  neighbours are valid and finite. Raster edges and cells adjacent to a masked sentinel are
  therefore nodata rather than a phantom gradient. See
  `processing.terrain.slope.method` and `output.slope_variable` in
  [`earth-engine.md`](earth-engine.md).

### Interpretation

Slope is in degrees. A 1° slope is about a 1.7% grade. On very flat ground, slope is mostly DEM
noise: local relief of a few decimetres over 30 m produces several degrees. Do not read small
slope differences in a delta as real terrain unless the elevation source supports that precision.
This is also why topographic position index (TPI, available in the openEO builder) is often more
informative than slope in flat terrain.

## HAND

Implemented in `soberana_toolkit.hydrology.hand`. It needs `soberana-toolkit[hydrology]`, which
brings in PyFlwDir. The full product includes the flow-routing diagnostics, not only the HAND
surface, because the channel mask is an assumption the reader must be able to inspect.

### Preconditions

- A static elevation raster on a projected grid with metre coordinates, at least 3x3 cells and
  regularly spaced coordinates.
- Units declared as metres, or passed explicitly.
- A **buffered** DEM. Valid-data edges are treated as outlets, so routing on an AOI-clipped raster
  truncates flow paths near the boundary and biases HAND there.

### Pipeline

```text
buffered DEM
  -> fill depressions, with valid-data edges as outlets
  -> derive D8 flow directions
  -> accumulate upstream contributing area
  -> channel = upstream area >= stream threshold
  -> HAND = filled elevation - filled elevation of the first downstream channel cell
  -> crop to the reference grid (same axis order)
  -> clip to the AOI, reprojecting the GeoJSON with the grid CRS
```

Depression filling follows the priority-flood method of Wang and Liu (2006), as implemented by
PyFlwDir. HAND is measured on the **depression-filled** surface, matching the surface that produced
the D8 directions; using the raw DEM there gives negative HAND wherever a depression was filled.
By default every depression is filled. `max_fill_depth_m` leaves depressions at or deeper than that
depth unresolved; cells whose downstream path ends in an unfilled interior pit that is not a
channel are written as nodata, because there is no channel to measure against, and the count is
recorded in the `unresolved_pit_cells` attribute. The change from filling is written as
`conditioning_delta_m`; large values flag cells where the flow network is an artefact of the
conditioning rather than the observed surface.

`--clip-aoi` takes the target CRS from `--grid` (a name from `config/grids/` or a grid YAML); if
`--grid` is omitted it uses the CRS of the routed raster. The GeoJSON's own `crs` member is used
when present, otherwise RFC 7946's WGS84. The polygon is reprojected to the target CRS before
masking, so the CRS is not hardcoded in the command.

### How channels are found

HAND does **not** ingest river, canal or ditch vectors. Channels are purely topographic: a cell is
a channel when its upstream contributing area, accumulated along D8 flow directions, reaches
`stream_threshold_km2`. The threshold is the only tunable that decides where the drainage network
starts.

Consequences:

- The mask is a model of the drainage network, not an observation. A low threshold produces a
  dense, branched network; a high threshold keeps only the main axes.
- In flat deltas, small elevation errors can reroute flow and move channels by a pixel or more.
- Engineered ditches and canals appear only if the DEM resolves them and their contributing area
  clears the threshold. A 1:200,000 topographic map will usually show more channels than a
  flow-accumulation mask at a practical threshold.
- Tidal creeks may carry little upstream area and drop out even where water is clearly present.

The 0.5 km² threshold used in the examples is illustrative, not a recommendation. Choose it for the
site, inspect `channel_mask` and `conditioning_delta_m`, and test sensitivity before treating HAND
as a covariate.

### Outputs

| Variable | Units | Meaning |
|---|---|---|
| `HAND` | m | Filled elevation above the first channel cell reached along the D8 downstream path; nodata where the path ends in an unfilled non-channel pit. |
| `channel_mask` | 0/1 | Cells where upstream area meets the threshold. |
| `upstream_area_km2` | km² | D8 upstream contributing area. |
| `conditioning_delta_m` | m | Depression-filled elevation minus input elevation. |

The output attributes record the threshold, maximum fill depth, outlet rule, grid CRS, source file,
`unresolved_pit_cells`, and PyFlwDir version. `--reference-grid` routes over the buffer, then keeps
the reference raster's exact coordinates, dimensions and axis order. `--clip-aoi` additionally masks
to the AOI polygon and turns outside cells to NaN; without it the output stays valid across the
whole rectangle. The buffer is
not a catchment boundary: compare results from a larger buffer before treating edge-adjacent values
as stable.

## Validating channels against vector data

Where a project has mapped channels, use them as an independent check. Do **not** feed them into
HAND; that would turn the comparison into circular validation.

A useful comparison has three numbers:

1. **Coverage of the vector network** - the share of vector channel pixels or line length within a
   tolerance (typically 1-10 pixels, 30-300 m) of a computed channel cell.
2. **Precision of the computed network** - the share of computed channel cells within the same
   tolerance of a mapped channel.
3. **HAND on mapped channels** - the median or 90th percentile of HAND where the vector says a
   channel exists. If those values are near zero, the two networks agree about where drainage is
   low; if not, the flow network is displaced.

Rasterise the vectors onto the same lattice with `near` semantics, then use a distance transform or
binary dilation for the tolerance. Report the tolerance and the source scale: a 1:200,000 map is
generalised and should not be expected to match a 30 m flow network cell for cell. A result where
most vector channels fall within a few pixels of the computed network, and mapped channels have low
HAND, supports the channel mask. It does not prove the threshold is right for every use.

The salinization-monitor project documents an example of this check and its measured agreement in
its `docs/TERRAIN.md`.

## References

- Horn, B. K. P. (1981). Hill shading and the reflectance map. *Proceedings of the IEEE* 69(1),
  14-47.
- Zevenbergen, L. W., and Thorne, C. R. (1987). Quantitative analysis of land surface topography.
  *Earth Surface Processes and Landforms* 12, 47-56.
- Wang, L., and Liu, H. (2006). An efficient method for identifying and filling surface depressions
  in digital elevation models for hydrologic analysis and modelling. *International Journal of
  Geographical Information Science* 20(2), 193-213.
- Nobre, A. D., et al. (2011). Height Above the Nearest Drainage - a hydrologically relevant new
  terrain model. *Journal of Hydrology* 404, 13-29.
