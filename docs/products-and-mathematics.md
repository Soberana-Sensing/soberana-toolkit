# Products and mathematics

This page is the index of the toolkit's reusable products, analyses, and calculations. It separates
what a component computes from where a consuming project stores its inputs and outputs. The project
owns its AOI, dates, source choices, thresholds, and output paths; the toolkit owns the reusable
algorithms and processing mechanics.

## Product and analysis index

| Component | Product or result | Main calculation | Run guide |
|---|---|---|---|
| Named grid and timeline | No raster; shared spatial and temporal contracts | Snap extents to whole pixels; derive exact pixel centres and expected period starts | [Configuration](configuration.md), [Project use](using-in-projects.md) |
| openEO Sentinel-2 | Per-band composites; example source window 2024-01-01 to 2024-12-31; optional SCL fractions and counts | Apply spectral formulas per observation, then temporal reducers and one final grid reprojection | [S2 config](s2-l2a-configuration.md), [S2 pipeline](s2-l2a-pipeline.md), [General config](configuration.md) |
| openEO Sentinel-1 GRD | Per-orbit composites; example window 2016-01-01 to 2025-12-31; derived ratios/differences and counts | Calibrate to linear power, mask, composite and multilook in linear power, then convert to dB | [S1 pipeline](s1-grd-pipeline.md) |
| openEO Copernicus GLO-30 | Static elevation from source acquisitions 2011–2015; slope and optional topographic-position rasters | 3×3 finite differences for slope; local elevation minus neighbourhood mean for TPI | [Terrain](terrain.md) |
| GEE Dynamic World | Monthly probabilities and valid-scene counts; example window 2016-01-01 to 2025-12-31 | Per-month arithmetic mean of class probabilities | [Earth Engine](earth-engine.md) |
| GEE static image | Static raster, validity mask, optional slope; DeltaDTM v1.1 published 2024, no single acquisition date published | Mask configured sentinel values, reproject to the target grid, optionally compute slope | [Earth Engine](earth-engine.md), [Terrain](terrain.md) |
| GEE climate | Monthly rasters and daily/monthly AOI tables; examples use 2016-01-01 to 2025-12-31 | Sum accumulations; average state variables; reject incomplete monthly totals | [Earth Engine](earth-engine.md) |
| GeoSenegal helpers | ZIP shapefile reads and categorical rasters; example OCCSOL reference years 2015 and 2020, no acquisition date published | Burn source polygons onto a grid; preserve a class-code legend | [GeoSenegal](geosenegal.md) |
| HAND | HAND and routing diagnostics; example elevation source GLO-30 acquisitions 2011–2015 | Priority-flood depression filling, D8 flow routing, accumulation, thresholded channels, downstream elevation difference | [Terrain](terrain.md) |
| SCL water frequency | Static `wetness_scl` and `n_months`; example Sentinel-2 window 2016-01-01 to 2025-12-31 | Pool monthly water fractions weighted by valid observation counts | [Wetness](wetness.md) |
| PRICOS | Annual continuous rice index; example input window 2019-01-01 to 2019-12-31 | Harmonic smoothing of optical indices; phenological-window extrema; product of four component scores | [PRICOS](pricos.md) |
| Phenology | Static per-pixel season metrics; example Sentinel-2 NDVI window 2019-01-01 to 2019-12-31 | Smooth an approximately annual vegetation-index series, detect season points, derive lengths, rates, and integrals | [Phenology](phenology.md) |
| Classification helpers | Canonical labels for example reference years 2015 and 2020; feature series 2016-01 through 2025-12 | Causal rolling statistics, spatial folds, gradient-boosted trees, confusion-derived scores | [Classification](classification.md) |
| Raster clustering | In-memory clusters for the date selected in the consumer's browser | Robust scaling and K-means on sampled pixels; predict every complete pixel | [Clustering](clustering.md) |
| Browser statistics | Summaries for the date range present in selected project products; example timeline 2016-01-01 to 2025-12-31 | Fractional membership weights, robust scaling, Pearson/Spearman statistics, calendar-month median anomalies | [Browser analysis](browser-analysis.md) |
| Browser risk map | In-memory index; example CRSI source window 2016-01-01 to 2025-12-01; HAND source has no acquisition date published | Temporal reducer, optional inversion and min–max scaling, normalized weighted mean | [Risk maps](risk-map.md) |

The browser's risk maps and K-means results are exploratory views: they are not saved as analytical
products. Classification prediction is a project workflow built from reusable helpers; the toolkit
does not provide a one-command, project-independent model trainer or monthly raster writer.

## Shared grid mathematics

For resolution `r`, fixed pixel-edge origin `(west, south)`, column `i`, and row `j`, pixel centres
are:

```text
x_i = west  + (i + 1/2) r
y_j = south + (j + 1/2) r
```

An AOI bounding box is transformed into the grid CRS and snapped outward:

```text
west'  = floor(west / r)  r       east'  = ceil(east / r)  r
south' = floor(south / r) r       north' = ceil(north / r) r
```

A fixed `grid.extent` instead defines one exact lattice for every product. `native_or_grid` sets
the effective output pixel size to `max(grid resolution, source native resolution)`. `grid_only`
uses the grid resolution even for coarser sources; such upsampling must be declared
`visualization_only` and must not feed statistics, models, or calibration. Reprojection changes
pixel placement, not the information content of a coarse source. See [Configuration](configuration.md)
for the contract and verifier rules.

For timelines with a fixed calendar rule, expected timestamps are generated at period starts.
Monthly composites use the first of each month; weekly openEO products use the Sunday that starts
the week. The verifier checks exact count, ordering, and expected starts. See
[Configuration: timelines](configuration.md#timeline-file).

## Optical and radar calculations

### Sentinel-2 indices and fractions

Index formulas live in each consumer's dataset YAML, so a project can choose its own indices. The
common normalized-difference form is:

```text
NDVI = (NIR - red) / (NIR + red)
```

The formula parser supports arithmetic and a short function whitelist. `safe_div(a, b)` returns
nodata where `b == 0`; `sqrt_clip(x)` computes `sqrt(max(x, 0))`. Reflectance scaling, SCL masking,
per-observation index calculation, and temporal compositing order are documented in the
[configuration reference](configuration.md#processing-order) and [S2 graph guide](s2-l2a-pipeline.md).

For an SCL class `c`, each valid observation is converted to an indicator
`I(class == c)`. Its temporal mean is the fraction of valid observations in that class. `n_images`
counts source observations in the period before per-pixel masking; `n_valid` counts observations
that remain valid at each pixel. This distinction matters when interpreting fractions or deriving
water frequency.

### Sentinel-1 GRD

The openEO SAR process returns calibrated backscatter in linear power `P`. The pipeline never
averages dB values:

```text
dB(P) = 10 log10(P)
P      = 10^(dB / 10)
```

Each monthly composite averages the valid per-scene linear-power observations. Spatial multilooking
also averages linear power; at a coarser output grid this is the mean power of the finer cells
inside each output pixel. The composite is then converted to dB.

Optional cosine incidence normalisation, applied per observation, is:

```text
P_ref = P * cos(theta_ref) / cos(theta)
```

It is a Lambertian approximation, not a soil-specific correction. Ascending and descending passes
are separate products because look geometry and incidence-angle distributions differ.

For composited polarizations:

```text
ratio_vv_vh   = mean(VV) / mean(VH)
diff_vv_vh_db = 10 log10(mean(VV)) - 10 log10(mean(VH))
              = 10 log10(ratio_vv_vh)
```

The ratio is therefore a ratio of composited means, not the mean of per-scene ratios. See the
[Sentinel-1 pipeline](s1-grd-pipeline.md).

### Terrain

Slope is the angle whose tangent is the magnitude of the terrain gradient:

```text
slope_deg = atan(sqrt((dz/dx)^2 + (dz/dy)^2)) * 180/pi
```

The Horn and Zevenbergen–Thorne 3×3 finite-difference kernels estimate `dz/dx` and `dz/dy`.
Topographic Position Index at radius `R` is:

```text
TPI_R = elevation_at_centre - mean(elevation in circular R-neighbourhood, centre excluded)
```

Positive TPI means locally higher ground; negative TPI means locally lower ground. HAND follows a
D8 downstream path to the first channel cell:

```text
HAND(cell) = conditioned_elevation(cell) - elevation(first downstream channel cell)
```

The channel is a topographic threshold on D8 contributing area, not a supplied waterway vector.
Slope kernels, nodata handling, depression filling, and channel-threshold caveats are in
[Terrain derivatives](terrain.md).

### Dynamic World probabilities

For each selected Dynamic World class and month, the raster stores the arithmetic mean of that
class's per-scene probability over the month. `n_valid` records the number of scenes with a valid
probability. A month with no valid scenes is NaN, not a zero-probability month. The nine class
probabilities are separate variables; argmax classification, if desired, is a consumer-side
operation.

### Climate aggregates

For daily or hourly input `x`, configured accumulation variables use sums and state variables use
means. Monthly total is only reported when every expected daily value is present:

```text
monthly_sum = sum(x_d), when all days d are finite; otherwise NaN
monthly_mean = mean(x_d over finite days)
```

This prevents a partial rainfall sum from being mislabeled as a full-month total. Scale and offset
conversions are applied from the config (for example, kelvin to Celsius or metres to millimetres).
Native-scale AOI daily/monthly tables are written alongside optional spatial rasters. If a coarse
source is projected to a finer grid, the raster is explicitly visualization-only. Details and
supported sources are in [Earth Engine products](earth-engine.md).

## Analysis, ML, and categorical products

### Categorical comparison

Let `C_ij` count cells with reference class `i` and predicted class `j`, after excluding nodata
and unmapped codes. With `N = sum(C)`:

```text
accuracy  = sum(diag(C)) / N
precision_i = TP_i / (TP_i + FP_i)
recall_i    = TP_i / (TP_i + FN_i)
F1_i        = 2 precision_i recall_i / (precision_i + recall_i)
IoU_i       = TP_i / (TP_i + FP_i + FN_i)
```

Cohen's kappa is `(p_observed - p_expected) / (1 - p_expected)`, where observed agreement is
accuracy and expected agreement is the chance agreement implied by the confusion-matrix marginals.
Macro F1 is the unweighted mean over classes represented in the reference. These are comparison
metrics, not a validation design: spatial dependence in labels can inflate every agreement score.

### Causal land-cover features and model

For target month `t`, window length `L`, and pixel `p`, the feature window is
`[t-L+1, ..., t]`; it never includes a future month. Each configured statistic is calculated from
finite observations only, and the feature is NaN if fewer than `min_months` observations are
finite. Supported statistics are mean, median, interquartile range (`Q3 - Q1`), minimum, and
maximum.

The training table contains one row per mapped labelled pixel per selected month. Label code 0 is
excluded. `pixel_fraction` samples labelled pixels reproducibly, retaining the selected pixels
across the chosen months. Spatial CV assigns whole square coordinate blocks to folds so adjacent
pixels do not cross between train and test. The default estimator is scikit-learn histogram
gradient boosting with balanced class weights.

`predict_proba` gives estimator class probabilities. They are not calibrated by the toolkit helper;
do not interpret confidence as a calibrated probability without a separate held-out calibration
step. See [Classification](classification.md) for APIs, the GeoSenegal example and validation
limits.

### K-means raster clustering

For each selected pixel, the clusterer forms a feature vector from the chosen rasters. Pixels with
any non-finite feature are excluded. Values are clipped at each feature's 1st and 99th percentiles,
then transformed with a robust scaler (median and interquartile range). K-means minimizes
within-cluster squared Euclidean distance:

```text
sum over clusters k and pixels i in k: ||z_i - centroid_k||^2
```

It is fitted on a reproducible sample and predicts labels for all valid pixels in chunks. The elbow
curve reports this within-cluster sum of squares (`inertia`) for candidate `k` values; the elbow is
a heuristic, not a statistical test. The feature-separation percentages are between-cluster
variation contributions in the robust-scaled feature space, not causal importance. Full controls
and interpretation are in [Clustering](clustering.md).

### Browser statistics

The browser uses fractional class values as statistical weights, not hard memberships. Weighted
medians, normalized histograms, percentile clipping and tail reporting are defined in
[Browser statistics and analysis](browser-analysis.md). Pixel-pair comparisons remove 1.5-IQR
outliers and map retained values to [-1, 1] only when scaling is enabled; lag rankings are
descriptive Pearson correlations, not causal inference.

### PRICOS and SCL wetness

PRICOS combines optical and radar phenology into an annual paddy index. Its components and
assumptions are detailed in [PRICOS](pricos.md). The SCL wetness raster pools monthly class
fractions using `sum(fraction * valid_count) / sum(valid_count)`; see [Wetness](wetness.md).

### Products that are not model outputs

GeoSenegal rasterisation is categorical polygon burning, not a 30 m observation or a statistical
classifier. The value in a cell is the class code of the polygon burned there; cells outside all
polygons are NaN. See [GeoSenegal](geosenegal.md).

Phenology derives season metrics with the TIMESAT 3.3 methods in the vendored PhenoloPy adapter;
because method choice changes SOS/EOS, consult [Phenology](phenology.md) for the metric definitions
and limits. The browser risk map is an explicitly user-weighted heuristic, not a fitted model;
its reducers and weighted-sum formula are in [Risk maps](risk-map.md).
