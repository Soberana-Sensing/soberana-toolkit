# Browser statistics and analysis

The optional Streamlit browser reads existing NetCDF products under a consuming project's
`data/derived/`; it does not run remote processing or persist analysis rasters. Its date slider
uses the project timeline. Results depend on each selected product's recorded date window; for
example, the minimal timeline example covers 2016-01-01 to 2025-12-31.

## Maps and histograms

Continuous rasters are displayed with a 2nd–98th percentile stretch for visibility. The data are
not changed. Categorical variables with a `code=label` legend use discrete class colors instead.
Temporal data select the slice at the chosen date; static rasters do not. A variable with a
single time slice is shown regardless of the slider date and its plot title carries the slice date.

Histogram bins use a Freedman–Diaconis width:

```text
width = 2 * IQR(values) / cbrt(n)
```

For at least 100 finite values, displayed edges span the 1st–99th percentiles and are capped at 50
bins. Values outside those edges are clipped into the edge bins, while their weighted tail shares
are reported separately. Smaller samples use min/max. These display choices do not rewrite the
source values.

## Class-conditional summaries

For a hard categorical raster, the browser creates a one-hot mask per class. For SCL fractions, each
pixel has a soft class membership `w_i` between 0 and 1. With class-fraction source `w_i` and
selected continuous value `x_i`:

```text
support = sum(w_i) over cells with finite x_i and w_i
```

The displayed median is the weighted median: values are sorted and accumulated by their weights
until the 50th weighted percentile. Histograms use `w_i` as the cell weight and normalize bin
counts by `support`. This means a fractional SCL pixel contributes proportionally rather than as
one full hard class. A hard map contributes weight 1 to its code and 0 to the others; nodata is
ignored.

The monthly class time series is the same weighted spatial median computed for each date. The
all-pixels series is the ordinary median of finite raster cells per date. A class anomaly subtracts
the median value for that calendar month across the selected series:

```text
anomaly_t = class_median_t - median(class_medians for the same month-of-year)
```

This is a descriptive seasonal baseline, not a trend or causal estimate.

## Pixel-pair comparison

Two rasters are compared only when their coordinate axes share a pixel lattice. They may have
different extents; only overlapping coordinates with finite values are paired. An optional class
mask restricts those pairs. For SCL fraction sources, the hard class mask assigns each pixel to the
class with its largest positive fraction.

With scaling enabled, each variable is handled separately: observations outside its Tukey
`1.5 * IQR` fences become NaN, then remaining values are min–max mapped to [-1, 1]. Reported
statistics are Pearson correlation, Spearman correlation, and the least-squares line
`y = slope*x + intercept`. With scaling disabled, stored values are used and no outlier removal is
applied. These are associations, not causal relationships.

## Lagged time-series ranking

For each pair of AOI series on identical timestamps, the browser computes Pearson correlation at
lags 0 through 6. At lag `k`, the first series leads the second by `k` monthly steps:

```text
r_k = corr(x[0 : n-k], y[k : n])
```

The browser reports paired-month count and ranks pairs by absolute `r`. At lag 0 the relationship
is undirected; at positive lags both lead directions are tested. Searching many pairs and lags
creates selection bias, so high correlations are hypotheses to check with a model and independent
evidence, not causal findings.

## Phenology from a browser series

The **Compute phenology** control uses the selected class-median series in raw units, splits it by
calendar year, and runs annual phenometrics when a year has at least six finite periods. It displays
SOS, POS, EOS, length and peak. It does not use chart anomaly/scaling toggles. Definitions and
sampling limitations are in [Phenology](phenology.md).

## K-means

K-means clusters one chosen date and is not saved. Its robust scaling, clipping, fitting sample,
inertia, and separation scores are defined in [Clustering](clustering.md).

## Variogram

The variogram section estimates spatial correlation in the first plot's continuous variable at
the selected date. It samples reproducible random pixel pairs up to a chosen max lag (map
units, capped at half the raster diagonal), bins half the squared difference by distance, and
fits one theoretical model by least squares weighted by the square root of each bin's pair
count: spherical, exponential, Gaussian, or Matérn. The Matérn smoothness ν (0.3–3.0) controls
short-lag roughness and is set by slider, not fitted. The nugget can be pinned at zero.

Control defaults follow standard practice (Webster & Oliver's *Geostatistics for Environmental
Scientists*; Journel & Huijbregts; Isaaks & Srivastava): max lag at most half the extent,
because large-lag estimates get unstable, but at least roughly twice the correlation range so
the sill plateau is visible — widen it while the curve still rises, narrow it once the curve
flattens early. Ten to fifteen lag bins is the usual count. Bins with fewer than 30 pairs are
dropped; aim for 100 or more pairs per bin in every direction shown, so the sampled-pair count
should be at least bins × directions × 100. Distances are sampled uniformly, so equal-width
bins start with roughly equal pair counts before edge effects.

An omnidirectional variogram averages all orientations. Directional mode instead computes
separate variograms along the E–W, NE–SW, N–S, and NW–SE pixel axes, each pair restricted to
an azimuth wedge (default ±22.5°, half the 45° spacing between axes), each with its own fit of
the same model. Systematically different fitted ranges indicate geometric anisotropy. The plot
shows empirical points (hover reads the pair count) under the fitted curves, with fitted
nugget, partial and total sill, range, and RMSE per direction. It is a descriptive summary of
the displayed slice, computed in the browser and not saved; a strong large-scale trend
inflates the semivariance at long lags, so read rising curves with that in mind. Categorical
first-plot variables are skipped.

## Run from the consuming project

Install the `serve` extra and launch the app from the project root so `data/derived/`,
`config/datasets/`, and timelines resolve there. Set `SOBERANA_TOOLKIT_DERIVED` to an absolute
derived-data directory when the consuming project lives in a subdirectory:

```sh
python -m pip install -e "/path/to/soberana-toolkit[serve]"
python -m streamlit run \
  /path/to/soberana-toolkit/src/soberana_toolkit/serve/app.py
```

See [Running in projects](using-in-projects.md#verify-and-inspect).
