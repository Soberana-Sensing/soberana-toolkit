# Risk maps from raster layers

The browser's **Risk map** section combines raster layers into one index. It supports a general
weighted overlay and a land-cover-stratified overlay, for exploratory work such as a salinity-risk
sketch using vegetation indices, HAND, rainfall, or other products in `data/derived`.

The result is a **heuristic index**, not a calibrated prediction. Weighted overlays express a
hypothesis about which layers matter and in which direction. Turning the index into an actual
salinity estimate needs field samples and a fitted model, which this section does not do.

## Pipeline

Each layer goes through these steps:

1. **Aggregate over time** - combine a statistic with a window, then optionally summarize
   across windows. Static rasters skip this step.
2. **Invert** - optional negation, for layers where low values mean high risk.
3. **Scale** - min-max stretch to [0, 1], or leave the values as they are.
4. **Weight and average** - weights are normalized to sum to one.

Layers must share a grid. The first layer supplies the output grid; every other layer is
resampled onto it with bilinear interpolation (nearest for class layers). Pixels need a finite
value in every layer to receive a risk value, so the output is the intersection of valid
coverage.

Inversion happens **before** scaling, so `minmax(-HAND)` is the same as `1 - minmax(HAND)`, but
the rule also works for unscaled values.

## Time aggregation

Time aggregation is composed from three choices: a statistic, a window, and a summary across
windows.

### Statistics

| Statistic | Meaning inside one window |
| --- | --- |
| `mean` | Mean of the periods |
| `median` | Median of the periods |
| `min` | Smallest period |
| `max` | Largest period |
| `p25` | 25th percentile |
| `p75` | 75th percentile |
| `percentile` | Custom percentile, 0-100 |
| `integral` | Trapezoidal area under the curve in value-days |

### Windows

| Window | Periods included |
| --- | --- |
| Entire series | Every available period |
| Date window | Periods inside an inclusive start and end date |
| Browser date | The exact slice at the date selected in the sidebar |
| Rolling window (months) | One trailing window per observed month, spanning that month plus the previous `N - 1` months |
| Calendar year | One window per calendar year |

### Summaries across windows

`Entire series` and `Date window` produce one window, so their only summary is `value`.
`Rolling window` and `Calendar year` produce many windows and are collapsed by one of:

| Summary | Meaning |
| --- | --- |
| `max` | Largest window result |
| `mean` | Mean of the window results |
| `median` | Median of the window results |
| `latest` | Window ending last |

A window whose statistic cannot be computed at a pixel, for example an integral over a single
period, contributes no value there. `max`, `mean` and `median` ignore those missing windows,
and a pixel with no valid window stays blank.

### Common combinations

| Goal | Statistic | Window | Summary |
| --- | --- | --- | --- |
| Long-term mean | `mean` | Entire series | `value` |
| Worst annual mean | `mean` | Calendar year | `max` |
| Maximum rolling two-year integral | `integral` | Rolling, 24 months | `max` |
| Integral over a chosen window | `integral` | Date window | `value` |
| Exact monthly slice | any (ignored) | Browser date | `value` |
| Upper-quartile exposure | `p75` | Entire series | `value` |

The maximum rolling integral slides a trailing window forward one month at a time. The older
single-reducer `max_rolling_2year_integral` instead used complete calendar-aligned two-year
windows; the composed version is defined by the window length in months, not by calendar
boundaries.

`integral` uses actual elapsed days between observations. An interval is included only when
both endpoint values are finite; gaps are not bridged. Its units are source-value × days (for a
unitless index, index-days), so results depend on the duration of the window.

CRSI is negatively related to soil salinity (Scudiero et al. 2015, r about -0.75), so a salinity
risk layer should invert it: higher CRSI means healthier canopy and lower risk.

## Browser use

1. Open **Risk map** and expand **Build a risk map**.
2. Choose **Weighted layers** for one shared equation, or **By land-cover class** for separate
   equations by class. A class raster must be selected in the browser's product/variable list.
3. In stratified mode, choose a categorical classification and include the desired classes. SCL
   fractions are not offered as land-cover classifications. Each included class starts with its
   own layer; add more layers to that class as needed. Classes left unchecked or without a rule
   remain blank. The categorical map is read at the selected browser date.
4. For a temporal layer in stratified mode, choose **Window aggregation** or **Seasonal feature**.
   The latter is enabled when a monthly CHIRPS precipitation variable is available. It derives wet
   months from the selected precipitation raster's monthly climatology: the wet season is the
   contiguous window with the greatest mean monthly rainfall total, and the remaining months are
   dry. Its length defaults to six months and is configurable. With the `monthly_2016_2025`
   timeline, the CHIRPS input spans 2016-01-01 to 2025-12-01.
5. Seasonal features include annual-composite median, interannual IQR, Sen's slope per year,
   valid seasonal years, valid monthly observations, and optional fraction of observations above a
   raw index threshold. The minimum valid months per year and minimum valid years are configurable.
   Threshold frequency is an index summary, not a probability of measured salinity.
6. Each class layer has independent direction, scaling and weight. Min-max scaling is calculated
   within that class. Weights are normalized within each class, and all selected layers must be
   finite for a pixel to receive that class's score.
7. In weighted mode, for each layer choose:
   - product and variable
   - statistic (temporal variables only)
   - window, including **Rolling window (months)** with its length, or **Date window** with
     its own start and end
   - summary across windows when the window is rolling or per calendar year
   - whether lower values mean higher risk
   - scaling
   - weight
   Press **+ Add layer** to append another layer. In stratified mode, add layers inside the
   relevant class panel instead.
8. Optionally colour the scatter plot by a class source. The class options follow the class
   variables selected in the sidebar, so a selected `geosenegal_occsol` map can provide its
   land-cover classes. Binary masks such as channel/not-channel and valid/invalid are not offered
   as class sources. The class map is read at the date selected in the sidebar; the risk map is
   not restricted.
9. Press **Build risk map**. The section shows the map, its distribution, coverage counts, the
   formula, and offers the recipe as YAML. Weighted mode also shows the layer correlation matrix
   and scatter plots.

The weighted-mode formula is shown in pipeline order, for example:

```
0.60 * minmax(-AUC(CRSI; rolling 24 months) -> max) + 0.40 * minmax(-HAND)
```

Stratified mode shows one formula per class. Its YAML recipe records the classification source
and date, season definition if used, and each class's selected layers and settings.

## Correlation between layers

In weighted mode, once two or more layers are built, the section reports Pearson `r` for every
pair on pixels that are finite in every layer, plus a scatter matrix of those same pixels. A pair with
`|r| >= 0.7` is flagged: strongly correlated layers carry little independent signal, so their
weights double-count the same information. Correlation uses the reduced, inverted and scaled
layers actually combined; min-max scaling does not change `r`, and inversion only flips its
sign. Scatter points are a capped random sample when there are many pixels; the correlation
uses the same sample. A constant layer has no defined correlation: the matrix shows `n/a`
for its pairs, the section names it, and the scatter still shows the shared pixels. Choosing a
class source colours each scatter point by its class at the browser date, with one legend entry
per class; unclassified pixels are grey. With more than two layers the scatter matrix uses the
same per-point colours and the same legend, so the classes stay readable in the matrix view.

## Recipe

For the example below, CRSI is monthly from 2016-01-01 to 2025-12-01; HAND has no acquisition
date published. The recipe records each layer's statistic, window, summary, inversion, scaling
and weight:

```yaml
combine: weighted_sum
weights_normalized: true
layers:
  - product: data/derived/s2_l2a_monthly
    variable: CRSI
    statistic: integral
    window: date_range
    summary: value
    start: '2019-01-01'
    end: '2020-12-01'
    invert: true
    scaling: minmax
    weight: 0.6
  - product: data/derived/deltadtm
    variable: HAND
    statistic: value
    window: static
    summary: value
    invert: true
    scaling: minmax
    weight: 0.4
```

The recipe is descriptive, not yet executable from the command line. Saving the output raster
and turning the recipe into a CLI job are deliberate later steps.

## Limits

- No hard layer limit in the browser; each added layer costs one reduce pass when the map is
  built.
- No calibration against samples, no regression, no uncertainty layer.
- Strict coverage: a pixel must be valid in every layer.
- Weights are assumptions, not fitted coefficients. Changing them changes the map; the recipe
  records what was used so a result can be explained later.
- The CHIRPS-derived wet/dry split is a rainfall-climatology convenience, not a calibrated
  hydrological season model. Review the detected months before interpreting seasonal features.
- `browser_date` makes the chosen slice time-aware, but it does not make the weighted index
  calibrated. A monthly proxy frequency is a fraction of rule detections, not a probability of
  measured soil salinity.
