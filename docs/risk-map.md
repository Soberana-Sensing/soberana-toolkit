# Risk maps from weighted raster layers

The browser's **Risk map · weighted layers** section combines two raster layers into one
index. It is meant for exploratory overlays such as a salinity-risk sketch: a vegetation
index reduced over a multi-year window, HAND, rainfall, or any other product in
`data/derived`.

The result is a **heuristic index**, not a calibrated prediction. Weighted overlays express a
hypothesis about which layers matter and in which direction. Turning the index into an actual
salinity estimate needs field samples and a fitted model, which this section does not do.

## Pipeline

Each layer goes through these steps:

1. **Aggregate over time** - by default, reducers use the complete available series. The
   date window is shown only when a layer uses the integral reducer. Static rasters skip this
   step.
2. **Invert** - optional negation, for layers where low values mean high risk.
3. **Scale** - min-max stretch to [0, 1], or leave the values as they are.
4. **Weight and average** - weights are normalized to sum to one.

Layers must share a grid. The first layer supplies the output grid; the second is resampled
onto it with bilinear interpolation (nearest for a class mask). Pixels need a finite value in
both layers to receive a risk value, so the output is the intersection of valid coverage.

Inversion happens **before** scaling, so `minmax(-HAND)` is the same as `1 - minmax(HAND)`, but
the rule also works for unscaled values.

## Time reducers

| Reducer | Meaning |
| --- | --- |
| `max` | Maximum over the full available series |
| `median` | Median over the full available series |
| `mean` | Mean over the full available series |
| `min` | Minimum over the full available series |
| `max_annual_mean` | Mean per calendar year, then maximum across all years |
| `max_rolling_2year_integral` | Trapezoidal AUC for each rolling two-calendar-year window, then maximum AUC |
| `integral` | Trapezoidal area under the curve over a selected date window, in index-days |
| `selected_date` | Exact slice at the date selected in the browser sidebar |

`max_rolling_2year_integral` advances the window by one calendar year: for example,
2016-01-01 to 2018-01-01, then 2017-01-01 to 2019-01-01. It computes a trapezoidal integral
inside every fully covered window and returns the largest integral at each pixel. This is a
maximum accumulated signal, not a maximum mean or a maximum single observation. Windows need
observations covering both Jan 1 boundaries; gaps whose adjacent observations are finite are
integrated using their actual elapsed days.

`integral` uses actual elapsed days between observations. An interval is included only when
both endpoint values are finite; gaps are not bridged. At least two observations must fall inside
the selected inclusive date window. Its units are source-value × days (for a unitless index,
index-days), so results depend on the duration of the chosen window.

`max_annual_mean` follows the multi-year CRSI method of Scudiero et al. (2015): annual means
first, then the maximum across years. It uses the full available time series. The date window
does not truncate this or the other non-integral reducers.

`selected_date` selects one exact timestamp from the global browser date. Use it with a
precomputed trailing-window layer (for example, a 24-month proxy frequency ending at each month)
to build a map that changes with the sidebar date. If a layer has no exact slice at the selected
timestamp, the builder reports an error instead of choosing a nearby date.

CRSI is negatively related to soil salinity (Scudiero et al. 2015, r about -0.75), so a salinity
risk layer should invert it: higher CRSI means healthier canopy and lower risk.

## Browser use

1. Open **Risk map · weighted layers** and expand **Build a risk map**.
2. For each of the two layers choose:
   - product and variable
   - aggregation (temporal variables only), including **Selected date** for the sidebar date
   - whether lower values mean higher risk
   - scaling
   - weight
3. If any layer uses `integral`, choose the AUC window start and end. Other reducers use the full
   available series, except `selected_date`, which uses the sidebar date. For example, use
   `selected_date` on a trailing 24-month salinity-frequency layer and combine it with static HAND
   to inspect how current proxy persistence intersects terrain susceptibility.
4. Optionally restrict the result to one class. Choose a class source and class; pixels outside
   that class become blank. Available sources follow the class variables selected in the
   sidebar, so a selected `geosenegal_occsol` map can provide its land-cover classes. Binary
   masks such as channel/not-channel and valid/invalid are not offered as class sources. The
   class map is read at the date selected in the sidebar.
5. Press **Build risk map**. The section shows the map, its distribution, coverage counts and
   the formula, and offers the recipe as YAML.

The formula is shown in pipeline order, for example:

```
0.60 * minmax(-max_rolling_2year_integral(CRSI; full series)) + 0.40 * minmax(-HAND)
```

## Recipe

For the example below, CRSI is monthly from 2016-01-01 to 2025-12-01; HAND has no acquisition
date published. The recipe records layer sources, aggregation, inversion, scaling and weights.
It includes a window only when at least one layer uses an integral:

```yaml
window:
  start: '2019-01-01'
  end: '2020-12-01'
combine: weighted_sum
weights_normalized: true
layers:
  - product: data/derived/s2_l2a_monthly
    variable: CRSI
    reducer: integral
    invert: true
    scaling: minmax
    weight: 0.6
  - product: data/derived/deltadtm
    variable: HAND
    reducer: static
    invert: true
    scaling: minmax
    weight: 0.4
```

The recipe is descriptive, not yet executable from the command line. Saving the output raster
and turning the recipe into a CLI job are deliberate later steps.

## Limits

- Two layers in the browser. The composition helpers in
  `soberana_toolkit.serve.risk` already accept more.
- No calibration against samples, no regression, no uncertainty layer.
- Strict coverage: a pixel must be valid in every layer.
- Class masks use the class map at the global sidebar date, not a class map integrated over the
  risk window.
- Weights are assumptions, not fitted coefficients. Changing them changes the map; the recipe
  records what was used so a result can be explained later.
- `selected_date` makes the chosen slice time-aware, but it does not make the weighted index
  calibrated. A monthly proxy frequency is a fraction of rule detections, not a probability of
  measured soil salinity.
