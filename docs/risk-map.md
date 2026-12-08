# Risk maps from weighted raster layers

The browser's **Risk map · weighted layers** section combines two raster layers into one
index. It is meant for exploratory overlays such as a salinity-risk sketch: a vegetation
index reduced over a multi-year window, HAND, rainfall, or any other product in
`data/derived`.

The result is a **heuristic index**, not a calibrated prediction. Weighted overlays express a
hypothesis about which layers matter and in which direction. Turning the index into an actual
salinity estimate needs field samples and a fitted model, which this section does not do.

## Pipeline

Each layer goes through the same steps:

1. **Reduce over the window** - one map per layer (skipped for static rasters).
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
| `max` | Maximum over the selected window |
| `median` | Median over the selected window |
| `mean` | Mean over the selected window |
| `min` | Minimum over the selected window |
| `max_annual_mean` | Mean per calendar year, then maximum across years |

`max_annual_mean` follows the multi-year CRSI method of Scudiero et al. (2015): annual means
first, then the maximum across years. Using `max` on raw monthly values is not the same thing
and mixes within-year and between-year variation.

CRSI is negatively related to soil salinity (Scudiero et al. 2015, r about -0.75), so a salinity
risk layer should invert it: higher CRSI means healthier canopy and lower risk.

## Browser use

1. Open **Risk map · weighted layers** and expand **Build a risk map**.
2. Pick the window start and end. The browser's timeline provides the options; static layers
   ignore the window. For example, a CRSI window of 2019-01-01 to 2020-12-01 reproduces a
   two-year maximum-of-annual-means layer.
3. For each of the two layers choose:
   - product and variable
   - reducer (temporal variables only)
   - whether lower values mean higher risk
   - scaling
   - weight
4. Optionally restrict the result to one class. Choose a class source and class; pixels outside
   that class become blank. Available sources follow the class variables selected in the
   sidebar, so a selected `geosenegal_occsol` map can provide its land-cover classes. Binary
   masks such as channel/not-channel and valid/invalid are not offered as class sources. The
   class map is read at the date selected in the sidebar.
5. Press **Build risk map**. The section shows the map, its distribution, coverage counts and
   the formula, and offers the recipe as YAML.

The formula is shown in pipeline order, for example:

```
0.60 * minmax(-max_annual_mean(CRSI)) + 0.40 * minmax(-HAND)
```

## Recipe

The recipe records the exact window, layer sources, reducers, inversion, scaling and weights:

```yaml
window:
  start: '2019-01-01'
  end: '2020-12-01'
combine: weighted_sum
weights_normalized: true
layers:
  - product: data/derived/s2_l2a_monthly
    variable: CRSI
    reducer: max_annual_mean
    invert: true
    scaling: minmax
    weight: 0.6
  - product: data/derived/deltadtm
    variable: HAND
    reducer: static
    invert: true
    scaling: minmax
    weight: 0.4
class_mask: Forêt (forest)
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
