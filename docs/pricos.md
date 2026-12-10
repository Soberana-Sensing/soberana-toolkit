# PRICOS paddy-rice index

`python -m soberana_toolkit.rice.prico config/prico/<site>_<year>.yaml` computes an annual
continuous PRICOS score and thresholded paddy mask from Sentinel-2 NDVI/MNDWI and Sentinel-1 VH.
The worked config is for Huachuan in the 2019 growing season; its date window is
2019-01-01 to 2019-12-31. The transplanting and peak day-of-year windows must be changed to match
the consuming site's crop calendar.

This follows Lou et al. (2025), *Remote Sensing* 17(4):692, and the FAO UN Handbook, chapter 15
(read 2026-12-02). It is a rule-based index, not a trained rice classifier.

## Input preparation

- NDVI and MNDWI are bounded to [-1, 1], smoothed with a third-order harmonic fit, then evaluated
  for all 365 days. The fit uses an intercept plus three sine/cosine harmonic pairs:

  ```text
  y(d) = a0 + sum(k=1..3)[ak cos(2 pi k d / 365.25) + bk sin(2 pi k d / 365.25)]
  ```

- Harmonic coefficients are solved by least squares over finite observations. If a pixel has fewer
  finite observations than model coefficients, its fitted series is NaN.
- VH is used at observed dates without harmonic smoothing. It is expected in dB.
- NDVI, MNDWI and VH must share spatial dimensions and a dated time coordinate. Inputs are loaded
  explicitly from the configured paths; the CLI does not search the consuming project's data tree.

## Seasonal extrema

For configured transplanting window `T` and peak window `P`, inclusive day-of-year ranges:

```text
p1 = min(smoothed NDVI in T)
p2 = max(smoothed NDVI in P)
p3 = max(smoothed MNDWI in T)
p4 = min(observed VH in T), at day d4
p5 = max(observed VH in P), at day d5
```

An interpolated optical extreme is retained only if that window contains at least one original
finite source observation. NDVI and MNDWI fitted values outside [-1, 1] are masked and counted in
the output diagnostics.

## Component scores

```text
f_a = 1 - p1^2
f_b = 1 - (1 - p2)^2, if p2 > 0; otherwise 0
f_c = 1, if p3 >= 0; otherwise 1 + p3

h = p5 - p4
l = d5 - d4
alpha = atan(30 h / l), when l > 0
f_h = 2 alpha / pi

PRICOS = clip(f_a * f_b * f_c * f_h, 0, 1)
paddy  = 1 when PRICOS >= threshold, else 0
```

If `l <= 0`, `f_h` and the final index are undefined (NaN). The optical inputs are bounded
indices; the VH contrast and time between its extrema contribute the radar seasonal-shape term.
The constant 30 and score equations follow the cited PRICOS implementation; do not change them
without recording a method change.

## Outputs

The annual NetCDF has one time step per configured season, labelled January 1 of that year. It
contains:

- `prico`: continuous score in [0, 1] when defined;
- `paddy`: thresholded 0/1 mask, NaN where the score is undefined;
- `p1`–`p5`, `p4_doy`, `p5_doy`: seasonal extrema and timing diagnostics;
- `f_a`, `f_b`, `f_c`, `f_h`: component scores;
- per-season counts of masked out-of-range optical fits, missing NDVI/MNDWI rows, and clipped
  index values.

With a configured timeline, a period belongs to the season containing its midpoint, so a weekly
step crossing New Year's Day is assigned once. Every required timeline start must exist in the
NDVI input. Without a timeline, steps are selected by their timestamp year; this is appropriate
for monthly inputs but can omit a boundary week.

## Interpretation limits

`threshold` and the day-of-year windows are crop-calendar parameters, not universal constants.
The example's 2019 Huachuan windows are placeholders for a single-season paddy system. Validate the
continuous index and threshold against independent rice labels for the consuming site's season
before interpreting `paddy` as a map of observed rice.

Reproduce the example from the consuming project root with the 2019 input window:

```sh
python -m soberana_toolkit.rice.prico config/prico/huachuan_2019.yaml
```

See [Running in projects](using-in-projects.md#pricos) and the original citation above.
