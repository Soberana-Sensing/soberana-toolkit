# Reusable classification core

`soberana_toolkit.classification` provides building blocks for pixel-wise categorical
classification. It does not choose a project's labels, feature inputs, model lifecycle, validation
sample, or output schema. Those remain project decisions.

The current consumer example uses Géo Sénégal reference maps for 2015 and 2020, with Sentinel-1/2
features from 2016-01 through 2025-12. The 2015 map has no same-year composite and may be paired
with 2016 features only as a documented one-year mismatch. Its labels have no acquisition date
published.

## Taxonomy and label mapping

`Taxonomy` stores stable integer codes, English keys, French source labels, English labels, and
source-code mappings. Code `0` is nodata or unmapped and is excluded from fitting and comparison.
The current `TAXONOMY_V1` mapping is:

| Géo Sénégal source code | Canonical code | French (English) |
|---:|---:|---|
| 1 | 1 | Savane (savanna) |
| 3 | 2 | Culture pluviale (rain-fed cropland) |
| 6 | 3 | Vasière (mudflat) |
| 7 | 4 | Tanne (salt flat) |
| 4 | 5 | Cours d'eau (watercourse) |
| 8 | 6 | Localité (settlement) |
| 2, 5, 9, 10, 11, 12 | 0 | excluded |

`canonical_labels()` reads one categorical NetCDF variable and returns a canonical `y, x`
DataArray. `label_points()` flattens nonzero cells to `x`, `y`, code arrays and class counts.
Unknown or fractional source values map to 0; a missing source mapping raises an error.

```python
from soberana_toolkit.classification.labels import canonical_labels, label_points
from soberana_toolkit.classification.taxonomy import TAXONOMY_V1

labels = canonical_labels(
    "data/derived/geosenegal_occsol_2020/occsol.nc",
    variable="occsol",
    taxonomy=TAXONOMY_V1,
    source="geosenegal_occsol",
)
points = label_points(labels)
```

The path above is the project example for the 2020 reference year; substitute the consuming
project's dated label raster. The toolkit does not resample or align labels silently. Coordinates
must match the feature stack exactly when building a training table.

## Abdikerimova 2026 spectral proxy rules

`abdikerimova2026_spectral_classes()` applies the paper's deterministic three-class rules to
aligned NDVI, BSI, and NDMI arrays. The paper was published 2026-02-02 in *IEEE Access* (DOI
10.1109/ACCESS.2026.3659988). Its source labels were generated from Sentinel-2 summer composites
for 2020-2025; the rules are proxy classes, not measured soil EC/ECe.

| Class code | Conditions |
|---:|---|
| 1 NORMA | NDVI >= 0.30, BSI < 0, NDMI >= -0.05 |
| 2 SALINE | NDVI < 0.15, BSI > 0.20, NDMI < -0.10 |
| 3 SAND | NDVI < 0.15, 0 <= BSI <= 0.20, NDMI < 0 |
| 0 unknown/nodata | no rule matches, or any index is non-finite |

The paper describes SAND as "very low NDVI" but gives no separate numeric cutoff; the function
uses NDVI < 0.15, the low-NDVI boundary it states for the combined SALINE/SAND region. This is
an explicit operational interpretation. The rules are mutually exclusive through their BSI
ranges, but intentionally leave intermediate/ambiguous pixels unclassified.

```python
from soberana_toolkit.classification.spectral_rules import abdikerimova2026_spectral_classes

classes = abdikerimova2026_spectral_classes(ndvi, bsi, ndmi)
```

The returned `class` DataArray carries `1=NORMA;2=SALINE;3=SAND` as a legend, so a NetCDF
containing it can be offered as a categorical source by the toolkit browser. The function emits
hard rule labels only: it does not fit a model or return probabilities. A consumer may apply it
to monthly composites dated 2016-01 through 2025-12, but that is a monthly adaptation; the paper's
label-generation composites cover summers 2020-2025.

`trailing_class_frequency()` summarizes repeated class maps over a complete, causal monthly window.
By default code 0 is excluded from the denominator. Pass `valid_mask=` when code 0 means “valid
input, no class rule matched”; those months then count as non-membership rather than missing data.
It returns a recurrence fraction, not a probability.

## Causal trailing-window features

`trailing_features()` accepts a monthly `t, y, x` DataArray and returns one variable per statistic.
For a target month `t` and a window of `L` months it uses:

```text
W(t) = {t-L+1, ..., t}
```

The target month is included; later months are never read. At each pixel, statistics ignore NaNs,
but output is NaN when fewer than `min_months` values are finite. Supported summaries are:

```text
mean, median, IQR = Q3 - Q1, minimum, maximum
```

The start of a series uses a partial trailing window padded with NaNs. Select `months=` to compute
only target months while retaining the complete time series as input. Example for a 24-month
window with six observations required:

```python
from soberana_toolkit.classification.features import WindowSpec, trailing_features

features = trailing_features(
    ndvi,
    WindowSpec(months=24, min_months=6, statistics=("mean", "min", "max")),
)
```

## Training table and baseline estimator

`build_training_table()` stacks every mapped pixel and selected month into a row. The categorical
label repeats for each selected month; code 0 is dropped. It stores feature names, coordinates,
and month values with the matrix. `pixel_fraction` reproducibly samples labelled pixels before
their monthly rows are assembled; it does not sample months.

`new_classifier()` creates a scikit-learn `HistGradientBoostingClassifier`, defaulting to 200
iterations, learning rate 0.08, 31 maximum leaf nodes, L2 regularisation 1.0, balanced class
weights, and random state 42. These are starting settings, not tuned defaults for every project.

`spatial_folds()` bins projected coordinates into `block_m` square blocks, shuffles the block
identifiers, and assigns whole blocks to folds. Pixel-month rows from one spatial block stay in
one fold. `cross_validate_spatial()` trains one estimator per fold and returns out-of-fold
predictions, aggregate comparison metrics, fold accuracies, and fold assignments.

```python
from soberana_toolkit.classification.model import (
    build_training_table,
    cross_validate_spatial,
)

table = build_training_table(feature_stack, labels, pixel_fraction=0.5)
cv = cross_validate_spatial(table, block_m=1000, n_splits=5)
print(cv.comparison.accuracy, cv.comparison.macro_f1)
```

Spatial CV estimates transfer to held-out blocks within the sampled label map. It does not remove
polygon-level label dependence, establish temporal transfer, or replace independent
photo-interpreted/field validation.

## Comparison metrics

`compare_categorical(reference, predicted)` requires equal shapes. If both arguments are
xarray DataArrays, their coordinates must align exactly. Non-finite cells and codes in `ignore`
(default `(0,)`) are excluded. Rows of the confusion matrix are reference classes; columns are
predicted classes.

For class `i`:

```text
precision_i = TP_i / (TP_i + FP_i)
recall_i    = TP_i / (TP_i + FN_i)
F1_i        = 2 * precision_i * recall_i / (precision_i + recall_i)
IoU_i       = TP_i / (TP_i + FP_i + FN_i)
accuracy    = sum(diagonal(confusion)) / valid_cells
```

Cohen's kappa adjusts observed accuracy for expected agreement from class marginals. Macro F1 is
the unweighted mean of F1 over reference-present classes. A class absent from the reference does
not contribute to macro F1.

## Prediction and model artifacts

`prediction_matrix()` flattens a single month of a feature Dataset into one row per pixel, keeping
the data-variable order as the feature order. A project prediction script should verify that this
order matches the fitted model's metadata before calling `predict()` or `predict_proba()`.

`save_model()` and `load_model()` store/retrieve a joblib mapping containing both the estimator and
metadata. Record the model library version, feature names/order, taxonomy version, label years,
window, training parameters, and generation time. Only load trusted joblib files; deserialization
can execute code.

The estimator's `predict_proba()` is not calibrated by this module. A top class probability is a
ranking/confidence score until calibration has been fitted on held-out data and independently
checked.

## Comparison with the consuming project

For the Géo Sénégal reference years 2015 and 2020, the salinization-monitor keeps feature assembly,
year transfer scripts, raster writing, class probabilities, and run metadata in that project. The
toolkit owns the general label, feature, fitting, artifact, and metric helpers. See
[Running in projects](using-in-projects.md#classification-workflow) for the consumer-side pattern
and [Products and mathematics](products-and-mathematics.md) for formulas.
