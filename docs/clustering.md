# K-means clustering of raster features

`soberana_toolkit.ml.clustering` powers the browser's in-memory K-means analysis. It clusters one
selected date, returns a cluster map and summary statistics, and writes no files. The date is
selected in the consuming project's browser; cluster IDs have no fixed meaning across dates or
runs.

## Feature preparation and objective

Choose at least two spatial rasters. Every input must use the same coordinate names, grid, and
selected date. Temporal variables require one selected timestamp; static rasters need none.
Pixels with any non-finite value are excluded.

For each feature `j`, the implementation calculates 1st and 99th percentiles over all complete
pixels and clips values to that range. A `RobustScaler` is fitted on a reproducible sample; it
centres by the sample median and scales by the interquartile range. K-means then minimizes:

```text
J = sum(k=1..K) sum(i assigned to k) ||z_i - mu_k||^2
```

where `z_i` is a scaled pixel vector and `mu_k` the cluster centroid. The default fit sample is
50,000 pixels; all complete pixels receive a predicted cluster in chunks. The random seed defaults
to 42. This is a descriptive partition of selected variables, not a land-cover classifier.

## Choosing and reading clusters

`raster_elbow_curve()` reports inertia (the objective above) for candidate `K=2..max_clusters`,
fitted on a sample of up to 10,000 complete pixels. A bend in the curve is a heuristic; it is not
a significance test or proof of a natural number of classes.

The result includes:

- cluster labels for all valid pixels (`-1` outside the valid mask);
- counts and shares;
- original-scale median of each selected feature within each cluster;
- per-feature between-cluster separation percentage, computed from cluster-mean displacement in
  the scaled fit sample and normalized to sum to 100%.

That separation score is descriptive, not causal importance. K-means is sensitive to feature
selection, scaling, sample, and `K`. Compare medians and maps before attaching semantic names.

## Browser use

Install the `serve` extra and run the Streamlit browser from the consuming project root. Select a
date, at least two variables, and `K` under **K-means clusters**. The browser reports the map,
counts, medians, separation scores, and the elbow heuristic. It does not save cluster rasters or
recipes.

See [Browsing derived products](../README.md#browsing-derived-products) and
[Running in projects](using-in-projects.md#verify-and-inspect).
