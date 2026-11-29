"""Pixel-wise clustering helpers for aligned raster features."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import xarray as xr
from sklearn.cluster import KMeans
from sklearn.preprocessing import RobustScaler

from soberana_toolkit.serve.catalog import spatial_coordinates

_TIME_DIMS = ("t", "time")


@dataclass(frozen=True)
class RasterClusterResult:
    labels: np.ndarray
    x: np.ndarray
    y: np.ndarray
    counts: dict[int, int]
    medians: dict[str, dict[int, float]]
    feature_separation: dict[str, float]
    valid_pixels: int
    fit_samples: int


@dataclass(frozen=True)
class ElbowResult:
    inertias: dict[int, float]
    valid_pixels: int
    fit_samples: int


@dataclass(frozen=True)
class _PreparedFeatures:
    arrays: list[np.ndarray]
    valid_indices: np.ndarray
    fit_indices: np.ndarray
    bounds: list[np.ndarray]
    fit_matrix: np.ndarray
    x: np.ndarray
    y: np.ndarray


def cluster_raster_features(
    features: Mapping[str, xr.DataArray],
    n_clusters: int,
    *,
    time_value: object | None = None,
    max_fit_samples: int = 50_000,
    chunk_size: int = 100_000,
    random_state: int = 42,
) -> RasterClusterResult:
    """Cluster aligned raster pixels; fit on a sample and predict all valid pixels."""
    if len(features) < 2:
        raise ValueError("select at least two raster variables for clustering")
    if n_clusters < 2:
        raise ValueError("n_clusters must be at least 2")
    if max_fit_samples < n_clusters:
        raise ValueError("max_fit_samples must be at least n_clusters")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")

    prepared = _prepare_features(
        features, time_value, max_fit_samples, random_state
    )
    if prepared.valid_indices.size < n_clusters:
        raise ValueError(
            f"only {prepared.valid_indices.size} pixels have finite values in every selected variable"
        )
    arrays = prepared.arrays
    valid_indices = prepared.valid_indices
    fit_indices = prepared.fit_indices
    bounds = prepared.bounds
    fit_matrix = prepared.fit_matrix

    scaler = RobustScaler().fit(fit_matrix)
    scaled_fit = np.asarray(scaler.transform(fit_matrix), dtype=np.float64)
    model = KMeans(
        n_clusters=n_clusters,
        init="random",
        n_init="auto",
        random_state=random_state,
    )
    model.fit(scaled_fit)
    feature_separation = _feature_separation(
        scaled_fit,
        np.asarray(model.predict(scaled_fit), dtype=np.int32),
        list(features),
    )

    flat_labels = np.full(arrays[0].size, -1, dtype=np.int32)
    for start in range(0, valid_indices.size, chunk_size):
        indices = valid_indices[start : start + chunk_size]
        batch = _feature_matrix(arrays, indices, bounds)
        flat_labels[indices] = model.predict(scaler.transform(batch))

    cluster_ids = np.unique(flat_labels[valid_indices])
    counts: dict[int, int] = {}
    medians: dict[str, dict[int, float]] = {
        name: {} for name in features
    }
    for cluster_id in cluster_ids:
        label = int(cluster_id)
        cluster_indices = valid_indices[flat_labels[valid_indices] == label]
        counts[label] = int(cluster_indices.size)
        for name, array in zip(features, arrays, strict=True):
            medians[name][label] = float(np.median(array.ravel()[cluster_indices]))

    return RasterClusterResult(
        labels=flat_labels.reshape(arrays[0].shape),
        x=prepared.x,
        y=prepared.y,
        counts=counts,
        medians=medians,
        feature_separation=feature_separation,
        valid_pixels=int(valid_indices.size),
        fit_samples=int(fit_indices.size),
    )


def raster_elbow_curve(
    features: Mapping[str, xr.DataArray],
    max_clusters: int = 10,
    *,
    time_value: object | None = None,
    max_fit_samples: int = 10_000,
    random_state: int = 42,
) -> ElbowResult:
    """Calculate within-cluster inertia for k values from 2 through max_clusters."""
    if max_clusters < 2:
        raise ValueError("max_clusters must be at least 2")
    prepared = _prepare_features(
        features, time_value, max_fit_samples, random_state
    )
    scaler = RobustScaler().fit(prepared.fit_matrix)
    scaled_fit = scaler.transform(prepared.fit_matrix)
    distinct_samples = np.unique(scaled_fit, axis=0).shape[0]
    highest_k = min(max_clusters, prepared.fit_indices.size, distinct_samples)
    if highest_k < 2:
        raise ValueError("at least two distinct finite pixels are required for an elbow curve")

    inertias = {}
    for n_clusters in range(2, highest_k + 1):
        model = KMeans(
            n_clusters=n_clusters,
            init="random",
            n_init="auto",
            random_state=random_state,
        )
        model.fit(scaled_fit)
        if model.inertia_ is None:
            raise RuntimeError("K-means did not produce an inertia score")
        inertias[n_clusters] = float(model.inertia_)

    return ElbowResult(
        inertias=inertias,
        valid_pixels=int(prepared.valid_indices.size),
        fit_samples=int(prepared.fit_indices.size),
    )


def _prepare_features(
    features: Mapping[str, xr.DataArray],
    time_value: object | None,
    max_fit_samples: int,
    random_state: int,
) -> _PreparedFeatures:
    if len(features) < 2:
        raise ValueError("select at least two raster variables for clustering")
    if max_fit_samples < 2:
        raise ValueError("max_fit_samples must be at least 2")

    slices = [_spatial_slice(data, time_value) for data in features.values()]
    axes = spatial_coordinates(slices[0])
    if axes is None:
        raise ValueError("raster features need one-dimensional x/y coordinates")
    if any(spatial_coordinates(data) != axes for data in slices[1:]):
        raise ValueError("all raster features must use the same x/y coordinate names")
    aligned = xr.align(*slices, join="exact", copy=False)
    x_name, y_name = axes
    aligned = [data.transpose(y_name, x_name) for data in aligned]
    arrays = [np.asarray(data.values, dtype=np.float64) for data in aligned]
    if any(array.shape != arrays[0].shape for array in arrays[1:]):
        raise ValueError("all raster features must have the same spatial shape")

    valid = np.logical_and.reduce([np.isfinite(array) for array in arrays])
    valid_indices = np.flatnonzero(valid)
    if valid_indices.size < 2:
        raise ValueError(
            f"only {valid_indices.size} pixels have finite values in every selected variable"
        )

    bounds = [
        np.percentile(array[valid], (1, 99))
        for array in arrays
    ]
    fit_indices = valid_indices
    if fit_indices.size > max_fit_samples:
        fit_indices = np.random.default_rng(random_state).choice(
            fit_indices, size=max_fit_samples, replace=False
        )

    fit_matrix = _feature_matrix(arrays, fit_indices, bounds)
    return _PreparedFeatures(
        arrays=arrays,
        valid_indices=valid_indices,
        fit_indices=fit_indices,
        bounds=bounds,
        fit_matrix=fit_matrix,
        x=np.asarray(aligned[0][x_name].values),
        y=np.asarray(aligned[0][y_name].values),
    )


def _spatial_slice(data: xr.DataArray, time_value: object | None) -> xr.DataArray:
    time_dim = next((name for name in _TIME_DIMS if name in data.dims), None)
    if time_dim is not None:
        if time_value is None:
            raise ValueError(
                f"{data.name}: select a temporal variable and date before clustering"
            )
        matches = np.flatnonzero(data[time_dim].values == time_value)
        if matches.size != 1:
            raise ValueError(
                f"{data.name}: expected one slice at {time_value}, found {matches.size}"
            )
        data = data.isel({time_dim: int(matches[0])}, drop=True)

    axes = spatial_coordinates(data)
    if axes is None:
        raise ValueError(f"{data.name}: raster needs one-dimensional x/y coordinates")
    for dim in data.dims:
        if dim not in axes:
            if data.sizes[dim] != 1:
                raise ValueError(f"{data.name}: unsupported non-spatial dimension {dim!r}")
            data = data.isel({dim: 0}, drop=True)
    x_name, y_name = axes
    return data.transpose(y_name, x_name)


def _feature_matrix(
    arrays: list[np.ndarray],
    indices: np.ndarray,
    bounds: list[np.ndarray],
) -> np.ndarray:
    return np.column_stack(
        [
            np.clip(array.ravel()[indices], lower, upper)
            for array, (lower, upper) in zip(arrays, bounds, strict=True)
        ]
    )


def _feature_separation(
    scaled_features: np.ndarray,
    labels: np.ndarray,
    feature_names: list[str],
) -> dict[str, float]:
    overall_mean = scaled_features.mean(axis=0)
    between_cluster = np.zeros(scaled_features.shape[1])
    for cluster_id in np.unique(labels):
        cluster_features = scaled_features[labels == cluster_id]
        center = cluster_features.mean(axis=0)
        between_cluster += cluster_features.shape[0] * np.square(center - overall_mean)

    total = between_cluster.sum()
    if total > 0:
        between_cluster = 100 * between_cluster / total
    return {
        name: float(score)
        for name, score in zip(feature_names, between_cluster, strict=True)
    }
