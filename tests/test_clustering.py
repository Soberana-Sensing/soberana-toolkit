import numpy as np
import pytest
import xarray as xr

from soberana_toolkit.ml.clustering import (
    cluster_raster_features,
    raster_elbow_curve,
)


def test_cluster_raster_features_masks_invalid_pixels_and_reports_cluster_summaries():
    coords = {"y": [2, 1], "x": [10, 20, 30, 40]}
    features = {
        "NDVI": xr.DataArray(
            [[0, 0, 10, 10], [0, 0, 10, np.nan]],
            dims=("y", "x"),
            coords=coords,
            name="NDVI",
        ),
        "NDMI": xr.DataArray(
            [[1, 1, 11, 11], [1, 1, 11, 11]],
            dims=("y", "x"),
            coords=coords,
            name="NDMI",
        ),
    }

    result = cluster_raster_features(
        features, 2, max_fit_samples=10, chunk_size=2
    )

    assert result.valid_pixels == 7
    assert result.fit_samples == 7
    assert result.labels[1, 3] == -1
    assert sum(result.counts.values()) == 7
    assert len(result.counts) == 2
    assert result.x.tolist() == [10, 20, 30, 40]
    assert result.y.tolist() == [2, 1]
    assert set(result.medians["NDVI"]) == set(result.counts)
    assert set(result.feature_separation) == {"NDVI", "NDMI"}
    assert sum(result.feature_separation.values()) == pytest.approx(100)


def test_cluster_raster_features_uses_the_selected_time_and_requires_aligned_grids():
    times = np.array(["2024-01-01", "2024-02-01"], dtype="datetime64[ns]")
    values = xr.DataArray(
        [[[0, 0, 10, 10]]],
        dims=("t", "y", "x"),
        coords={"t": [times[1]], "y": [1], "x": [1, 2, 3, 4]},
        name="NDVI",
    )
    second = xr.DataArray(
        [[[1, 1, 11, 11]]],
        dims=("t", "y", "x"),
        coords={"t": [times[1]], "y": [1], "x": [1, 2, 3, 4]},
        name="NDMI",
    )

    result = cluster_raster_features(
        {"NDVI": values, "NDMI": second}, 2, time_value=times[1]
    )

    assert result.labels.shape == (1, 4)
    with pytest.raises(ValueError, match="expected one slice"):
        cluster_raster_features(
            {"NDVI": values, "NDMI": second}, 2, time_value=times[0]
        )

    misaligned = second.assign_coords(x=[1, 2, 3, 5])
    with pytest.raises(ValueError, match="align"):
        cluster_raster_features(
            {"NDVI": values, "NDMI": misaligned}, 2, time_value=times[1]
        )


def test_raster_elbow_curve_reports_inertia_for_a_bounded_fit_sample():
    coords = {"y": [3, 2, 1], "x": [1, 2, 3, 4]}
    features = {
        "NDVI": xr.DataArray(
            [[0, 1, 10, 11], [0.2, 0.8, 10.2, 10.8], [1.2, 1.8, 12, 13]],
            dims=("y", "x"),
            coords=coords,
            name="NDVI",
        ),
        "NDMI": xr.DataArray(
            [[1, 2, 11, 12], [1.2, 1.8, 11.2, 11.8], [2.2, 2.8, 13, 14]],
            dims=("y", "x"),
            coords=coords,
            name="NDMI",
        ),
    }

    result = raster_elbow_curve(
        features, max_clusters=4, max_fit_samples=6
    )

    assert list(result.inertias) == [2, 3, 4]
    assert all(np.isfinite(value) for value in result.inertias.values())
    assert result.valid_pixels == 12
    assert result.fit_samples == 6


def test_raster_elbow_curve_stops_at_the_number_of_distinct_samples():
    coords = {"y": [2, 1], "x": [1, 2]}
    features = {
        "NDVI": xr.DataArray(
            [[0, 0], [10, 10]], dims=("y", "x"), coords=coords, name="NDVI"
        ),
        "NDMI": xr.DataArray(
            [[1, 1], [11, 11]], dims=("y", "x"), coords=coords, name="NDMI"
        ),
    }

    result = raster_elbow_curve(features, max_clusters=5)

    assert list(result.inertias) == [2]
