import numpy as np
import xarray as xr

from soberana_toolkit.classification.features import WindowSpec, trailing_features


def _series(values, name="NDVI"):
    return xr.DataArray(
        np.asarray(values, dtype="float32").reshape(len(values), 1, 1),
        dims=("t", "y", "x"),
        coords={
            "t": np.datetime64("2020-01-01") + np.arange(len(values)).astype("timedelta64[D]"),
            "y": [10.0],
            "x": [20.0],
        },
        name=name,
    )


def test_trailing_features_use_only_the_window_ending_at_each_month():
    data = _series([1, 2, 3, 4, 5])

    result = trailing_features(
        data, WindowSpec(months=3, min_months=2, statistics=("mean", "min", "max"))
    )

    mean = result["NDVI_mean"].values[:, 0, 0]
    np.testing.assert_allclose(mean, [np.nan, 1.5, 2, 3, 4])
    np.testing.assert_allclose(result["NDVI_min"].values[:, 0, 0], [np.nan, 1, 1, 2, 3])
    np.testing.assert_allclose(result["NDVI_max"].values[:, 0, 0], [np.nan, 2, 3, 4, 5])


def test_trailing_features_require_minimum_observations():
    data = _series([np.nan, np.nan, 3, 4, 5])

    result = trailing_features(
        data, WindowSpec(months=3, min_months=2, statistics=("mean",))
    )

    mean = result["NDVI_mean"].values[:, 0, 0]
    assert np.isnan(mean[2])
    assert mean[3] == 3.5
    assert mean[4] == 4.0


def test_trailing_features_keep_coordinates_and_metadata():
    data = _series([1, 2, 3])

    result = trailing_features(data, WindowSpec(months=2, min_months=1, statistics=("median",)))

    np.testing.assert_array_equal(result["y"].values, [10.0])
    np.testing.assert_array_equal(result["x"].values, [20.0])
    assert result.attrs["window_months"] == 2
    assert result["NDVI_median"].attrs["statistic"] == "median"


def test_trailing_features_can_limit_output_months():
    data = _series([1, 2, 3, 4, 5])

    result = trailing_features(
        data,
        WindowSpec(months=3, min_months=1, statistics=("mean",)),
        months=data["t"].values[[3, 4]],
    )

    assert result.sizes["t"] == 2
    np.testing.assert_allclose(result["NDVI_mean"].values[:, 0, 0], [3, 4])


def test_trailing_features_use_partial_windows_at_the_start():
    data = _series([1, 2, 3, 4, 5])

    result = trailing_features(
        data,
        WindowSpec(months=3, min_months=2, statistics=("mean",)),
    )

    np.testing.assert_allclose(result["NDVI_mean"].values[:, 0, 0], [np.nan, 1.5, 2, 3, 4])


def test_window_spec_rejects_unknown_statistics():
    try:
        WindowSpec(months=3, min_months=1, statistics=("mean", "mode")).validate()
    except ValueError as error:
        assert "mode" in str(error)
    else:
        raise AssertionError("expected ValueError")
