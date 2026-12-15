import numpy as np
import pytest
import rioxarray  # noqa: F401
import xarray as xr

from soberana_toolkit.classification.features import (
    WindowSpec,
    build_feature_stack,
    months_in_year,
    trailing_features,
)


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

    result = trailing_features(data, WindowSpec(months=3, min_months=2, statistics=("mean",)))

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


def test_build_feature_stack_loads_temporal_and_static_products(tmp_path):
    times = np.arange("2020-01", "2020-07", dtype="datetime64[M]")
    temporal = xr.DataArray(
        np.arange(12, dtype="float32").reshape(6, 1, 2),
        dims=("t", "y", "x"),
        coords={"t": times, "y": [10.0], "x": [20.0, 50.0]},
        name="varA",
    ).rio.write_crs("EPSG:32628")
    product_dir = tmp_path / "p1"
    product_dir.mkdir()
    temporal.to_dataset().to_netcdf(product_dir / "varA.nc")

    static = xr.DataArray(
        np.array([[7.0, 8.0]], dtype="float32"),
        dims=("y", "x"),
        coords={"y": [10.0], "x": [20.0, 50.0]},
        name="staticvar",
    ).rio.write_crs("EPSG:32628")
    static_dir = tmp_path / "p2"
    static_dir.mkdir()
    static.to_dataset().to_netcdf(static_dir / "staticvar.nc")

    config = {
        "window_months": 3,
        "min_window_months": 2,
        "statistics": ["mean", "max"],
        "temporal": [{"product": "p1", "variable": "varA"}],
        "static": ["p2/staticvar"],
    }
    stack = build_feature_stack(config, tmp_path, months=times[-2:])

    assert set(stack.data_vars) == {"varA_mean", "varA_max", "p2_staticvar"}
    assert stack.sizes["t"] == 2
    np.testing.assert_allclose(stack["p2_staticvar"].values[:, 0], [[7.0, 8.0]] * 2)
    assert stack.attrs["window_months"] == 3


def test_build_feature_stack_rejects_static_coordinate_mismatch(tmp_path):
    times = np.arange("2020-01", "2020-07", dtype="datetime64[M]")
    temporal = xr.DataArray(
        np.ones((6, 1, 1), dtype="float32"),
        dims=("t", "y", "x"),
        coords={"t": times, "y": [10.0], "x": [20.0]},
        name="varA",
    ).rio.write_crs("EPSG:32628")
    (tmp_path / "p1").mkdir()
    temporal.to_dataset().to_netcdf(tmp_path / "p1" / "varA.nc")
    static = xr.DataArray(
        np.array([[7.0]], dtype="float32"),
        dims=("y", "x"),
        coords={"y": [10.0], "x": [99.0]},
        name="staticvar",
    ).rio.write_crs("EPSG:32628")
    (tmp_path / "p2").mkdir()
    static.to_dataset().to_netcdf(tmp_path / "p2" / "staticvar.nc")

    config = {
        "window_months": 3,
        "min_window_months": 2,
        "statistics": ["mean"],
        "temporal": [{"product": "p1", "variable": "varA"}],
        "static": ["p2/staticvar"],
    }
    with pytest.raises(ValueError, match="coordinates do not match"):
        build_feature_stack(config, tmp_path, months=times[-1:])


def test_months_in_year_spans_january_to_december():
    months = months_in_year(2020)
    assert str(months[0]) == "2020-01-01"
    assert str(months[-1]) == "2020-12-01"
    assert months.size == 12


def test_window_spec_rejects_unknown_statistics():
    try:
        WindowSpec(months=3, min_months=1, statistics=("mean", "mode")).validate()
    except ValueError as error:
        assert "mode" in str(error)
    else:
        raise AssertionError("expected ValueError")
