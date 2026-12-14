import numpy as np
import pytest
import rioxarray  # noqa: F401
import xarray as xr

from soberana_toolkit.serve.risk import (
    aggregate_time,
    align_to,
    common_samples,
    invert_values,
    pairwise_correlations,
    reduce_time,
    same_grid,
    scale_values,
    weighted_sum,
)

X = 500015 + np.arange(4) * 30.0
Y = 999985 - np.arange(3) * 30.0


def _raster(values, times=None, crs="EPSG:32628", x=None, y=None):
    values = np.asarray(values)
    if x is None:
        x = X[: values.shape[-1]]
    if y is None:
        y = Y[: values.shape[-2]]
    if times is None:
        data = xr.DataArray(
            values,
            dims=("y", "x"),
            coords={"y": np.asarray(y), "x": np.asarray(x)},
        )
    else:
        data = xr.DataArray(
            values,
            dims=("t", "y", "x"),
            coords={"t": times, "y": np.asarray(y), "x": np.asarray(x)},
        )
    return data.rio.write_crs(crs)


def test_maximum_uses_the_full_series():
    times = np.arange("2024-01-01", "2024-05-01", dtype="datetime64[M]")
    values = np.arange(4 * Y.size * X.size, dtype=float).reshape(4, Y.size, X.size)
    data = _raster(values, times=times)

    reduced = reduce_time(data, reducer="max")
    assert reduced.dims == ("y", "x")
    assert reduced.values[0, 0] == values[3, 0, 0]
    assert str(reduced.rio.crs) == "EPSG:32628"


def test_selected_date_returns_the_exact_time_slice():
    times = np.array(
        ["2024-01-01", "2024-02-01", "2024-03-01"], dtype="datetime64[ns]"
    )
    values = np.arange(3 * Y.size * X.size, dtype=float).reshape(3, Y.size, X.size)
    data = _raster(values, times=times)

    selected = reduce_time(
        data, reducer="selected_date", time_value="2024-02-01"
    )

    assert selected.dims == ("y", "x")
    np.testing.assert_array_equal(selected.values, values[1])
    assert str(selected.rio.crs) == "EPSG:32628"


def test_selected_date_requires_exactly_one_match():
    times = np.array(["2024-01-01", "2024-02-01"], dtype="datetime64[ns]")
    data = _raster(np.ones((2, Y.size, X.size)), times=times)

    with pytest.raises(ValueError, match="selected_date requires"):
        reduce_time(data, reducer="selected_date")
    with pytest.raises(ValueError, match="appears 0 times"):
        reduce_time(data, reducer="selected_date", time_value="2024-03-01")


def test_reduce_time_takes_the_maximum_of_annual_means():
    times = np.array(
        [
            "2019-01-01",
            "2019-06-01",
            "2020-01-01",
            "2020-06-01",
        ],
        dtype="datetime64[ns]",
    )
    values = np.array(
        [
            [[[1.0, 2.0], [3.0, 4.0]]],
            [[[3.0, 4.0], [1.0, 2.0]]],
            [[[5.0, 6.0], [7.0, 8.0]]],
            [[[5.0, 6.0], [7.0, 8.0]]],
        ]
    ).reshape(4, 2, 2)
    data = _raster(values, times=times)

    reduced = reduce_time(data, reducer="max_annual_mean")
    # 2019 means are [[2, 3], [2, 3]], 2020 means are [[5, 6], [7, 8]].
    np.testing.assert_allclose(reduced.values, [[5.0, 6.0], [7.0, 8.0]])


def test_reduce_time_takes_maximum_auc_over_rolling_two_year_windows():
    times = np.array([f"{year}-01-01" for year in range(2016, 2022)], dtype="datetime64[ns]")
    values = np.broadcast_to(
        np.arange(6, dtype=float)[:, None, None],
        (6, Y.size, X.size),
    )
    data = _raster(values, times=times)

    reduced = reduce_time(data, reducer="max_rolling_2year_integral")
    # The largest window is 2019-01-01 to 2021-01-01: 3.5*365 + 4.5*366.
    np.testing.assert_allclose(reduced.values, 2924.5)


def test_integral_uses_trapezoids_in_value_days_and_skips_nan_intervals():
    times = np.array(["2024-01-01", "2024-01-11", "2024-02-10"], dtype="datetime64[ns]")
    values = np.array([1.0, 3.0, 5.0])[:, None, None]
    data = _raster(values, times=times)

    integral = reduce_time(data, reducer="integral", start="2024-01-01", end="2024-02-10")
    assert integral.values[0, 0] == pytest.approx(140.0)

    values[1, 0, 0] = np.nan
    with_gap = _raster(values, times=times)
    skipped = reduce_time(with_gap, reducer="integral", start="2024-01-01", end="2024-02-10")
    assert np.isnan(skipped.values[0, 0])


def test_reduce_time_returns_static_rasters_unchanged():
    data = _raster(np.ones((Y.size, X.size)))
    assert reduce_time(data, reducer="static") is data


def test_integral_requires_a_window_with_two_periods():
    times = np.arange("2024-01-01", "2024-04-01", dtype="datetime64[M]")
    data = _raster(np.ones((3, Y.size, X.size)), times=times)
    with pytest.raises(ValueError, match="selected window"):
        reduce_time(data, start="2025-01-01", end="2025-12-01", reducer="integral")


def test_aggregate_full_series_composes_a_statistic():
    times = np.arange("2024-01-01", "2024-05-01", dtype="datetime64[M]")
    values = np.broadcast_to(
        np.arange(1, 5, dtype=float)[:, None, None], (4, Y.size, X.size)
    )
    data = _raster(values, times=times)

    mean = aggregate_time(data, statistic="mean", window="full")
    p25 = aggregate_time(data, statistic="p25", window="full")
    custom = aggregate_time(
        data, statistic="percentile", window="full", percentile=60
    )

    assert mean.values[0, 0] == pytest.approx(2.5)
    assert p25.values[0, 0] == pytest.approx(1.75)
    assert custom.values[0, 0] == pytest.approx(2.8)
    assert str(mean.rio.crs) == "EPSG:32628"


def test_aggregate_date_range_uses_inclusive_days():
    times = np.arange("2024-01-01", "2024-05-01", dtype="datetime64[M]")
    values = np.broadcast_to(
        np.arange(1, 5, dtype=float)[:, None, None], (4, Y.size, X.size)
    )
    data = _raster(values, times=times)

    reduced = aggregate_time(
        data,
        statistic="mean",
        window="date_range",
        start="2024-02-01",
        end="2024-03-31",
    )
    assert reduced.values[0, 0] == pytest.approx(2.5)


def test_aggregate_browser_date_returns_the_exact_slice():
    times = np.array(["2024-01-01", "2024-02-01"], dtype="datetime64[ns]")
    values = np.arange(2 * Y.size * X.size, dtype=float).reshape(2, Y.size, X.size)
    data = _raster(values, times=times)

    selected = aggregate_time(
        data, statistic="value", window="browser_date", time_value="2024-02-01"
    )
    np.testing.assert_array_equal(selected.values, values[1])
    with pytest.raises(ValueError, match="appears 0 times"):
        aggregate_time(
            data, statistic="value", window="browser_date", time_value="2024-03-01"
        )


def test_aggregate_rolling_window_then_maximum_and_latest():
    times = np.arange("2024-01-01", "2024-07-01", dtype="datetime64[M]")
    values = np.broadcast_to(
        np.array([0.0, 0.0, 9.0, 0.0, 0.0, 0.0])[:, None, None],
        (6, Y.size, X.size),
    )
    data = _raster(values, times=times)

    maximum = aggregate_time(
        data, statistic="mean", window="rolling", months=3, summary="max"
    )
    latest = aggregate_time(
        data, statistic="mean", window="rolling", months=3, summary="latest"
    )
    mean = aggregate_time(
        data, statistic="mean", window="rolling", months=3, summary="mean"
    )

    assert maximum.values[0, 0] == pytest.approx(3.0)
    assert latest.values[0, 0] == pytest.approx(0.0)
    assert mean.values[0, 0] == pytest.approx(1.5)


def test_aggregate_rolling_integral_then_maximum():
    times = np.array(
        ["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01"],
        dtype="datetime64[ns]",
    )
    values = np.ones((4, Y.size, X.size))
    data = _raster(values, times=times)

    reduced = aggregate_time(
        data, statistic="integral", window="rolling", months=2, summary="max"
    )
    # Feb window covers 31 days, Mar 29 (leap year), Apr 30.
    assert reduced.values[0, 0] == pytest.approx(31.0)


def test_aggregate_calendar_year_mean_then_maximum():
    times = np.array(
        ["2019-01-01", "2019-06-01", "2020-01-01", "2020-06-01"],
        dtype="datetime64[ns]",
    )
    values = np.array(
        [[[1.0], [2.0]], [[3.0], [4.0]], [[5.0], [6.0]], [[5.0], [6.0]]]
    )
    data = _raster(values, times=times)

    reduced = aggregate_time(
        data, statistic="mean", window="calendar_year", summary="max"
    )
    np.testing.assert_allclose(reduced.values, [[5.0], [6.0]])


def test_aggregate_rejects_inconsistent_window_and_summary():
    times = np.arange("2024-01-01", "2024-04-01", dtype="datetime64[M]")
    data = _raster(np.ones((3, Y.size, X.size)), times=times)

    with pytest.raises(ValueError, match="summary 'value'"):
        aggregate_time(data, statistic="mean", window="full", summary="max")
    with pytest.raises(ValueError, match="needs a summary"):
        aggregate_time(data, statistic="mean", window="rolling", months=2)
    with pytest.raises(ValueError, match="positive month count"):
        aggregate_time(
            data, statistic="mean", window="rolling", months=0, summary="max"
        )


def test_common_samples_and_pairwise_correlations():
    first = _raster(np.array([[1.0, 2.0], [3.0, 4.0]]))
    second = _raster(np.array([[2.0, 4.0], [6.0, 8.0]]))
    constant = _raster(np.full((2, 2), 5.0))

    sample = common_samples([first, second])
    assert sample.shape == (4, 2)
    correlations = pairwise_correlations([first, second, constant])
    assert correlations.shape == (3, 3)
    assert correlations[0, 1] == pytest.approx(1.0)
    assert np.isnan(correlations[0, 2])
    np.testing.assert_array_equal(np.diag(correlations), 1.0)



    data = _raster(np.array([[1.0, 2.0], [3.0, np.nan]]))
    scaled = scale_values(data, "minmax")
    np.testing.assert_allclose(scaled.values, [[0.0, 0.5], [1.0, np.nan]], equal_nan=True)


def test_scale_values_maps_a_constant_raster_to_zero():
    data = _raster(np.full((Y.size, X.size), 4.0))
    scaled = scale_values(data, "minmax")
    np.testing.assert_allclose(scaled.values, 0.0)


def test_invert_values_keeps_the_crs():
    data = _raster(np.array([[1.0, 2.0]]))
    inverted = invert_values(data)
    np.testing.assert_allclose(inverted.values, [[-1.0, -2.0]])
    assert str(inverted.rio.crs) == "EPSG:32628"


def test_align_to_puts_layers_on_the_reference_grid():
    reference = _raster(np.ones((Y.size, X.size)))
    shifted_x = X + 30.0
    data = _raster(np.full((Y.size, shifted_x.size), 2.0), x=shifted_x)

    aligned = align_to(reference, data, method="nearest")
    assert same_grid(reference, aligned)
    assert np.nanmax(aligned.values) == 2.0


def test_weighted_sum_weights_layers_and_requires_all_layers():
    first = _raster(np.array([[0.0, 1.0], [np.nan, 1.0]]))
    second = _raster(np.array([[1.0, 0.0], [1.0, 0.0]]))
    combined = weighted_sum([first, second], [0.75, 0.25], strict=True)
    np.testing.assert_allclose(combined.values, [[0.25, 0.75], [np.nan, 0.75]], equal_nan=True)


def test_weighted_sum_can_renormalize_partial_coverage():
    first = _raster(np.array([[0.0, np.nan]]))
    second = _raster(np.array([[1.0, 0.4]]))
    combined = weighted_sum([first, second], [0.5, 0.5], strict=False)
    np.testing.assert_allclose(combined.values, [[0.5, 0.4]], equal_nan=True)


def test_weighted_sum_rejects_mismatched_grids():
    first = _raster(np.zeros((Y.size, X.size)))
    second = _raster(np.zeros((Y.size, X.size)), crs="EPSG:32629")
    with pytest.raises(ValueError, match="same grid"):
        weighted_sum([first, second], [1.0, 1.0])
