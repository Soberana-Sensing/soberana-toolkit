import numpy as np
import pytest
import rioxarray  # noqa: F401
import xarray as xr

from soberana_toolkit.serve.risk import (
    aggregate_time,
    align_to,
    class_stratified_sum,
    common_samples,
    invert_values,
    pairwise_correlations,
    precipitation_seasons,
    reduce_time,
    same_grid,
    scale_values,
    seasonal_time_features,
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


def test_precipitation_seasons_finds_the_wettest_contiguous_months():
    times = np.arange("2016-01-01", "2026-01-01", dtype="datetime64[M]")
    monthly_totals = np.array([10.0] * 12)
    monthly_totals[[7, 8, 9, 10, 11, 0]] = 100.0
    values = np.broadcast_to(monthly_totals[times.astype("datetime64[M]").astype(int) % 12, None, None],
                             (times.size, 2, 2))
    precipitation = _raster(values, times=times)

    wet, dry = precipitation_seasons(precipitation, wet_month_count=6)

    assert wet == (8, 9, 10, 11, 12, 1)
    assert dry == (2, 3, 4, 5, 6, 7)


def test_seasonal_time_features_summarize_annual_medians_and_trends():
    times = np.arange("2016-01-01", "2026-01-01", dtype="datetime64[M]")
    year_values = times.astype("datetime64[Y]").astype(int) + 1970 - 2016
    month_values = times.astype("datetime64[M]").astype(int) % 12 + 1
    values = np.where(month_values[:, None, None] <= 6, year_values[:, None, None], 20.0)
    data = _raster(values.astype(float), times=times)

    features = seasonal_time_features(
        data,
        wet_months=(7, 8, 9, 10, 11, 12),
        dry_months=(1, 2, 3, 4, 5, 6),
        min_observations_per_year=3,
        min_years=3,
        exceedance_threshold=5.0,
    )

    assert features["dry_median"].values[0, 0] == pytest.approx(4.5)
    assert features["dry_iqr"].values[0, 0] == pytest.approx(4.5)
    assert features["dry_sen_slope_per_year"].values[0, 0] == pytest.approx(1.0)
    assert features["dry_valid_years"].values[0, 0] == 10
    assert features["dry_valid_observations"].values[0, 0] == 60
    assert features["dry_exceedance_fraction"].values[0, 0] == pytest.approx(0.5)
    assert features["wet_sen_slope_per_year"].values[0, 0] == pytest.approx(0.0)


def test_seasonal_time_features_mask_summaries_with_too_few_years():
    times = np.arange("2016-01-01", "2020-01-01", dtype="datetime64[M]")
    data = _raster(np.ones((times.size, 1, 1)), times=times)

    features = seasonal_time_features(
        data,
        wet_months=(7, 8, 9, 10, 11, 12),
        dry_months=(1, 2, 3, 4, 5, 6),
        min_years=5,
    )

    assert np.isnan(features["dry_median"].values[0, 0])
    assert features["dry_valid_years"].values[0, 0] == 4


def test_seasonal_features_group_months_by_season_year_across_new_year():
    times = np.arange("2016-01-01", "2019-01-01", dtype="datetime64[M]")
    years = times.astype("datetime64[Y]").astype(int) + 1970
    months = times.astype("datetime64[M]").astype(int) % 12 + 1
    season_years = years - (months < 11)
    values = np.where(
        np.isin(months, (11, 12, 1, 2, 3, 4)),
        season_years - 2016,
        5.0,
    )
    data = _raster(values[:, None, None].astype(float), times=times)

    features = seasonal_time_features(
        data,
        wet_months=(5, 6, 7, 8, 9, 10),
        dry_months=(11, 12, 1, 2, 3, 4),
        min_observations_per_year=6,
        min_years=2,
    )

    assert features["dry_valid_years"].values[0, 0] == 2
    assert features["dry_median"].values[0, 0] == pytest.approx(0.5)
    assert features["dry_sen_slope_per_year"].values[0, 0] == pytest.approx(1.0)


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


def test_class_stratified_sum_uses_class_specific_layers_and_scaling():
    codes = _raster(np.array([[0, 0, 1, 1]], dtype=float))
    first = _raster(np.array([[0.0, 10.0, 100.0, 200.0]]))
    second = _raster(np.array([[10.0, 20.0, 0.0, 10.0]]))

    result = class_stratified_sum(
        codes,
        {
            0: {
                "layers": [first],
                "weights": [1.0],
                "inversions": [False],
                "scalings": ["minmax"],
            },
            1: {
                "layers": [second],
                "weights": [1.0],
                "inversions": [True],
                "scalings": ["minmax"],
            },
        },
    )

    np.testing.assert_allclose(result.values, [[0.0, 1.0, 1.0, 0.0]])
