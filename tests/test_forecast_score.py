import numpy as np
import pytest
import rioxarray  # noqa: F401
import xarray as xr

from soberana_toolkit.forecast.climatology import (
    climatology_anomalies,
    comparison_metrics,
    precipitation_seasons,
    same_month_climatology,
    seasonal_risk_features,
)
from soberana_toolkit.forecast.score import fixed_bounds, weighted_index_score

DIRECTIONS = {"CRSI": -1, "SI3": 1, "BSI": 1, "NDMI": -1}


def _array(values, name, times=None):
    values = np.asarray(values, dtype=float)
    if times is None:
        times = np.array(["2024-01-01"], dtype="datetime64[ns]")
        values = values.reshape(1, 1, -1)
        coords = {"t": times, "y": [0.0], "x": [0.0, 30.0]}
    else:
        values = values.reshape(-1, 1, 1)
        coords = {"t": times, "y": [0.0], "x": [0.0]}
    return xr.DataArray(values, dims=("t", "y", "x"), coords=coords, name=name).rio.write_crs(
        "EPSG:32628"
    )


def _monthly_series(values):
    values = np.asarray(values, dtype=float)
    start = np.datetime64("2016-01", "M")
    times = start + np.arange(values.size).astype("timedelta64[M]")
    return xr.DataArray(
        values.reshape(-1, 1, 1),
        dims=("t", "y", "x"),
        coords={"t": times, "y": [0.0], "x": [0.0]},
        name="value",
    ).rio.write_crs("EPSG:32628")


def test_fixed_bounds_use_series_percentiles():
    arrays = {"CRSI": _array([0.0, 10.0], "CRSI"), "SI3": _array([20.0, 30.0], "SI3")}

    bounds = fixed_bounds(arrays, lower_percentile=0.0, upper_percentile=100.0)

    assert bounds == {"CRSI": (0.0, 10.0), "SI3": (20.0, 30.0)}


def test_weighted_index_score_direction_clipping_and_missing():
    arrays = {
        "CRSI": _array([0.0, 1.0], "CRSI"),
        "SI3": _array([1.0, 0.0], "SI3"),
        "BSI": _array([1.0, 0.0], "BSI"),
        "NDMI": _array([0.0, 1.0], "NDMI"),
    }
    bounds = {name: (0.0, 1.0) for name in arrays}

    score = weighted_index_score(arrays, DIRECTIONS, bounds)
    np.testing.assert_allclose(score.values[0, 0], [1.0, 0.0])

    arrays["BSI"] = _array([np.nan, 0.0], "BSI")
    score = weighted_index_score(arrays, DIRECTIONS, bounds)
    assert np.isnan(score.values[0, 0, 0])
    assert score.values[0, 0, 1] == pytest.approx(0.0)


def test_comparison_metrics_use_shared_finite_pixels():
    metrics = comparison_metrics(
        np.array([[0.5, np.nan], [0.2, 0.9]]),
        np.array([[0.4, 0.1], [np.nan, 0.9]]),
    )
    assert metrics["pixels"] == 2
    assert metrics["mae"] == pytest.approx(0.05)
    assert metrics["rmse"] == pytest.approx(0.07071067811865474)
    assert metrics["bias"] == pytest.approx(0.05)


def test_same_month_climatology_median_and_variance():
    values = np.array([0.0] + [9.0] * 11 + [2.0] + [9.0] * 11 + [4.0] + [9.0] * 11)
    median, variance = same_month_climatology(_monthly_series(values), 1)

    assert median.values[0, 0] == pytest.approx(2.0)
    assert variance.values[0, 0] == pytest.approx(4.0)


def test_climatology_anomalies_use_prior_years_only():
    values = np.full(36, 10.0)
    values[[0, 12, 24]] = [0.0, 2.0, 4.0]

    anomalies = climatology_anomalies(_monthly_series(values))

    assert np.isnan(anomalies.values[0, 0, 0])
    assert anomalies.values[12, 0, 0] == pytest.approx(2.0)
    assert anomalies.values[24, 0, 0] == pytest.approx(3.0)
    assert anomalies.values[13, 0, 0] == pytest.approx(0.0)


def test_precipitation_seasons_find_wettest_contiguous_window():
    monthly = np.full(12, 10.0)
    monthly[6:] = 100.0
    values = np.tile(monthly, 3)

    wet, dry = precipitation_seasons(_monthly_series(values), wet_month_count=6)

    assert wet == (7, 8, 9, 10, 11, 12)
    assert dry == (1, 2, 3, 4, 5, 6)


def test_seasonal_features_summarize_annual_composites():
    years = np.repeat(np.arange(10), 12)
    months = np.tile(np.arange(1, 13), 10)
    values = np.where(months <= 6, years.astype(float), 20.0)

    features = seasonal_risk_features(
        _monthly_series(values),
        wet_months=(7, 8, 9, 10, 11, 12),
        dry_months=(1, 2, 3, 4, 5, 6),
        min_observations_per_year=3,
        min_years=3,
    )

    assert features["dry_median"].values[0, 0] == pytest.approx(4.5)
    assert features["wet_median"].values[0, 0] == pytest.approx(20.0)
    assert features["dry_minus_wet"].values[0, 0] == pytest.approx(-15.5)
    assert features["dry_valid_years"].values[0, 0] == 10
    assert features["dry_valid_observations"].values[0, 0] == 60


def test_seasonal_features_group_cross_year_season_by_start_year():
    times = np.arange("2016-01", "2019-01", dtype="datetime64[M]")
    months = times.astype(int) % 12 + 1
    years = times.astype("datetime64[Y]").astype(int) + 1970
    season_years = years - (months < 11)
    values = np.where(np.isin(months, (11, 12, 1, 2, 3, 4)), season_years - 2015, 5.0)

    features = seasonal_risk_features(
        _monthly_series(values),
        wet_months=(5, 6, 7, 8, 9, 10),
        dry_months=(11, 12, 1, 2, 3, 4),
        min_observations_per_year=3,
        min_years=2,
    )

    assert features["dry_valid_years"].values[0, 0] == 3
    assert features["dry_median"].values[0, 0] == pytest.approx(1.0)
    assert features["wet_median"].values[0, 0] == pytest.approx(5.0)
