import numpy as np
import pytest
import rioxarray  # noqa: F401
import xarray as xr
from statsmodels.tsa.statespace.structural import UnobservedComponents

from soberana_toolkit.forecast.filter import kalman_filter_states, kalman_forecast


def _series(values, start="2016-01"):
    times = np.arange(start, "2026-01", dtype="datetime64[M]")
    values = np.asarray(values, dtype=float)
    return xr.DataArray(
        values.reshape(times.size, 1, 1),
        dims=("t", "y", "x"),
        coords={"t": times, "y": [15.0], "x": [30.0]},
    ).rio.write_crs("EPSG:32628")


def test_kalman_forecast_predicts_next_month_and_reports_uncertainty():
    times = np.arange("2016-01", "2026-01", dtype="datetime64[M]")
    month = times.astype(int) % 12
    values = 0.01 * np.arange(times.size) + 0.3 * np.sin(2 * np.pi * month / 12)

    result = kalman_forecast(_series(values), min_observations=36)

    assert str(result.t.values[0])[:7] == "2026-01"
    assert result.forecast.dims == ("t", "y", "x")
    assert np.isfinite(result.forecast.values).all()
    expected = 0.01 * times.size + 0.3 * np.sin(0.0)
    assert result.forecast.values[0, 0, 0] == pytest.approx(expected, abs=0.12)
    assert result.forecast_variance.values[0, 0, 0] > result.state_variance.values[0, 0, 0]
    assert result.attrs["smoother_used"] == 0
    assert result.trend_per_year.values[0, 0, 0] == pytest.approx(0.12, abs=0.01)
    assert result.seasonal_amplitude.values[0, 0, 0] == pytest.approx(0.3, abs=0.05)
    assert result.seasonal_peak_month.values[0, 0, 0] == pytest.approx(4.0, abs=1.0)
    assert np.isfinite(result.innovation_zscore.values[0, 0, 0])


def test_missing_month_observations_are_skipped_and_counted():
    times = np.arange("2016-01", "2026-01", dtype="datetime64[M]")
    values = np.linspace(0.0, 1.0, times.size)
    values[[12, 24, 36, 48, 60]] = np.nan

    result = kalman_forecast(_series(values), min_observations=36)

    assert result.observation_count.values[0, 0, 0] == times.size - 5
    assert np.isfinite(result.forecast.values[0, 0, 0])


def test_insufficient_observations_leave_forecast_missing():
    times = np.arange("2016-01", "2026-01", dtype="datetime64[M]")
    values = np.full(times.size, np.nan)
    values[-20:] = np.linspace(0, 1, 20)

    result = kalman_forecast(_series(values), min_observations=36)

    assert np.isnan(result.forecast.values[0, 0, 0])
    assert result.observation_count.values[0, 0, 0] == 20


def test_logit_transform_keeps_bounded_proxy_forecast_inside_zero_and_one():
    times = np.arange("2016-01", "2026-01", dtype="datetime64[M]")
    values = np.where(times.astype(int) % 12 < 6, 0.0, 1.0)

    result = kalman_forecast(
        _series(values),
        transform="logit",
        min_observations=36,
    )

    assert 0.0 <= result.forecast.values[0, 0, 0] <= 1.0
    assert 0.0 <= result.forecast_variance.values[0, 0, 0]


def test_vectorized_forecast_tracks_statsmodels_reference_on_sample_series():
    times = np.arange("2016-01", "2026-01", dtype="datetime64[M]")
    month = times.astype(int) % 12
    rng = np.random.default_rng(42)
    values = (
        0.01 * np.arange(times.size)
        + 0.3 * np.sin(2 * np.pi * month / 12)
        + rng.normal(0.0, 0.05, times.size)
    )
    reference = UnobservedComponents(
        values,
        level="local linear trend",
        freq_seasonal=[{"period": 12, "harmonics": 1}],
    ).fit(disp=False, maxiter=500, method="powell")
    expected = float(reference.get_forecast(1).predicted_mean[0])

    result = kalman_forecast(_series(values), min_observations=36)

    assert reference.mle_retvals["converged"]
    assert result.forecast.values[0, 0, 0] == pytest.approx(expected, abs=0.08)


def test_filter_states_track_clean_trend_and_seasonal_series():
    times = np.arange("2016-01", "2026-01", dtype="datetime64[M]")
    month = times.astype(int) % 12
    values = 0.01 * np.arange(times.size) + 0.3 * np.sin(2 * np.pi * month / 12)

    states = kalman_filter_states(_series(values))

    assert states.level.dims == ("t", "y", "x")
    assert states.sizes["t"] == times.size
    assert states.level.values[-1, 0, 0] == pytest.approx(1.19, abs=0.05)
    assert states.trend_per_year.values[-1, 0, 0] == pytest.approx(0.12, abs=0.01)
    assert states.seasonal_amplitude.values[-1, 0, 0] == pytest.approx(0.3, abs=0.05)
    assert states.seasonal_peak_month.values[-1, 0, 0] == pytest.approx(4.0, abs=1.0)
    assert states.observation_count.values[-1, 0, 0] == times.size
    assert np.isnan(states.innovation_zscore.values[0, 0, 0])
    assert np.isfinite(states.innovation_zscore.values[-1, 0, 0])


def test_filter_states_mask_months_before_first_observation():
    times = np.arange("2016-01", "2026-01", dtype="datetime64[M]")
    values = np.full((times.size, 2), np.nan)
    values[:, 0] = np.linspace(0.0, 1.0, times.size)
    values[24:, 1] = np.linspace(0.0, 1.0, times.size - 24)
    data = xr.DataArray(
        values[:, None, :],
        dims=("t", "y", "x"),
        coords={"t": times, "y": [15.0], "x": [30.0, 60.0]},
    ).rio.write_crs("EPSG:32628")

    states = kalman_filter_states(data)

    assert np.isnan(states.level.values[0, 0, 1])
    assert np.isfinite(states.level.values[24, 0, 1])
    assert np.isnan(states.innovation_zscore.values[24, 0, 1])
    assert np.isfinite(states.innovation_zscore.values[25, 0, 1])


def test_forecast_rejects_nonmonthly_or_duplicate_coordinates():
    times = np.array(["2020-01", "2020-03", "2020-03"], dtype="datetime64[M]")
    data = xr.DataArray(
        np.ones((3, 1, 1)),
        dims=("t", "y", "x"),
        coords={"t": times, "y": [0.0], "x": [0.0]},
    ).rio.write_crs("EPSG:32628")

    with pytest.raises(ValueError, match="consecutive monthly"):
        kalman_forecast(data)


def test_forecast_supports_trendless_and_second_harmonic_variants():
    times = np.arange("2016-01", "2026-01", dtype="datetime64[M]")
    month = times.astype(int) % 12
    values = 0.5 * np.sin(2 * np.pi * month / 12) + 0.2 * np.sin(4 * np.pi * month / 12)
    data = _series(values)

    trendless = kalman_forecast(data, trend=False, min_observations=36)
    two_harmonic = kalman_forecast(data, harmonics=2, min_observations=36)

    assert np.isfinite(trendless.forecast.values).all()
    assert trendless.trend_per_year.values[0, 0, 0] == 0.0
    assert trendless.attrs["trend"] == 0
    assert np.isfinite(two_harmonic.forecast.values).all()
    assert two_harmonic.attrs["annual_harmonics"] == 2
    states = kalman_filter_states(data, harmonics=2, trend=False)
    assert np.isfinite(states.level.values[-1, 0, 0])
    assert np.all(states.trend_per_year.values == 0.0)
