import numpy as np
import pytest
import rioxarray  # noqa: F401
import xarray as xr

from soberana_toolkit.serve.variogram import (
    empirical_variogram,
    fit_variogram,
    model_gamma,
    sample_pairs,
)

X = 500_000 + np.arange(60) * 30.0
Y = 1_000_000 - np.arange(50) * 30.0


def _raster(values):
    data = xr.DataArray(
        values, dims=("y", "x"), coords={"y": Y[: values.shape[0]], "x": X[: values.shape[1]]}
    )
    return data.rio.write_crs("EPSG:32628")


def _smooth_field():
    # Gaussian-smoothed noise (sigma 4 px = 120 m): semivariance rises and
    # plateaus well inside the 900 m sampled window.
    from scipy.ndimage import gaussian_filter

    noise = np.random.default_rng(1).standard_normal((Y.size, X.size))
    return _raster(gaussian_filter(noise, sigma=4.0))


def test_sample_pairs_respects_max_distance():
    distances, squared = sample_pairs(_smooth_field(), max_distance=300.0, n_pairs=2000)
    assert distances.size >= 1800
    assert distances.min() > 0.0
    assert distances.max() <= 300.0
    assert (squared >= 0).all()


def test_empirical_variogram_rises_with_lag_for_smooth_field():
    distances, squared = sample_pairs(_smooth_field(), max_distance=900.0, n_pairs=20000)
    lags, gamma, counts = empirical_variogram(
        distances, squared, max_distance=900.0, n_bins=12
    )
    assert lags.size >= 8
    assert (counts >= 30).all()
    assert gamma[-1] > gamma[0]


def test_empirical_variogram_is_flat_for_white_noise():
    rng = np.random.default_rng(3)
    field = _raster(rng.standard_normal((Y.size, X.size)))
    distances, squared = sample_pairs(field, max_distance=600.0, n_pairs=20000)
    _, gamma, _ = empirical_variogram(distances, squared, max_distance=600.0, n_bins=10)
    assert gamma.std() < 0.25 * gamma.mean()


@pytest.mark.parametrize("model", ["spherical", "exponential", "gaussian", "matern"])
def test_fit_recovers_a_plausible_range(model):
    distances, squared = sample_pairs(_smooth_field(), max_distance=900.0, n_pairs=20000)
    lags, gamma, counts = empirical_variogram(
        distances, squared, max_distance=900.0, n_bins=12
    )
    fit = fit_variogram(lags, gamma, counts, model=model)
    assert 30.0 < fit.range < 2700.0
    assert fit.sill > 0.0
    assert fit.nugget >= 0.0
    assert fit.rmse < 0.35 * gamma.max()


def test_fit_pure_nugget_field_has_small_partial_sill():
    rng = np.random.default_rng(5)
    field = _raster(rng.standard_normal((Y.size, X.size)))
    distances, squared = sample_pairs(field, max_distance=600.0, n_pairs=20000)
    lags, gamma, counts = empirical_variogram(
        distances, squared, max_distance=600.0, n_bins=10
    )
    fit = fit_variogram(lags, gamma, counts, model="exponential")
    # White noise: almost all variance is nugget, partial sill near zero.
    assert fit.nugget > 4 * fit.sill


def test_fit_without_nugget_fixes_it_at_zero():
    distances, squared = sample_pairs(_smooth_field(), max_distance=900.0, n_pairs=20000)
    lags, gamma, counts = empirical_variogram(
        distances, squared, max_distance=900.0, n_bins=12
    )
    fit = fit_variogram(lags, gamma, counts, model="spherical", fit_nugget=False)
    assert fit.nugget == 0.0


def test_matern_gamma_starts_at_nugget_and_rises():
    h = np.linspace(0.0, 1000.0, 21)
    gamma = model_gamma(h, "matern", nugget=0.1, sill=1.0, range_=300.0, nu=0.5)
    assert gamma[0] == pytest.approx(0.1)
    assert np.all(np.diff(gamma) >= -1e-9)
    assert gamma[-1] > 1.0


def test_spherical_reaches_total_sill_at_range():
    gamma = model_gamma(np.array([300.0, 900.0]), "spherical", 0.2, 0.8, 300.0)
    assert gamma[0] == pytest.approx(1.0)
    assert gamma[1] == pytest.approx(1.0)


def test_directional_pairs_separate_row_and_column_structure():
    # Field varies only along rows: N–S (90°) pairs see the gradient, E–W (0°) do not.
    gradient = np.tile(np.arange(Y.size, dtype=float)[:, None], (1, X.size)) * 0.2
    field = _raster(gradient)
    gammas = {}
    for label, azimuth in (("NS", 90.0), ("EW", 0.0)):
        distances, squared = sample_pairs(
            field, max_distance=600.0, n_pairs=8000, direction_deg=azimuth
        )
        _, gamma, _ = empirical_variogram(
            distances, squared, max_distance=600.0, n_bins=8
        )
        gammas[label] = gamma
    assert gammas["NS"][-1] > 5 * gammas["EW"][-1]


def test_sample_pairs_rejects_a_constant_masked_field():
    values = np.full((Y.size, X.size), np.nan)
    values[25, 30] = 1.0
    with pytest.raises(ValueError, match="at least two finite"):
        sample_pairs(_raster(values), max_distance=300.0, n_pairs=100)
