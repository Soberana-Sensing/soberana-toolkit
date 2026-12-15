import numpy as np
import pytest
import rioxarray  # noqa: F401
import xarray as xr

from soberana_toolkit.forecast.filter import kalman_forecast
from soberana_toolkit.forecast.tuning import (
    SeasonalLLT,
    SeasonalModel,
    fit_pooled,
    fit_pooled_variant,
    standardise,
)

DEFAULT_PARAMS = np.array([0.02, 0.001, 0.01, 0.25])


def _synthetic_risk(seed=7):
    rng = np.random.default_rng(seed)
    times = np.arange("2016-01", "2026-01", dtype="datetime64[M]")
    month = times.astype(int) % 12
    logit = 0.8 * np.sin(2 * np.pi * month / 12) + 0.002 * np.arange(120)
    logit = logit + rng.normal(0.0, 0.15, 120)
    return times, month, 1.0 / (1.0 + np.exp(-logit))


def test_seasonal_llt_loglike_is_finite():
    _, month, risk = _synthetic_risk()
    y, _, _ = standardise(risk)

    loglike = SeasonalLLT(y, month).loglike(DEFAULT_PARAMS)

    assert np.isfinite(loglike)


def test_custom_model_forecast_matches_production_filter():
    times, month, risk = _synthetic_risk()
    y, center, scale = standardise(risk)
    filtered = SeasonalLLT(y, month).filter(DEFAULT_PARAMS)
    transition = np.array([[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
    next_month = (month[-1] + 1) % 12
    design_next = np.array(
        [
            1.0,
            0.0,
            np.cos(2 * np.pi * next_month / 12),
            np.sin(2 * np.pi * next_month / 12),
        ]
    )
    statsmodels_forecast = float(
        1.0
        / (
            1.0
            + np.exp(
                -(
                    center
                    + scale * float(design_next @ (transition @ filtered.states.filtered[-1, :]))
                )
            )
        )
    )
    data = xr.DataArray(
        risk[:, None, None],
        dims=("t", "y", "x"),
        coords={"t": times, "y": [0.0], "x": [0.0]},
    ).rio.write_crs("EPSG:32628")
    production = float(kalman_forecast(data, transform="logit").forecast.values[0, 0, 0])

    assert statsmodels_forecast == pytest.approx(production, abs=1e-6)


def test_fit_pooled_returns_positive_shared_parameters():
    _times, month, _ = _synthetic_risk()
    rng = np.random.default_rng(3)
    pixels = []
    for phase in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        logit = 0.6 * np.sin(2 * np.pi * month / 12 + phase) + rng.normal(0, 0.15, 120)
        pixels.append(1.0 / (1.0 + np.exp(-logit)))

    fit = fit_pooled(np.array(pixels), month, n_train=96)

    assert fit["n_pixels"] == 8
    assert fit["q_level"] > 0 and fit["q_trend"] > 0 and fit["q_seas"] > 0
    assert fit["r"] == pytest.approx(0.25)
    assert np.isfinite(fit["nll"])


def test_generalised_variant_models_have_finite_loglike_and_fit():
    _, month, risk = _synthetic_risk()
    y, _, _ = standardise(risk)
    for harmonics, trend in ((1, False), (2, True)):
        model = SeasonalModel(y, month, harmonics=harmonics, trend=trend)
        assert np.isfinite(model.loglike(model.start_params))

    pixels = np.broadcast_to(risk, (6, risk.size))
    fit = fit_pooled_variant(pixels, month, harmonics=1, trend=False, n_train=96)
    assert fit["q_level"] > 0 and fit["q_seas"] > 0
    assert fit["q_trend"] == 0.0
    assert fit["harmonics"] == 1 and fit["trend"] is False


def test_production_forecast_is_insensitive_to_p0_after_long_series():
    times, _, risk = _synthetic_risk()
    data = xr.DataArray(
        risk[:, None, None],
        dims=("t", "y", "x"),
        coords={"t": times, "y": [0.0], "x": [0.0]},
    ).rio.write_crs("EPSG:32628")

    base = float(kalman_forecast(data, transform="logit", p0_scale=1.0).forecast.values[0, 0, 0])
    scaled = float(kalman_forecast(data, transform="logit", p0_scale=10.0).forecast.values[0, 0, 0])

    assert scaled == pytest.approx(base, abs=0.02)
