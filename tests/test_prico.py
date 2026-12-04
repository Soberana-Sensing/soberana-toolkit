from datetime import date
from pathlib import Path

import numpy as np
import pytest
import yaml

from soberana_toolkit.rice.prico import (
    EVAL_DOY,
    _extreme,
    _season_steps,
    harmonic_smooth,
    prico,
)
from soberana_toolkit.timeline import Timeline

ROOT = Path(__file__).resolve().parents[1]
MONTH_DOY = np.array([15, 45, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])


def test_harmonic_smooth_recovers_third_order_curve():
    t = EVAL_DOY.astype(float)
    w = 2 * np.pi / 365.25
    truth = 0.4 + 0.2 * np.cos(w * t) - 0.1 * np.sin(w * t) + 0.05 * np.cos(3 * w * t)
    obs = (0.4 + 0.2 * np.cos(w * MONTH_DOY) - 0.1 * np.sin(w * MONTH_DOY)
           + 0.05 * np.cos(3 * w * MONTH_DOY))
    fitted = harmonic_smooth(obs[:, None], MONTH_DOY, EVAL_DOY)
    assert fitted.shape == (365, 1)
    np.testing.assert_allclose(fitted[:, 0], truth, atol=1e-6)


def test_harmonic_smooth_nan_gap_and_too_few_obs():
    obs = np.full((12, 2), 0.3)
    obs[4:7, 0] = np.nan
    obs[1:, 1] = np.nan
    fitted = harmonic_smooth(obs, MONTH_DOY, EVAL_DOY)
    np.testing.assert_allclose(fitted[:, 0], 0.3, atol=1e-6)
    assert np.isnan(fitted[:, 1]).all()


def test_extreme_returns_value_and_doy_and_skips_nan():
    doy = np.array([10, 20, 30])
    values = np.array([[0.5], [np.nan], [0.2]])
    val, at = _extreme(values, doy, (5, 35), use_max=False)
    assert val[0] == pytest.approx(0.2) and at[0] == 30
    val, at = _extreme(values, doy, (15, 25), use_max=True)
    assert np.isnan(val[0]) and np.isnan(at[0])


def test_extreme_empty_window_raises():
    with pytest.raises(ValueError, match="doy window"):
        _extreme(np.zeros((3, 1)), np.array([10, 20, 30]), (100, 110), use_max=True)


def _constant_series(ndvi_val, mndwi_val, vh_vals, vh_doys):
    obs = np.full((12, 1), 1.0)
    ndvi = ndvi_val * obs
    mndwi = mndwi_val * obs
    return ndvi, mndwi, np.array(vh_vals, dtype=float)[:, None], np.array(vh_doys)


def test_index_matches_hand_computed_value():
    # flat NDVI 0.5 -> p1 = p2 = 0.5, flat MNDWI -0.2 -> p3 = -0.2
    ndvi, mndwi, _, _ = _constant_series(0.5, -0.2, [0], [0])
    vh = np.array([-18.0, -12.0])[:, None]
    vh_doy = np.array([140, 200])
    out = prico(ndvi, mndwi, vh, MONTH_DOY, vh_doy, transplanting=(135, 166), peak=(190, 240))

    assert out["p1"][0] == pytest.approx(0.5)
    assert out["p2"][0] == pytest.approx(0.5)
    assert out["p3"][0] == pytest.approx(-0.2)
    assert out["p4"][0] == pytest.approx(-18.0) and out["p4_doy"][0] == 140
    assert out["p5"][0] == pytest.approx(-12.0) and out["p5_doy"][0] == 200

    f_a = 1 - 0.5**2
    f_b = 1 - (1 - 0.5) ** 2
    f_c = 1 + (-0.2)
    f_h = 2 / np.pi * np.arctan(30 * 6.0 / 60.0)
    assert out["prico"][0] == pytest.approx(f_a * f_b * f_c * f_h)
    assert out["paddy"][0] == int(out["prico"][0] >= 0.6)


def test_f_b_clips_to_zero_and_f_c_scores_water():
    ndvi, mndwi, _, _ = _constant_series(-0.1, 0.3, [0], [0])
    vh = np.array([-18.0, -12.0])[:, None]
    out = prico(ndvi, mndwi, vh, MONTH_DOY, np.array([140, 200]),
                transplanting=(135, 166), peak=(190, 240))
    assert out["f_b"][0] == 0.0
    assert out["f_c"][0] == 1.0
    assert out["prico"][0] == 0.0


def test_smoothed_ndvi_outside_possible_range_is_masked():
    # 5.0 is not an NDVI; the fit keeps it, then the range mask turns the pixel into NaN.
    ndvi = np.full((12, 1), 5.0)
    mndwi = np.full((12, 1), -0.2)
    vh = np.array([-18.0, -12.0])[:, None]
    out = prico(ndvi, mndwi, vh, MONTH_DOY, np.array([140, 200]),
                transplanting=(135, 166), peak=(190, 240))
    assert out["ndvi_masked"] == 1
    assert np.isnan(out["prico"][0])


def test_window_without_source_observation_yields_nan():
    ndvi = np.full((12, 1), 0.5)
    mndwi = np.full((12, 1), -0.2)
    ndvi[(MONTH_DOY >= 135) & (MONTH_DOY <= 166)] = np.nan
    mndwi[(MONTH_DOY >= 135) & (MONTH_DOY <= 166)] = np.nan
    vh = np.array([-18.0, -12.0])[:, None]
    out = prico(ndvi, mndwi, vh, MONTH_DOY, np.array([140, 200]),
                transplanting=(135, 166), peak=(190, 240))
    assert np.isnan(out["p1"][0])
    assert np.isnan(out["p3"][0])
    assert np.isnan(out["prico"][0])
    assert np.isnan(out["paddy"][0])


def test_prico_outside_unit_range_is_clipped_and_counted():
    # VH falls from transplanting to peak, so f(h) is negative and the raw index is below 0.
    ndvi, mndwi, _, _ = _constant_series(0.5, -0.2, [0], [0])
    vh = np.array([-12.0, -18.0])[:, None]
    out = prico(ndvi, mndwi, vh, MONTH_DOY, np.array([140, 200]),
                transplanting=(135, 166), peak=(190, 240))
    assert out["f_h"][0] < 0
    assert out["prico"][0] == 0.0
    assert out["prico_clipped"] == 1
    assert out["paddy"][0] == 0


def test_non_positive_vh_lag_gives_nan():
    ndvi, mndwi, _, _ = _constant_series(0.5, -0.2, [0], [0])
    vh = np.array([-18.0, -12.0])[:, None]
    out = prico(ndvi, mndwi, vh, MONTH_DOY, np.array([150, 145]),
                transplanting=(135, 166), peak=(140, 240))
    assert np.isnan(out["prico"][0])
    assert np.isnan(out["f_h"][0])


def test_missing_vh_gives_nan_pixel_without_affecting_neighbour():
    ndvi = np.full((12, 2), 0.5)
    mndwi = np.full((12, 2), -0.2)
    vh = np.array([[np.nan, -18.0], [np.nan, -12.0]])
    out = prico(ndvi, mndwi, vh, MONTH_DOY, np.array([140, 200]),
                transplanting=(135, 166), peak=(190, 240))
    assert np.isnan(out["prico"][0])
    assert np.isfinite(out["prico"][1])


def test_example_config_loads_and_windows_are_ordered():
    cfg = yaml.safe_load((ROOT / "examples/config/prico/huachuan_2019.yaml").read_text())
    lo, hi = cfg["windows"]["transplanting_doy"]
    assert lo < hi
    lo, hi = cfg["windows"]["peak_doy"]
    assert lo < hi
    assert 0 < cfg["threshold"] < 1
    assert cfg["source_window"].startswith("2019")


def _weekly(start, end):
    return Timeline("weekly", "week", date.fromisoformat(start), date.fromisoformat(end), None)


def test_season_steps_follow_timeline_and_count_boundary_weeks_once():
    timeline = _weekly("2016-01-01", "2025-12-31")
    first = _season_steps(timeline, 2016)
    # 2015-12-27 is the week holding 2016-01-01; its midpoint is still December, so 2016 opens
    # on the next Sunday.
    assert first[0] == np.datetime64("2016-01-03", "D")
    assert len(first) == 52
    assert _season_steps(timeline, 2025)[-1] == np.datetime64("2025-12-28", "D")
    assert not set(_season_steps(timeline, 2016)) & set(_season_steps(timeline, 2015))


def test_season_steps_reject_period_without_a_step_calendar():
    timeline = Timeline("seasons", "season", date(2016, 1, 1), date(2025, 12, 31), None)
    with pytest.raises(ValueError, match="no fixed step calendar"):
        _season_steps(timeline, 2016)
