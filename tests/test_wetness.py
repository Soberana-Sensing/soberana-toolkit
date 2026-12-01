import numpy as np
import xarray as xr

from soberana_toolkit.wetness.scl_frequency import scl_water_frequency

TIMES = np.array(["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01"], dtype="datetime64[ns]")


def cube(values):
    values = np.asarray(values, dtype=float)
    coords = {"t": TIMES, "y": [2.0, 1.0], "x": [0.0, 1.0]}
    return xr.DataArray(values, dims=("t", "y", "x"), coords=coords)


def test_always_dry_is_zero_and_always_wet_is_one():
    fraction = cube(np.stack([np.zeros((2, 2)), np.ones((2, 2)), np.zeros((2, 2)), np.ones((2, 2))]))
    counts = cube(np.full((4, 2, 2), 5.0))
    result = scl_water_frequency(fraction, counts)
    assert np.allclose(result.wetness_scl.values, 0.5)
    always_wet = cube(np.ones((4, 2, 2)))
    assert np.allclose(scl_water_frequency(always_wet, counts).wetness_scl.values, 1.0)
    always_dry = cube(np.zeros((4, 2, 2)))
    assert np.allclose(scl_water_frequency(always_dry, counts).wetness_scl.values, 0.0)


def test_months_are_weighted_by_valid_observations():
    fraction = cube(np.stack([np.ones((2, 2)), np.zeros((2, 2)), np.zeros((2, 2)), np.zeros((2, 2))]))
    counts = cube(np.stack([np.ones((2, 2)), np.full((2, 2), 9.0),
                            np.full((2, 2), 9.0), np.full((2, 2), 9.0)]))
    result = scl_water_frequency(fraction, counts)
    assert np.allclose(result.wetness_scl.values, 1 / 28)


def test_missing_months_are_excluded_not_dry():
    fraction = cube(np.stack([np.ones((2, 2)), np.full((2, 2), np.nan),
                              np.zeros((2, 2)), np.zeros((2, 2))]))
    counts = cube(np.stack([np.full((2, 2), 4.0), np.zeros((2, 2)),
                            np.full((2, 2), 4.0), np.full((2, 2), 4.0)]))
    result = scl_water_frequency(fraction, counts)
    assert np.allclose(result.wetness_scl.values, 1 / 3)
    assert np.all(result.n_months.values == 3)


def test_pixel_without_observations_is_nan():
    fraction = cube(np.full((4, 2, 2), np.nan))
    counts = cube(np.zeros((4, 2, 2)))
    result = scl_water_frequency(fraction, counts)
    assert np.isnan(result.wetness_scl.values).all()
    assert np.all(result.n_months.values == 0)
