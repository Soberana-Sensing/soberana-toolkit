import numpy as np
import pytest
import xarray as xr

pytest.importorskip("pandas")
pytest.importorskip("scipy")
pytest.importorskip("statsmodels")

import pandas as pd

from soberana_toolkit.analysis._phenolopy import _trapezoid_elapsed_days, get_sios
from soberana_toolkit.analysis.phenology import annual_phenometrics, num_seasons, phenometrics


def _vi(values, times, dim="t", crs="EPSG:32628"):
    """Wrap a (time, y, x) numpy array as a CRS-tagged DataArray."""
    y = np.arange(values.shape[1], dtype=float)
    x = np.arange(values.shape[2], dtype=float)
    da = xr.DataArray(
        values,
        dims=(dim, "y", "x"),
        coords={dim: times, "y": y, "x": x},
        name="NDVI",
    )
    return da.rio.write_crs(crs)


def _monthly(year=2020):
    return pd.date_range(f"{year}-01-01", f"{year}-12-01", freq="MS")


def _season_curve(peak_doy=180, sigma=45.0):
    times = _monthly()
    doy = times.dayofyear.values
    return 0.3 + 0.5 * np.exp(-(((doy - peak_doy) / sigma) ** 2)), times


def test_phenometrics_recovers_single_season():
    curve, times = _season_curve()
    values = np.broadcast_to(curve[:, None, None], (12, 2, 2)).copy()
    out = phenometrics(_vi(values, times), time_dim="t", smooth="savgol", window_length=5)

    assert "t" not in out.dims and "time" not in out.dims
    assert out.pos_times.shape == (2, 2)
    assert out.pos_times.dims == ("y", "x")
    peak = out.pos_times.values[0, 0]
    assert 160 <= peak <= 200
    assert out.sos_times.values[0, 0] < out.eos_times.values[0, 0]
    assert out.los_values.values[0, 0] > 0
    # smoothing flattens the sampled peak, but it must stay above the 0.3 baseline
    assert 0.3 < out.pos_values.values[0, 0] < 0.8


def test_all_nan_pixel_stays_nan():
    curve, times = _season_curve()
    values = np.broadcast_to(curve[:, None, None], (12, 1, 2)).copy()
    values[:, 0, 1] = np.nan
    out = phenometrics(_vi(values, times))

    assert np.isfinite(out.pos_values.values[0, 0])
    assert np.isnan(out.pos_values.values[0, 1])
    assert np.isnan(out.sos_times.values[0, 1])


def test_gappy_series_does_not_raise_and_keeps_crs():
    curve, times = _season_curve()
    values = np.broadcast_to(curve[:, None, None], (12, 1, 1)).copy()
    values[3:5, 0, 0] = np.nan
    out = phenometrics(_vi(values, times), time_dim="t", interpolate="linear")

    assert np.isfinite(out.pos_values.values[0, 0])
    assert str(out.rio.crs) == "EPSG:32628"


def test_phenology_integrals_use_elapsed_calendar_days():
    times = _monthly(2019)
    values = np.full((12, 1, 1), 0.5)
    out = phenometrics(
        _vi(values, times),
        interpolate=None,
        smooth=None,
    )
    elapsed_days = (times.values - times.values[0]) / np.timedelta64(1, "D")

    assert out.liot_values.values[0, 0] == pytest.approx(
        np.trapezoid(values[:, 0, 0], x=elapsed_days)
    )
    assert out.liot_values.values[0, 0] == pytest.approx(167.0)
    assert out.siot_values.values[0, 0] == pytest.approx(0.0)
    assert out.liot_values.attrs["units"] == "index day"
    assert "elapsed calendar days" in out.liot_values.attrs["integration"]


def test_elapsed_trapezoid_skips_intervals_touching_missing_values():
    result = _trapezoid_elapsed_days(
        np.array([[1.0, 3.0, np.nan, 5.0]]),
        np.array([0.0, 10.0, 30.0, 59.0]),
    )

    assert result[0] == pytest.approx(20.0)


def test_seasonal_short_integral_uses_same_finite_intervals_for_baseline():
    times = pd.to_datetime(["2019-01-01", "2019-01-11", "2019-03-01", "2019-03-11"])
    data = xr.DataArray(
        np.array([0.0, 4.0, np.nan, 6.0]).reshape(4, 1, 1),
        dims=("time", "y", "x"),
        coords={"time": times, "y": [0.0], "x": [0.0]},
    )
    start = xr.DataArray([[1.0]], dims=("y", "x"), coords={"y": [0.0], "x": [0.0]})
    end = xr.DataArray([[70.0]], dims=("y", "x"), coords={"y": [0.0], "x": [0.0]})
    base = xr.DataArray([[1.0]], dims=("y", "x"), coords={"y": [0.0], "x": [0.0]})

    result = get_sios(data, start, end, base)

    # Only the first 10-day interval has two observed endpoints; its baseline-adjusted
    # trapezoid is ((0 - 1) + (4 - 1)) / 2 * 10 = 10.
    assert result.values[0, 0] == pytest.approx(10.0)


def test_no_preprocessing_and_custom_time_dim():
    curve, times = _season_curve()
    values = np.broadcast_to(curve[:, None, None], (12, 1, 1))
    out = phenometrics(
        _vi(values, times, dim="time"),
        time_dim="time",
        interpolate=None,
        smooth=None,
    )
    assert np.isfinite(out.pos_values.values[0, 0])


@pytest.mark.parametrize(
    "time_index",
    [
        [11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
        [0, 1, 2, 3, 4, 5, 5, 7, 8, 9, 10, 11],
    ],
)
def test_unsorted_or_duplicate_time_values_are_rejected(time_index):
    curve, times = _season_curve()
    values = np.broadcast_to(curve[:, None, None], (12, 1, 1))
    reordered = _vi(values, times.values[time_index])

    with pytest.raises(ValueError, match="strictly increasing"):
        phenometrics(reordered)


def test_unknown_method_rejected():
    curve, times = _season_curve()
    values = np.broadcast_to(curve[:, None, None], (12, 1, 1))
    with pytest.raises(ValueError, match="method must be"):
        phenometrics(_vi(values, times), method="not_a_method")


def test_annual_phenometrics_one_row_per_year():
    times = np.concatenate(
        [
            _monthly(2019).values,
            _monthly(2020).values,
        ]
    )
    doy = (times.astype("datetime64[D]") - times.astype("datetime64[Y]")).astype(int) + 1
    values = 0.3 + 0.5 * np.exp(-(((doy - 180) / 45.0) ** 2))

    rows = annual_phenometrics(times, values)
    assert [row["year"] for row in rows] == [2019, 2020]
    for row in rows:
        assert row["periods"] == 12 and not row["note"]
        assert row["sos"] < row["pos"] < row["eos"]
        assert row["los"] > 0
        assert row["peak"] == pytest.approx(row["pos_value"])


def test_annual_phenometrics_reports_short_years():
    values, times = _season_curve()
    rows = annual_phenometrics(times[:3].values, values[:3])
    assert rows[0]["periods"] == 3
    assert rows[0]["note"] == "needs at least 6 periods"
    assert rows[0]["sos"] is None


def test_num_seasons_counts_one_bump():
    curve, times = _season_curve()
    values = np.broadcast_to(curve[:, None, None], (12, 1, 1))
    nos = num_seasons(_vi(values, times))
    assert int(nos.values[0, 0]) == 1
