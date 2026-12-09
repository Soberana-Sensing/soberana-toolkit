import sys
from datetime import date
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from soberana_toolkit.gee.climate import (
    ClimateVariable,
    _earth_engine,
    _write_metadata,
    assemble_rasters,
    check_upsampling,
    day_starts,
    load_config,
    monthly_aoi,
)
from soberana_toolkit.grid import Grid

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture
def project(monkeypatch):
    monkeypatch.setenv("EE_PROJECT", "example-project")
    return EXAMPLES


def test_chirps_config_loads(project):
    cfg = load_config(project / "config" / "datasets" / "chirps_monthly.yaml")
    assert cfg["cadence"] == "daily"
    assert cfg["grid"] == "chirps_005"
    variable = cfg["variables"]["precipitation"]
    assert variable.band == "precipitation"
    assert variable.monthly_reducer == "sum"
    assert variable.units == "mm"


def test_era5_config_converts_units(project):
    cfg = load_config(project / "config" / "datasets" / "era5_land_monthly.yaml")
    assert cfg["cadence"] == "hourly"
    variables = cfg["variables"]
    assert variables["precipitation"].scale == 1000
    assert variables["temperature_2m"].offset == -273.15
    assert variables["surface_pressure"].scale == pytest.approx(0.01)
    assert len(variables) == 20


def test_hourly_config_requires_daily_reducer(tmp_path, monkeypatch):
    monkeypatch.setenv("EE_PROJECT", "x")
    path = tmp_path / "bad.yaml"
    path.write_text(
        "grid: g\naoi: {geojson: a}\n"
        "source: {collection: C, cadence: hourly, time_start: '2020-01-01',"
        " time_end: '2020-01-02', ee_project: '${EE_PROJECT}',"
        " variables: {p: {band: b, monthly_reducer: sum}}}\n"
        "output: {dir: d}\n"
    )
    with pytest.raises(ValueError, match="daily_reducer"):
        load_config(path)


def test_monthly_reducer_must_be_known(tmp_path, monkeypatch):
    monkeypatch.setenv("EE_PROJECT", "x")
    path = tmp_path / "bad.yaml"
    path.write_text(
        "grid: g\naoi: {geojson: a}\n"
        "source: {collection: C, cadence: daily, time_start: '2020-01-01',"
        " time_end: '2020-01-02', ee_project: '${EE_PROJECT}',"
        " variables: {p: {band: b, monthly_reducer: median}}}\n"
        "output: {dir: d}\n"
    )
    with pytest.raises(ValueError, match="monthly_reducer"):
        load_config(path)


def test_day_starts_are_inclusive():
    days = day_starts("2016-01-30", "2016-02-02")
    assert days == [
        date(2016, 1, 30),
        date(2016, 1, 31),
        date(2016, 2, 1),
        date(2016, 2, 2),
    ]


def variable(name: str, reducer: str) -> ClimateVariable:
    return ClimateVariable(
        name=name,
        band=name,
        daily_reducer="mean",
        monthly_reducer=reducer,
        scale=1.0,
        offset=0.0,
        units="mm",
        description=name,
    )


def test_monthly_aoi_sums_and_means():
    t = np.array(["2016-01-01", "2016-01-02", "2016-02-01"], dtype="datetime64[ns]")
    daily = xr.Dataset(
        {
            "rain": ("t", [1.0, 2.0, 5.0]),
            "temperature": ("t", [10.0, 20.0, 30.0]),
        },
        coords={"t": t},
    )
    variables = {"rain": variable("rain", "sum"), "temperature": variable("temperature", "mean")}
    monthly = monthly_aoi(daily, variables)
    assert np.array_equal(
        monthly.t.values,
        np.array(["2016-01-01", "2016-02-01"], dtype="datetime64[ns]"),
    )
    assert monthly["rain"].values[0] == 3.0
    assert monthly["rain"].values[1] == 5.0
    assert monthly["temperature"].values[0] == 15.0
    assert monthly["rain"].attrs["monthly_reducer"] == "sum"


def test_monthly_sum_is_nan_when_a_day_is_missing():
    t = np.array(["2016-01-01", "2016-01-02", "2016-02-01"], dtype="datetime64[ns]")
    daily = xr.Dataset({"rain": ("t", [1.0, np.nan, 5.0])}, coords={"t": t})
    monthly = monthly_aoi(daily, {"rain": variable("rain", "sum")})
    assert np.isnan(monthly["rain"].values[0])
    assert monthly["rain"].values[1] == 5.0


def test_assemble_rasters_keeps_native_grid_and_attrs():
    x = np.array([-16.0, -15.95])
    y = np.array([14.1, 14.05])
    months = [date(2016, 1, 1), date(2016, 2, 1)]
    frames = [
        {"rain": np.ones((2, 2))},
        {"rain": np.full((2, 2), 2.0)},
    ]
    ds = assemble_rasters(months, frames, {"rain": variable("rain", "sum")}, x, y)
    assert ds.sizes == {"t": 2, "y": 2, "x": 2}
    assert ds.rio.crs.to_string() == "EPSG:4326"
    assert ds["rain"].attrs["monthly_reducer"] == "sum"
    assert np.allclose(ds["rain"].values[1], 2.0)


def grid() -> Grid:
    return Grid(
        name="chirps_005",
        crs=4326,
        resolution=0.05,
        policy="native_or_grid",
        align="upper-left",
        path=Path("g.yaml"),
    )


def test_upsampling_guard_marks_visualization_only_or_refuses():
    utm = Grid(
        name="utm28_30m",
        crs=32628,
        resolution=30.0,
        policy="grid_only",
        align="upper-left",
        path=Path("g.yaml"),
        extent=(351840.0, 1425360.0, 362460.0, 1434570.0),
    )
    assert check_upsampling(utm, 5566.0, True, "chirps") == "visualization_only"
    assert check_upsampling(utm, 10.0, False, "s2") == "analysis"

    with pytest.raises(ValueError, match="visualization-only"):
        check_upsampling(utm, 5566.0, False, "chirps")


def test_earth_engine_import_rejects_the_unrelated_ee_package(monkeypatch):
    import types

    fake = types.ModuleType("ee")
    fake.__file__ = "/site-packages/ee/__init__.py"
    monkeypatch.setitem(sys.modules, "ee", fake)
    with pytest.raises(RuntimeError, match="soberana-toolkit\\[gee\\]"):
        _earth_engine()


def test_metadata_records_one_reducer_only_when_all_variables_agree(tmp_path):
    cfg = {
        "name": "c",
        "collection": "C",
        "provider": None,
        "citation": None,
        "aoi": {"geojson": "a.geojson"},
        "cadence": "daily",
        "variables": {"rain": variable("rain", "sum")},
    }
    path = _write_metadata(cfg, tmp_path, grid(), [date(2016, 1, 1)], [])
    import json

    meta = json.loads(path.read_text())
    assert meta["temporal"] == {"period": "month", "reducer": "sum"}

    cfg["variables"] = {
        "rain": variable("rain", "sum"),
        "temperature": variable("temperature", "mean"),
    }
    path = _write_metadata(cfg, tmp_path, grid(), [date(2016, 1, 1)], [])
    meta = json.loads(path.read_text())
    assert meta["temporal"] == {"period": "month"}
