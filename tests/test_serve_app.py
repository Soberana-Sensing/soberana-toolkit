"""Smoke tests that run the Streamlit browser headlessly against small products.

Requires the ``serve`` extra; skipped when Streamlit or Plotly is not installed.
"""

from datetime import date
from pathlib import Path

import numpy as np
import pytest
import rioxarray  # noqa: F401
import xarray as xr

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest

import soberana_toolkit.serve

# Locate the script without importing it: importing app.py would execute the page.
APP = Path(soberana_toolkit.serve.__file__).with_name("app.py")
TIMES = np.array(["2024-01-01", "2024-02-01", "2024-03-01"], dtype="datetime64[ns]")
X = 500015 + np.arange(4) * 30.0
Y = 999985 - np.arange(3) * 30.0


def write_monthly(path: Path, name: str, values: np.ndarray, attrs: dict | None = None):
    da = xr.DataArray(values, dims=("t", "y", "x"), coords={"t": TIMES, "y": Y, "x": X}, name=name)
    da.attrs.update(attrs or {})
    da.to_dataset().rio.write_crs("EPSG:32628").to_netcdf(path)


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A consuming-project root with one temporal dataset and one static dataset."""
    rng = np.random.default_rng(0)
    shape = (TIMES.size, Y.size, X.size)
    monthly = tmp_path / "data" / "derived" / "s2_l2a_monthly"
    monthly.mkdir(parents=True)
    write_monthly(
        monthly / "NDVI.nc", "NDVI", rng.uniform(-0.2, 0.9, shape),
        {"description": "Normalized difference vegetation index.", "units": "1"},
    )
    write_monthly(monthly / "n_valid.nc", "n_valid", rng.integers(0, 5, shape).astype(float))
    write_monthly(monthly / "n_images.nc", "n_images", np.full(shape, 4.0))
    water = rng.uniform(0, 0.3, shape)
    soil = rng.uniform(0, 0.3, shape)
    write_monthly(monthly / "scl_water.nc", "scl_water", water)
    write_monthly(monthly / "scl_soil.nc", "scl_soil", soil)
    write_monthly(monthly / "scl_vegetation.nc", "scl_vegetation", 1 - water - soil)

    static = tmp_path / "data" / "derived" / "dem"
    static.mkdir()
    xr.DataArray(
        rng.uniform(0, 20, (Y.size, X.size)), dims=("y", "x"), coords={"y": Y, "x": X},
        name="elevation",
    ).to_dataset().rio.write_crs("EPSG:32628").to_netcdf(static / "elevation.nc")

    monkeypatch.chdir(tmp_path)
    return tmp_path


def run_app() -> AppTest:
    app = AppTest.from_file(str(APP), default_timeout=60)
    app.run()
    assert not app.exception, [e.value for e in app.exception]
    return app


def test_app_explains_missing_derived_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = run_app()
    assert "Derived-data directory not found" in app.error[0].value


def test_app_reports_empty_derived_directory(tmp_path, monkeypatch):
    (tmp_path / "data" / "derived").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    app = run_app()
    assert "No NetCDF products found" in app.info[0].value


def test_app_lists_datasets_and_variables(project):
    app = run_app()
    product, variable = app.sidebar.selectbox[:2]
    assert [Path(option).name for option in product.options] == ["dem", "s2_l2a_monthly"]
    assert product.value.name == "dem"
    assert variable.options == ["elevation"]
    assert app.subheader[0].value == "elevation"
    assert "Static raster" in app.caption[0].value
    assert not app.error


def test_app_renders_temporal_product_with_counts_and_classes(project):
    app = run_app()
    app.sidebar.selectbox[0].select(Path("data/derived/s2_l2a_monthly")).run()
    assert not app.exception

    variable = app.sidebar.selectbox[1]
    assert variable.options == [
        "NDVI", "n_images", "n_valid", "scl_soil", "scl_vegetation", "scl_water",
    ]
    assert variable.value == "NDVI"
    assert [s.value for s in app.subheader] == ["NDVI", "NDVI by class"]
    assert app.radio[0].options == ["SCL classes", "K-means clusters"]
    assert "Source images selected for 2024-01-01: 4." in [i.value for i in app.info]
    assert not app.warning
    assert not app.error


def test_app_time_slider_changes_selected_month(project):
    app = run_app()
    app.sidebar.selectbox[0].select(Path("data/derived/s2_l2a_monthly")).run()
    app.sidebar.select_slider[0].set_value(2).run()
    assert not app.exception
    assert "2024-03-01" in app.caption[0].value
    assert "Source images selected for 2024-03-01: 4." in [i.value for i in app.info]


def test_app_warns_when_class_rasters_are_missing(project):
    (project / "data" / "derived" / "s2_l2a_monthly" / "scl_soil.nc").unlink()
    app = run_app()
    app.sidebar.selectbox[0].select(Path("data/derived/s2_l2a_monthly")).run()
    assert any("Missing SCL fraction rasters: Soil" in w.value for w in app.warning)



def test_app_shows_scene_count_range_when_counts_vary_across_pixels(project):
    counts = np.full((TIMES.size, Y.size, X.size), 4.0)
    counts[0, :, :2] = 2.0
    counts[0, :, 2:] = 5.0
    write_monthly(project / "data" / "derived" / "s2_l2a_monthly" / "n_images.nc", "n_images", counts)
    app = run_app()
    app.sidebar.selectbox[0].select(Path("data/derived/s2_l2a_monthly")).run()
    assert not app.exception
    assert "Source images selected for 2024-01-01: 2 to 5." in [i.value for i in app.info]


def write_timeline_config(root, start="2024-01-01", end="2024-12-31"):
    (root / "config" / "timelines").mkdir(parents=True)
    (root / "config" / "timelines" / "monthly_2024.yaml").write_text(
        f"name: monthly_2024\nperiod: month\nstart: {start}\nend: {end}\n"
    )
    (root / "config" / "datasets").mkdir(parents=True)
    (root / "config" / "datasets" / "s2_l2a_monthly.yaml").write_text(
        "name: s2_l2a_monthly\ntimeline: monthly_2024\n"
    )


def test_app_time_slider_follows_timeline(project):
    write_timeline_config(project)
    app = run_app()
    app.sidebar.selectbox[0].select(Path("data/derived/s2_l2a_monthly")).run()
    assert not app.exception
    slider = app.sidebar.select_slider[0]
    assert len(slider.options) == 12
    assert str(slider.value) == "2024-01-01"
    assert "Source images selected for 2024-01-01: 4." in [i.value for i in app.info]


def test_app_warns_on_timeline_period_without_product_data(project):
    write_timeline_config(project)
    app = run_app()
    app.sidebar.selectbox[0].select(Path("data/derived/s2_l2a_monthly")).run()
    app.sidebar.select_slider[0].set_value(date(2024, 4, 1)).run()
    assert not app.exception
    assert app.warning[0].value == (
        "No NDVI data for 2024-04-01. This product covers 2024-01-01 to 2024-03-01."
    )
    assert not app.subheader


def test_app_keeps_product_dates_when_timeline_is_unchecked_period(project):
    write_timeline_config(project)
    (project / "config" / "timelines" / "monthly_2024.yaml").write_text(
        "name: monthly_2024\nperiod: season\nstart: 2024-01-01\nend: 2024-12-31\n"
    )
    app = run_app()
    app.sidebar.selectbox[0].select(Path("data/derived/s2_l2a_monthly")).run()
    assert not app.exception
    assert len(app.sidebar.select_slider[0].options) == TIMES.size
