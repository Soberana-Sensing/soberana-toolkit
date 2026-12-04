"""Smoke tests that run the Streamlit browser headlessly against small products.

Requires the ``serve`` extra; skipped when Streamlit or Plotly is not installed.
"""

from datetime import date
import json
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


def panel_plots(app):
    return [p for p in app.get("plotly_chart") if (p.key or "").startswith("plot_")]


def test_app_lists_datasets_and_variables(project):
    app = run_app()
    product, variable = app.selectbox[:2]
    assert [Path(option).name for option in product.options] == ["dem", "s2_l2a_monthly"]
    assert product.value.name == "dem"
    assert variable.options == ["elevation"]
    assert len(panel_plots(app)) == 1
    assert not app.error


def test_app_one_plot_switches_to_temporal_product(project):
    app = run_app()
    app.selectbox[0].select(Path("data/derived/s2_l2a_monthly")).run()
    assert not app.exception
    assert app.selectbox[1].options == [
        "NDVI", "n_images", "n_valid", "scl_soil", "scl_vegetation", "scl_water",
    ]
    assert app.selectbox[1].value == "NDVI"
    assert [s.value for s in app.subheader] == [
        "Valid images per pixel · 2024-01-01",
        "NDVI by SCL class · s2_l2a_monthly",
        "Pixel pairs · 2024-01-01",
        "Time series pair · AOI",
    ]
    assert not app.warning
    assert not app.error


def test_app_plot_count_sets_grid_size(project):
    app = run_app()
    app.radio[0].set_value(4).run()
    assert not app.exception
    products = [s for s in app.selectbox if s.key and s.key.startswith("product_")]
    assert len(products) == 4
    assert len(panel_plots(app)) == 4


def test_app_bottom_row_shows_s2_and_s1_counts(project):
    app = run_app()
    assert "No Sentinel-1 valid-pixel products (s1_grd_monthly/n_valid*.nc) found." in [i.value for i in app.info]
    assert "Sentinel-2 valid images" not in [p.value for p in app.warning]


def test_app_time_slider_changes_selected_date(project):
    app = run_app()
    app.select_slider[0].set_value(date(2024, 3, 1)).run()
    assert not app.exception
    assert "Date: 2024-03-01" in [c.value for c in app.caption]


def test_app_shows_temporal_composite_above_date(project):
    metadata = {
        "temporal": {"period": "month", "reducer": "median"},
        "time_start": "2024-01-01",
        "time_end": "2024-03-31",
    }
    (project / "data" / "derived" / "s2_l2a_monthly" / "run_metadata.json").write_text(
        json.dumps(metadata)
    )
    app = run_app()
    captions = [c.value for c in app.caption]
    assert "Composite: monthly median, 2024-01-01 to 2024-03-31" in captions
    assert captions.index("Composite: monthly median, 2024-01-01 to 2024-03-31") < captions.index(
        "Date: 2024-01-01"
    )


def test_app_falls_back_to_timeline_for_composite(project):
    (project / "config" / "timelines").mkdir(parents=True)
    (project / "config" / "timelines" / "monthly_2024.yaml").write_text(
        "name: monthly_2024\nperiod: month\nstart: 2024-01-01\nend: 2024-03-31\n"
    )
    (project / "config" / "datasets").mkdir()
    (project / "config" / "datasets" / "s2_l2a_monthly.yaml").write_text(
        "name: s2_l2a_monthly\ntimeline: monthly_2024\n"
    )
    app = run_app()
    assert "Composite: monthly, 2024-01-01 to 2024-03-31" in [c.value for c in app.caption]


def test_app_warns_when_class_rasters_are_missing(project):
    (project / "data" / "derived" / "s2_l2a_monthly" / "scl_soil.nc").unlink()
    app = run_app()
    assert any("Missing SCL fraction rasters: Soil" in w.value for w in app.warning)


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
    slider = app.select_slider[0]
    assert len(slider.options) == 12
    assert str(slider.value) == "2024-01-01"


def test_app_warns_on_timeline_date_without_product_data(project):
    write_timeline_config(project)
    app = run_app()
    app.selectbox[0].select(Path("data/derived/s2_l2a_monthly")).run()
    app.select_slider[0].set_value(date(2024, 4, 1)).run()
    assert not app.exception
    assert app.warning[0].value == "no slice for 2024-04-01"


def test_app_finds_s1_orbit_valid_counts_and_flags_empty_orbit(project):
    s1 = project / "data" / "derived" / "s1_grd_monthly"
    s1.mkdir()
    write_monthly(s1 / "n_valid_asc.nc", "n_valid_asc", np.full((TIMES.size, Y.size, X.size), 3.0))
    write_monthly(s1 / "n_valid_desc.nc", "n_valid_desc", np.full((TIMES.size, Y.size, X.size), np.nan))
    app = run_app()
    assert "count_s1_grd_monthly_n_valid_asc" in [p.key for p in app.get("plotly_chart")]
    assert "count_s1_grd_monthly_n_valid_desc" not in [p.key for p in app.get("plotly_chart")]
    assert not any("n_valid_desc" in w.value for w in app.warning)
    assert not app.error


def test_app_reports_missing_s1_valid_counts(project):
    app = run_app()
    assert "No Sentinel-1 valid-pixel products (s1_grd_monthly/n_valid*.nc) found." in [
        i.value for i in app.info
    ]


def test_app_scl_statistics_accept_any_product_variable(project):
    s1 = project / "data" / "derived" / "s1_grd_monthly"
    s1.mkdir()
    rng = np.random.default_rng(1)
    write_monthly(s1 / "sigma0_vv_db_asc.nc", "sigma0_vv_db_asc", rng.uniform(-20, -5, (TIMES.size, Y.size, X.size)))
    app = run_app()
    app.selectbox(key="scl_product").select(Path("data/derived/s1_grd_monthly")).run()
    assert not app.exception
    assert app.selectbox(key="scl_variable").options == ["sigma0_vv_db_asc"]
    assert "sigma0_vv_db_asc by SCL class · s1_grd_monthly" in [s.value for s in app.subheader]
    assert len(app.get("plotly_chart")) >= 2
    assert not app.warning


def test_app_hides_variables_without_finite_values(project):
    s1 = project / "data" / "derived" / "s1_grd_monthly"
    s1.mkdir()
    write_monthly(s1 / "sigma0_vv_db_asc.nc", "sigma0_vv_db_asc", np.full((TIMES.size, Y.size, X.size), -10.0))
    write_monthly(s1 / "sigma0_vv_db_desc.nc", "sigma0_vv_db_desc", np.full((TIMES.size, Y.size, X.size), np.nan))
    app = run_app()
    app.selectbox(key="scl_product").select(Path("data/derived/s1_grd_monthly")).run()
    assert app.selectbox(key="scl_variable").options == ["sigma0_vv_db_asc"]
    app.selectbox[0].select(Path("data/derived/s1_grd_monthly")).run()
    assert app.selectbox[1].options == ["sigma0_vv_db_asc"]


def test_app_pixel_pair_scatter_reports_statistics(project):
    app = run_app()
    app.selectbox(key="stat_X_product").select(Path("data/derived/s2_l2a_monthly")).run()
    app.selectbox(key="stat_Y_product").select(Path("data/derived/s2_l2a_monthly")).run()
    app.selectbox(key="stat_Y_variable").select("scl_water").run()
    assert not app.exception
    assert not app.warning
    labels = [m.label for m in app.metric[:4]]
    assert labels == ["Pixels", "Pearson r", "Spearman ρ", "Slope (Y per X, scaled)"]
    assert app.metric[0].value == f"{Y.size * X.size:,}"


def test_app_pixel_pair_refuses_different_grids(project):
    s1 = project / "data" / "derived" / "s1_grd_monthly"
    s1.mkdir()
    shifted = X + 20.0
    da = xr.DataArray(
        np.ones((TIMES.size, Y.size, shifted.size)), dims=("t", "y", "x"),
        coords={"t": TIMES, "y": Y, "x": shifted}, name="sigma0_vv_db_asc",
    )
    da.to_dataset().rio.write_crs("EPSG:32628").to_netcdf(s1 / "sigma0_vv_db_asc.nc")
    app = run_app()
    app.selectbox(key="stat_X_product").select(Path("data/derived/s1_grd_monthly")).run()
    assert any("different pixel grids" in w.value for w in app.warning)


def test_app_aoi_time_series_pair_reports_lags(project):
    app = run_app()
    app.selectbox(key="ts_X_product").select(Path("data/derived/s2_l2a_monthly")).run()
    app.selectbox(key="ts_Y_product").select(Path("data/derived/s2_l2a_monthly")).run()
    app.selectbox(key="ts_Y_variable").select("NDVI").run()
    assert not app.exception
    assert not app.warning
    assert any("Not enough valid months" in i.value for i in app.info)
    app.radio(key="ts_mode").set_value("Raw").run()
    labels = [m.label for m in app.metric]
    start = labels.index("Months")
    assert labels[start:start + 3] == ["Months", "Pearson r", "Spearman ρ"]
    assert app.metric[start].value == str(TIMES.size)


def test_app_aoi_series_defaults_to_anomalies_and_switches_to_raw(project):
    app = run_app()
    app.selectbox(key="ts_X_product").select(Path("data/derived/s2_l2a_monthly")).run()
    app.selectbox(key="ts_Y_product").select(Path("data/derived/s2_l2a_monthly")).run()
    app.selectbox(key="ts_Y_variable").select("NDVI").run()
    assert app.radio(key="ts_mode").value == "Anomaly"
    app.radio(key="ts_mode").set_value("Raw").run()
    assert not app.exception
    assert app.radio(key="ts_mode").value == "Raw"


def test_app_panel_warns_when_variable_has_no_values_on_date(project):
    s1 = project / "data" / "derived" / "s1_grd_monthly"
    s1.mkdir()
    values = np.ones((TIMES.size, Y.size, X.size))
    values[1] = np.nan
    write_monthly(s1 / "sigma0_vv_db_asc.nc", "sigma0_vv_db_asc", values)
    app = run_app()
    app.selectbox[0].select(Path("data/derived/s1_grd_monthly")).run()
    app.select_slider[0].set_value(date(2024, 2, 1)).run()
    assert not app.exception
    assert "No sigma0_vv_db_asc values for 2024-02-01." in [w.value for w in app.warning]


def test_app_pixel_pair_uses_shared_pixels_when_extents_differ(project):
    s1 = project / "data" / "derived" / "s1_grd_monthly"
    s1.mkdir()
    narrower = X[1:]
    da = xr.DataArray(
        np.random.default_rng(2).uniform(-20, -5, (TIMES.size, Y.size, narrower.size)),
        dims=("t", "y", "x"), coords={"t": TIMES, "y": Y, "x": narrower}, name="sigma0_vv_db_asc",
    )
    da.to_dataset().rio.write_crs("EPSG:32628").to_netcdf(s1 / "sigma0_vv_db_asc.nc")
    app = run_app()
    app.selectbox(key="stat_X_product").select(Path("data/derived/s1_grd_monthly")).run()
    assert not app.warning
    assert app.metric[0].value == f"{Y.size * narrower.size:,}"


def test_netcdf_opens_wait_for_the_shared_lock(project):
    import threading
    import time

    from soberana_toolkit.serve.catalog import NETCDF_LOCK, open_netcdf

    path = project / "data" / "derived" / "dem" / "elevation.nc"
    finished = threading.Event()

    def worker():
        with open_netcdf(path):
            finished.set()

    with NETCDF_LOCK:
        thread = threading.Thread(target=worker)
        thread.start()
        time.sleep(0.3)
        assert not finished.is_set()
    thread.join(timeout=30)
    assert finished.is_set()
