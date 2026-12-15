"""Smoke tests that run the Streamlit browser headlessly against small products.

Requires the ``serve`` extra; skipped when Streamlit or Plotly is not installed.
"""

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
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


def write_monthly(
    path: Path, name: str, values: np.ndarray, attrs: dict | None = None, times=None
):
    da = xr.DataArray(
        values, dims=("t", "y", "x"), coords={"t": TIMES if times is None else times, "y": Y, "x": X},
        name=name,
    )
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


def write_single_slice_product(project):
    """A one-slice product dated 2026-01-01, outside the 2024 fixture timeline."""
    snapshot = project / "data" / "derived" / "single_slice_snapshot"
    snapshot.mkdir(parents=True)
    write_monthly(
        snapshot / "snapshot_value.nc",
        "snapshot_value",
        np.full((1, Y.size, X.size), 0.5),
        times=np.array(["2026-01-01"], dtype="datetime64[ns]"),
    )


def write_snapshot_pair(project):
    """Two constant one-slice snapshots dated 2026-01-01, values 0.2 and 0.7."""
    snapshots = project / "data" / "derived" / "snapshot_pair"
    snapshots.mkdir(parents=True)
    for name, value in (("snap_a", 0.2), ("snap_b", 0.7)):
        write_monthly(
            snapshots / f"{name}.nc",
            name,
            np.full((1, Y.size, X.size), value),
            times=np.array(["2026-01-01"], dtype="datetime64[ns]"),
        )


def test_app_explains_missing_derived_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SOBERANA_TOOLKIT_DERIVED", raising=False)
    app = run_app()
    assert "Derived-data directory not found" in app.error[0].value
    assert "SOBERANA_TOOLKIT_DERIVED" in app.error[0].value


def test_app_reads_derived_products_from_environment_path(project, monkeypatch):
    elsewhere = project.parent / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.setenv("SOBERANA_TOOLKIT_DERIVED", str(project / "data" / "derived"))
    app = run_app()
    assert not app.error
    products = [Path(option).name for option in app.selectbox[0].options]
    assert products == ["dem", "s2_l2a_monthly"]


def test_app_shows_single_slice_product(project):
    write_single_slice_product(project)

    app = run_app()
    app.selectbox(key="product_0").select(Path("data/derived/single_slice_snapshot")).run()
    app.selectbox(key="variable_0").select("snapshot_value").run()

    assert not app.exception, [e.value for e in app.exception]
    assert not any("no slice" in warning.value for warning in app.warning)
    chart = next(c for c in app.get("plotly_chart") if c.key == "plot_0")
    assert "2026-01-01" in chart.proto.spec


def test_app_risk_map_uses_single_slice_product_as_static_layer(project):
    write_single_slice_product(project)

    app = run_app()
    app.selectbox(key="risk_0_product").select(
        Path("data/derived/single_slice_snapshot")
    ).run()
    app.selectbox(key="risk_0_variable").select("snapshot_value").run()
    assert any(
        "Single-slice raster for 2026-01-01" in caption.value
        for caption in app.caption
    )
    app.button(key="risk_add_layer").click().run()
    app.selectbox(key="risk_1_product").select(Path("data/derived/dem")).run()
    app.selectbox(key="risk_1_variable").select("elevation").run()
    app.button(key="risk_build").click().run()

    assert not app.exception, [e.value for e in app.exception]
    assert "risk_map" in {chart.key for chart in app.get("plotly_chart")}
    code = "\n".join(block.value for block in app.get("code"))
    assert "snapshot_value(2026-01-01)" in code
    assert "slice_date" in code and "2026-01-01" in code


def test_app_plots_snapshot_with_risk_colour_scale(project):
    write_snapshot_pair(project)

    app = run_app()
    app.selectbox(key="risk_snapshot").select(
        "snapshot_pair · snap_a (2026-01-01)"
    ).run()

    assert not app.exception, [e.value for e in app.exception]
    chart = next(c for c in app.get("plotly_chart") if c.key == "risk_snapshot_map")
    # Plotly expands the named RdYlGn_r scale to RGB stops in the spec.
    assert "rgb(0,104,55)" in chart.proto.spec
    assert "2026-01-01" in chart.proto.spec


def test_app_diffs_two_snapshot_maps(project):
    write_snapshot_pair(project)

    app = run_app()
    app.selectbox(key="risk_diff_left").select(
        "snapshot_pair · snap_a (2026-01-01)"
    ).run()
    app.selectbox(key="risk_diff_right").select(
        "snapshot_pair · snap_b (2026-01-01)"
    ).run()

    assert not app.exception, [e.value for e in app.exception]
    chart = next(c for c in app.get("plotly_chart") if c.key == "risk_diff_map")
    assert "Difference" in chart.proto.spec
    # Plotly expands the named RdBu_r scale to RGB stops in the spec.
    assert "rgb(5,48,97)" in chart.proto.spec
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Mean difference"] == "-0.50"
    assert metrics["Mean |difference|"] == "0.50"


def test_app_diffs_built_risk_map_against_snapshot(project):
    write_snapshot_pair(project)

    app = run_app()
    app.selectbox(key="risk_0_product").select(Path("data/derived/s2_l2a_monthly")).run()
    app.selectbox(key="risk_0_variable").select("NDVI").run()
    app.button(key="risk_add_layer").click().run()
    app.selectbox(key="risk_1_product").select(Path("data/derived/dem")).run()
    app.selectbox(key="risk_1_variable").select("elevation").run()
    app.button(key="risk_build").click().run()
    app.selectbox(key="risk_diff_left").select("Built risk map").run()
    app.selectbox(key="risk_diff_right").select(
        "snapshot_pair · snap_b (2026-01-01)"
    ).run()

    assert not app.exception, [e.value for e in app.exception]
    assert "risk_diff_map" in {chart.key for chart in app.get("plotly_chart")}


def test_app_reports_empty_derived_directory(tmp_path, monkeypatch):
    (tmp_path / "data" / "derived").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SOBERANA_TOOLKIT_DERIVED", raising=False)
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
        "Time series analysis · AOI",
        "Risk map · weighted layers",
        "Variables",
    ]
    assert not app.warning
    assert not app.error


def test_app_each_plot_has_a_side_histogram(project):
    app = run_app()
    assert len(panel_plots(app)) == 1
    assert len([p for p in app.get("plotly_chart") if (p.key or "").startswith("histogram_")]) == 1
    app.radio(key="n_plots").set_value(2).run()
    assert not app.exception
    assert len(panel_plots(app)) == 2
    assert len([p for p in app.get("plotly_chart") if (p.key or "").startswith("histogram_")]) == 2


def test_app_masks_values_outside_possible_range(project):
    path = project / "data" / "derived" / "s2_l2a_monthly" / "NDVI.nc"
    with xr.open_dataset(path) as dataset:
        values = dataset["NDVI"].values.copy()
    values[0, 0, 0] = 5.0
    write_monthly(
        path, "NDVI", values,
        {"description": "Normalized difference vegetation index.", "units": "1"},
    )
    app = run_app()
    app.selectbox[0].select(Path("data/derived/s2_l2a_monthly")).run()
    assert not app.exception
    assert "1 of 12 pixels (8.3%) outside possible range [-1, 1], masked as NaN." in [
        c.value for c in app.caption
    ]


def test_app_reports_prico_clipping(project):
    directory = project / "data" / "derived" / "prico"
    directory.mkdir()
    shape = (TIMES.size, Y.size, X.size)
    attrs = {"valid_range": [0.0, 1.0], "clipped_pixels": [3, 0, 0]}
    write_monthly(directory / "prico.nc", "prico", np.full(shape, 0.5), attrs)
    write_monthly(directory / "paddy.nc", "paddy", np.zeros(shape), {"valid_range": [0.0, 1.0]})
    app = run_app()
    app.selectbox[0].select(Path("data/derived/prico")).run()
    app.selectbox[1].select("prico").run()
    assert not app.exception
    assert "3 of 12 pixels (25.0%) had a raw PRICOS outside [0, 1] and were clipped when the file was generated." in [
        c.value for c in app.caption
    ]


def test_app_resolves_an_annual_product_to_its_season(project):
    """PRICOS is yearly: a monthly or weekly date must still open the season's slice."""
    directory = project / "data" / "derived" / "prico"
    directory.mkdir()
    annual = np.array(["2024-01-01", "2025-01-01"], dtype="datetime64[ns]")
    write_monthly(
        directory / "prico.nc", "prico", np.full((2, Y.size, X.size), 0.5),
        {"valid_range": [0.0, 1.0], "clipped_pixels": [0, 0]}, times=annual,
    )
    write_monthly(
        directory / "paddy.nc", "paddy", np.zeros((2, Y.size, X.size)),
        {"valid_range": [0.0, 1.0]}, times=annual,
    )
    app = run_app()
    app.selectbox[0].select(Path("data/derived/prico")).run()
    app.selectbox[1].select("prico").run()
    app.select_slider[0].set_value(date(2024, 2, 1)).run()
    assert not app.exception
    assert not [w.value for w in app.warning if "no slice" in w.value]
    assert len(panel_plots(app)) == 1


def test_app_pairs_a_mostly_zero_static_share(project):
    directory = project / "data" / "derived" / "wetness"
    directory.mkdir()
    values = np.zeros((Y.size, X.size))
    values[0, 0] = 0.8
    values[1, 1] = 1.0
    xr.DataArray(
        values, dims=("y", "x"), coords={"y": Y, "x": X}, name="wetness_scl"
    ).to_dataset().rio.write_crs("EPSG:32628").to_netcdf(directory / "scl_water_frequency.nc")
    app = run_app()
    app.selectbox(key="stat_X_product").select(Path("data/derived/wetness")).run()
    app.selectbox(key="stat_X_variable").select("wetness_scl").run()
    assert not app.exception
    assert "Pixels" in [metric.label for metric in app.metric]


def test_app_plot_count_sets_grid_size(project):
    app = run_app()
    app.radio(key="n_plots").set_value(4).run()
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


def test_app_shows_climate_aoi_series(project):
    climate = project / "data" / "derived" / "chirps_monthly"
    climate.mkdir()
    dataset = xr.Dataset(
        {
            "precipitation": (
                "t",
                np.array([1.0, 2.0, 3.0]),
                {"units": "mm", "monthly_reducer": "sum"},
            )
        },
        coords={"t": TIMES},
    )
    dataset.to_netcdf(climate / "aoi_monthly.nc")

    app = run_app()
    assert "Climate series · AOI" in [s.value for s in app.subheader]
    options = [option for box in app.selectbox for option in box.options]
    assert "chirps_monthly · precipitation" in options


def test_app_warns_when_class_rasters_are_missing(project):
    (project / "data" / "derived" / "s2_l2a_monthly" / "scl_soil.nc").unlink()
    app = run_app()
    assert any("Missing SCL fraction rasters: Soil" in w.value for w in app.warning)


def test_app_statistics_use_a_legend_classification(project):
    landcover = project / "data" / "derived" / "landcover"
    landcover.mkdir()
    codes = np.array([[1.0, 2.0, np.nan, 3.0]] * Y.size)
    xr.DataArray(
        codes, dims=("y", "x"), coords={"y": Y, "x": X}, name="occsol",
        attrs={"legend": "1=Savane (savanna);2=Forêt (forest);3=Mangrove (mangrove)"},
    ).to_dataset().rio.write_crs("EPSG:32628").to_netcdf(landcover / "occsol.nc")

    app = run_app()
    assert "landcover" in app.selectbox(key="classification").options
    app.selectbox(key="classification").select("landcover").run()
    assert not app.exception, [e.value for e in app.exception]
    assert "NDVI by landcover class · s2_l2a_monthly" in [s.value for s in app.subheader]
    assert app.selectbox(key="ts_class").options == [
        "None (all pixels)", "Savane (savanna)", "Forêt (forest)", "Mangrove (mangrove)",
    ]
    specs = [
        json.loads(chart.proto.spec)
        for chart in app.get("plotly_chart")
        if chart.key in ("scl_histogram", "scl_series")
    ]
    blob = json.dumps(specs, ensure_ascii=False)
    assert "Forêt (forest)" in blob and "Mangrove (mangrove)" in blob
    assert not app.warning, [w.value for w in app.warning]


def test_app_pixel_pairs_can_restrict_to_one_class(project):
    landcover = project / "data" / "derived" / "landcover"
    landcover.mkdir()
    codes = np.array([[1.0, 2.0, np.nan, 3.0]] * Y.size)
    xr.DataArray(
        codes, dims=("y", "x"), coords={"y": Y, "x": X}, name="occsol",
        attrs={"legend": "1=Savane (savanna);2=Forêt (forest);3=Mangrove (mangrove)"},
    ).to_dataset().rio.write_crs("EPSG:32628").to_netcdf(landcover / "occsol.nc")

    app = run_app()
    app.selectbox(key="stat_X_product").select(Path("data/derived/s2_l2a_monthly")).run()
    app.selectbox(key="stat_Y_product").select(Path("data/derived/s2_l2a_monthly")).run()
    app.selectbox(key="stat_Y_variable").select("NDVI").run()
    app.checkbox(key="pair_scale").set_value(False).run()
    app.selectbox(key="classification").select("landcover").run()
    assert "Forêt (forest)" in app.selectbox(key="pair_class").options
    app.selectbox(key="pair_class").select("Forêt (forest)").run()
    assert not app.exception, [e.value for e in app.exception]
    assert not app.warning, [w.value for w in app.warning]
    assert app.metric[0].value == str(Y.size)
    assert any(
        "Compared within the Forêt (forest) class only." in c.value for c in app.caption
    )


def test_app_classification_and_statistics_help_describe_the_selection(project):
    s2 = project / "data" / "derived" / "s2_l2a_monthly"
    (s2 / "run_metadata.json").write_text(
        json.dumps(
            {
                "provider": "Copernicus Data Space Ecosystem",
                "time_start": "2024-01-01",
                "time_end": "2024-03-31",
                "grid": "utm28_30m",
            }
        )
    )
    landcover = project / "data" / "derived" / "landcover"
    landcover.mkdir()
    xr.DataArray(
        np.ones((Y.size, X.size)), dims=("y", "x"), coords={"y": Y, "x": X}, name="occsol",
        attrs={"legend": "1=Savane (savanna)"},
    ).to_dataset().rio.write_crs("EPSG:32628").to_netcdf(landcover / "occsol.nc")
    (landcover / "run_metadata.json").write_text(
        json.dumps(
            {
                "provider": "Géo Sénégal, Sénégal Numérique SA",
                "acquisition_date": "no date published (reference year 2020)",
            }
        )
    )

    app = run_app()
    assert "SCL fractions" in app.selectbox(key="classification").help
    assert "Source: Copernicus Data Space Ecosystem" in app.selectbox(key="scl_product").help
    assert "period 2024-01-01 to 2024-03-31" in app.selectbox(key="scl_product").help
    assert app.selectbox(key="scl_variable").help == "Normalized difference vegetation index."

    app.selectbox(key="classification").select("landcover").run()
    help_text = app.selectbox(key="classification").help
    assert "Hard categorical map landcover · occsol" in help_text
    assert "Géo Sénégal" in help_text
    assert "reference year 2020" in help_text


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


def test_app_pixel_pair_can_skip_scaling(project):
    app = run_app()
    app.selectbox(key="stat_X_product").select(Path("data/derived/s2_l2a_monthly")).run()
    app.selectbox(key="stat_Y_product").select(Path("data/derived/s2_l2a_monthly")).run()
    app.selectbox(key="stat_Y_variable").select("scl_water").run()
    app.checkbox(key="pair_scale").set_value(False).run()
    assert not app.exception
    labels = [m.label for m in app.metric[:4]]
    assert labels == ["Pixels", "Pearson r", "Spearman ρ", "Slope (Y per X)"]
    assert any("no outlier removal or scaling" in c.value for c in app.caption)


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


def test_app_time_series_products_exclude_static_datasets(project):
    app = run_app()
    options = app.selectbox(key="ts_product").options
    assert [Path(option).name for option in options] == ["s2_l2a_monthly"]


def test_app_time_series_all_pixels_pairs_a_product_on_another_grid(project):
    climate = project / "data" / "derived" / "chirps_monthly"
    climate.mkdir()
    coarse = np.array([10.0, 20.0, 30.0])
    da = xr.DataArray(
        np.broadcast_to(coarse[:, None, None], (TIMES.size, 3, 3)),
        dims=("t", "y", "x"),
        coords={
            "t": TIMES,
            "y": [12.875, 12.925, 12.975],
            "x": [-16.375, -16.325, -16.275],
        },
        name="precipitation",
        attrs={"units": "mm"},
    )
    da.to_dataset().to_netcdf(climate / "precipitation.nc")

    app = run_app()
    assert app.selectbox(key="ts_class").options == [
        "None (all pixels)", "Water", "Soil", "Vegetation",
    ]
    app.selectbox(key="ts_class").select("None (all pixels)").run()
    app.selectbox(key="ts_product").select(Path("data/derived/chirps_monthly")).run()
    app.selectbox(key="ts_variable").select("precipitation").run()
    app.radio(key="ts_mode").set_value("Raw").run()
    assert not app.exception
    assert not app.warning, [w.value for w in app.warning]
    labels = [m.label for m in app.metric]
    start = labels.index("Periods")
    assert app.metric[start].value == str(TIMES.size)


def test_app_time_series_scl_class_still_uses_fraction_weighting(project):
    app = run_app()
    app.selectbox(key="ts_class").select("Water").run()
    assert not app.exception
    app.selectbox(key="ts_product").select(Path("data/derived/s2_l2a_monthly")).run()
    app.selectbox(key="ts_variable").select("NDVI").run()
    app.radio(key="ts_mode").set_value("Raw").run()
    assert not app.exception
    assert not app.warning
    labels = [m.label for m in app.metric]
    start = labels.index("Periods")
    assert app.metric[start].value == str(TIMES.size)


def test_app_aoi_scan_ranks_a_known_lagged_pair(project):
    times = np.array(
        ["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01", "2024-05-01", "2024-06-01"],
        dtype="datetime64[ns]",
    )
    monthly = project / "data" / "derived" / "s2_l2a_monthly"
    shape = (times.size, Y.size, X.size)
    lead = np.broadcast_to(np.array([1, 2, 4, 8, 16, 32])[:, None, None], shape)
    follow = np.empty(shape)
    follow[0] = 0.0
    follow[1:] = lead[:-1]
    write_monthly(monthly / "lead.nc", "lead", lead, times=times)
    write_monthly(monthly / "follow.nc", "follow", follow, times=times)
    for name, values in (
        ("scl_water", np.full(shape, 0.5)),
        ("scl_soil", np.full(shape, 0.2)),
        ("scl_vegetation", np.full(shape, 0.3)),
    ):
        write_monthly(monthly / f"{name}.nc", name, values, times=times)

    app = run_app()
    app.radio(key="ts_mode").set_value("Raw").run()
    app.button(key="ts_find").click().run()
    assert not app.exception
    assert [t.label for t in app.tabs] == [f"Lag {lag}" for lag in range(7)]
    tables = [frame.value for frame in app.dataframe if "X (leads)" in frame.value.columns]
    assert tables
    lag1 = next(
        table
        for table in tables
        if (table["X (leads)"] == "s2_l2a_monthly · lead").any()
    )
    row = lag1[lag1["X (leads)"] == "s2_l2a_monthly · lead"].iloc[0]
    assert row["Y"] == "s2_l2a_monthly · follow"
    assert row["Pearson r"] == pytest.approx(1.0)

    # One year of data makes every anomaly zero: the ranking must follow the switch.
    app.radio(key="ts_mode").set_value("Anomaly").run()
    assert not app.exception
    anomalies = [frame.value for frame in app.dataframe if "X (leads)" in frame.value.columns]
    assert not anomalies
    app.radio(key="ts_mode").set_value("Raw").run()
    raw = [frame.value for frame in app.dataframe if "X (leads)" in frame.value.columns]
    assert any((table["X (leads)"] == "s2_l2a_monthly · lead").any() for table in raw)


def test_app_aoi_time_series_reports_periods(project):
    app = run_app()
    app.selectbox(key="ts_product").select(Path("data/derived/s2_l2a_monthly")).run()
    app.selectbox(key="ts_variable").select("NDVI").run()
    app.radio(key="ts_mode").set_value("Raw").run()
    assert not app.exception
    assert not app.warning
    labels = [m.label for m in app.metric]
    start = labels.index("Periods")
    assert labels[start:start + 2] == ["Periods", "Years"]
    assert app.metric[start].value == str(TIMES.size)
    assert app.metric[start + 1].value == "1"


def test_app_aoi_series_defaults_to_anomalies_and_switches_to_raw(project):
    app = run_app()
    app.selectbox(key="ts_product").select(Path("data/derived/s2_l2a_monthly")).run()
    app.selectbox(key="ts_variable").select("NDVI").run()
    assert app.radio(key="ts_mode").value == "Anomaly"
    app.radio(key="ts_mode").set_value("Raw").run()
    assert not app.exception
    assert app.radio(key="ts_mode").value == "Raw"


def test_app_computes_phenology_for_a_full_year(project):
    times = pd.date_range("2024-01-01", "2024-12-01", freq="MS")
    doy = times.dayofyear.values
    curve = 0.3 + 0.5 * np.exp(-((doy - 180) / 45.0) ** 2)
    values = np.broadcast_to(curve[:, None, None], (times.size, Y.size, X.size))
    growing = project / "data" / "derived" / "growing"
    growing.mkdir()
    write_monthly(growing / "NDVI.nc", "NDVI", values, times=times.values)

    app = run_app()
    app.selectbox(key="ts_product").select(Path("data/derived/growing")).run()
    app.selectbox(key="ts_variable").select("NDVI").run()
    app.button(key="ts_phenology").click().run()
    assert not app.exception, [e.value for e in app.exception]

    tables = [frame.value for frame in app.dataframe if "SOS" in frame.value.columns]
    assert tables
    row = tables[0].iloc[0]
    assert row["Year"] == 2024 and row["Periods"] == 12
    assert row["SOS"] < row["POS"] < row["EOS"]
    assert row["LOS (days)"] > 0

    chart = next(c for c in app.get("plotly_chart") if c.key == "ts_phenology_plot")
    names = {trace.get("name") for trace in json.loads(chart.proto.spec)["data"]}
    assert {"SOS", "POS", "EOS"} <= names


def test_app_builds_a_weighted_risk_map(project):
    app = run_app()
    app.selectbox(key="risk_0_product").select(Path("data/derived/s2_l2a_monthly")).run()
    app.selectbox(key="risk_0_variable").select("NDVI").run()
    app.button(key="risk_add_layer").click().run()
    app.selectbox(key="risk_1_product").select(Path("data/derived/dem")).run()
    app.selectbox(key="risk_1_variable").select("elevation").run()
    app.button(key="risk_build").click().run()
    assert not app.exception, [e.value for e in app.exception]
    assert not any(select.key in {"risk_start", "risk_end"} for select in app.selectbox)

    labels = [metric.label for metric in app.metric]
    assert "Valid pixels" in labels
    assert "Coverage" in labels

    keys = {chart.key for chart in app.get("plotly_chart")}
    assert {"risk_map", "risk_histogram", "risk_scatter"} <= keys

    code = "\n".join(block.value for block in app.get("code"))
    assert "weighted_sum" in code
    assert "mean(NDVI; full series)" in code
    assert "elevation" in code
    assert any("Layer correlation" in block.value for block in app.markdown)


def test_app_risk_map_flags_a_constant_layer(project):
    app = run_app()
    app.selectbox(key="risk_0_product").select(Path("data/derived/s2_l2a_monthly")).run()
    app.selectbox(key="risk_0_variable").select("NDVI").run()
    app.button(key="risk_add_layer").click().run()
    app.selectbox(key="risk_1_product").select(Path("data/derived/s2_l2a_monthly")).run()
    app.selectbox(key="risk_1_variable").select("n_images").run()
    app.button(key="risk_build").click().run()
    assert not app.exception, [e.value for e in app.exception]
    assert any(
        "undefined for constant layer" in info.value for info in app.info
    )
    assert "risk_scatter" in {chart.key for chart in app.get("plotly_chart")}


def test_app_adds_risk_layers_with_a_button(project):
    app = run_app()
    app.selectbox(key="risk_0_product").select(Path("data/derived/s2_l2a_monthly")).run()
    app.selectbox(key="risk_0_variable").select("NDVI").run()
    assert "risk_1_product" not in {select.key for select in app.selectbox}

    app.button(key="risk_add_layer").click().run()
    assert "risk_1_product" in {select.key for select in app.selectbox}
    app.selectbox(key="risk_1_product").select(Path("data/derived/dem")).run()
    app.selectbox(key="risk_1_variable").select("elevation").run()
    assert "risk_2_product" not in {select.key for select in app.selectbox}

    app.button(key="risk_add_layer").click().run()
    assert "risk_2_product" in {select.key for select in app.selectbox}

    app.selectbox(key="risk_2_product").select(Path("data/derived/s2_l2a_monthly")).run()
    app.selectbox(key="risk_2_variable").select("n_valid").run()
    app.button(key="risk_build").click().run()
    assert not app.exception, [e.value for e in app.exception]

    code = "\n".join(block.value for block in app.get("code"))
    assert "n_valid" in code
    assert code.count(" * ") == 3


def test_app_builds_a_risk_map_at_the_selected_browser_date(project):
    app = run_app()
    app.selectbox(key="risk_0_product").select(Path("data/derived/s2_l2a_monthly")).run()
    app.selectbox(key="risk_0_variable").select("NDVI").run()
    app.selectbox(key="risk_0_window").select("Browser date").run()
    app.button(key="risk_add_layer").click().run()
    app.selectbox(key="risk_1_product").select(Path("data/derived/dem")).run()
    app.selectbox(key="risk_1_variable").select("elevation").run()
    app.button(key="risk_build").click().run()

    assert not app.exception, [e.value for e in app.exception]
    code = "\n".join(block.value for block in app.get("code"))
    assert "NDVI(2024-01-01)" in code
    assert "elevation" in code


def test_app_risk_map_composes_a_date_window_integral(project):
    app = run_app()
    app.selectbox(key="risk_0_product").select(Path("data/derived/s2_l2a_monthly")).run()
    app.selectbox(key="risk_0_variable").select("NDVI").run()
    app.selectbox(key="risk_0_window").select("Date window").run()
    assert {select.key for select in app.selectbox} >= {"risk_0_start", "risk_0_end"}
    app.selectbox(key="risk_0_start").select(date(2024, 2, 1)).run()
    app.selectbox(key="risk_0_end").select(date(2024, 3, 1)).run()
    statistic = app.selectbox(key="risk_0_statistic")
    assert "Integral (AUC, value-days)" in statistic.options
    assert "25th percentile" in statistic.options
    statistic.select("Integral (AUC, value-days)").run()
    app.button(key="risk_build").click().run()
    assert not app.exception, [e.value for e in app.exception]
    code = "\n".join(block.value for block in app.get("code"))
    assert "AUC(NDVI; 2024-02-01 to 2024-03-01)" in code


def test_app_risk_map_composes_a_rolling_integral(project):
    app = run_app()
    app.selectbox(key="risk_0_product").select(Path("data/derived/s2_l2a_monthly")).run()
    app.selectbox(key="risk_0_variable").select("NDVI").run()
    app.selectbox(key="risk_0_window").select("Rolling window (months)").run()
    assert "risk_0_months" in {input.key for input in app.number_input}
    assert "risk_0_summary" in {select.key for select in app.selectbox}
    app.selectbox(key="risk_0_statistic").select("Integral (AUC, value-days)").run()
    app.number_input(key="risk_0_months").set_value(2).run()
    app.selectbox(key="risk_0_summary").select("Maximum across windows").run()
    app.button(key="risk_build").click().run()
    assert not app.exception, [e.value for e in app.exception]
    code = "\n".join(block.value for block in app.get("code"))
    assert "AUC(NDVI; rolling 2 months) -> max" in code


def test_app_risk_map_marks_a_static_variable_as_static(project):
    app = run_app()
    app.selectbox(key="risk_0_product").select(Path("data/derived/dem")).run()
    app.selectbox(key="risk_0_variable").select("elevation").run()
    assert not app.exception
    assert "Static raster: no date reduction." in [c.value for c in app.caption]


def test_app_risk_map_colours_scatter_by_class(project):
    landcover = project / "data" / "derived" / "landcover"
    landcover.mkdir()
    codes = np.array([[1.0, 2.0, np.nan, 3.0]] * Y.size)
    xr.DataArray(
        codes, dims=("y", "x"), coords={"y": Y, "x": X}, name="occsol",
        attrs={"legend": "1=Savane (savanna);2=Forêt (forest);3=Mangrove (mangrove)"},
    ).to_dataset().rio.write_crs("EPSG:32628").to_netcdf(landcover / "occsol.nc")

    app = run_app()
    app.selectbox(key="risk_scatter_class").select("landcover").run()
    app.button(key="risk_add_layer").click().run()
    app.button(key="risk_build").click().run()
    assert not app.exception, [e.value for e in app.exception]
    assert not any(cb.key == "risk_mask_on" for cb in app.checkbox)

    chart = next(c for c in app.get("plotly_chart") if c.key == "risk_scatter")
    spec = json.loads(chart.proto.spec)
    names = {trace.get("name") for trace in spec["data"]}
    assert {"Savane (savanna)", "Forêt (forest)", "Mangrove (mangrove)"} <= names
    assert spec["layout"]["legend"]["font"]["size"] == 14
    assert spec["layout"]["legend"]["itemsizing"] == "constant"


def test_app_risk_map_legend_names_classes_in_a_three_layer_scatter(project):
    landcover = project / "data" / "derived" / "landcover"
    landcover.mkdir()
    codes = np.array([[1.0, 2.0, np.nan, 3.0]] * Y.size)
    xr.DataArray(
        codes, dims=("y", "x"), coords={"y": Y, "x": X}, name="occsol",
        attrs={"legend": "1=Savane (savanna);2=Forêt (forest);3=Mangrove (mangrove)"},
    ).to_dataset().rio.write_crs("EPSG:32628").to_netcdf(landcover / "occsol.nc")

    app = run_app()
    app.selectbox(key="risk_scatter_class").select("landcover").run()
    app.button(key="risk_add_layer").click().run()
    app.button(key="risk_add_layer").click().run()
    app.selectbox(key="risk_2_product").select(Path("data/derived/s2_l2a_monthly")).run()
    app.selectbox(key="risk_2_variable").select("n_valid").run()
    app.button(key="risk_build").click().run()
    assert not app.exception, [e.value for e in app.exception]

    chart = next(c for c in app.get("plotly_chart") if c.key == "risk_scatter")
    spec = json.loads(chart.proto.spec)
    assert spec["data"][0]["type"] == "splom"
    legend = {
        trace["name"]: trace
        for trace in spec["data"]
        if trace["type"] == "scatter"
    }
    assert {"Savane (savanna)", "Forêt (forest)", "Mangrove (mangrove)", "No class"} <= set(
        legend
    )
    assert all(trace["x"] == [None] for trace in legend.values())


def test_app_ignores_binary_masks_and_offers_land_cover_classes(project):
    hand = project / "data" / "derived" / "deltadtm"
    hand.mkdir()
    xr.DataArray(
        np.zeros((Y.size, X.size)), dims=("y", "x"), coords={"y": Y, "x": X},
        name="channel_mask", attrs={"legend": "0=not channel;1=channel"},
    ).to_dataset().rio.write_crs("EPSG:32628").to_netcdf(hand / "HAND.nc")

    occsol = project / "data" / "derived" / "geosenegal_occsol_2015"
    occsol.mkdir()
    codes = np.array([[1.0, 2.0, 3.0, 1.0]] * Y.size)
    xr.DataArray(
        codes, dims=("y", "x"), coords={"y": Y, "x": X}, name="occsol",
        attrs={
            "legend": "1=Savane (savanna);2=Forêt (forest);3=Cours d'eau (watercourse)"
        },
    ).to_dataset().rio.write_crs("EPSG:32628").to_netcdf(occsol / "occsol.nc")

    app = run_app()
    options = app.selectbox(key="classification").options
    assert "deltadtm · channel_mask" not in options
    assert "geosenegal_occsol_2015" in options

    colour = app.selectbox(key="risk_scatter_class")
    assert colour.value == "None"
    assert "geosenegal_occsol_2015" in colour.options
    assert "deltadtm · channel_mask" not in colour.options
    app.checkbox(key="variables_data/derived/geosenegal_occsol_2015_occsol").set_value(
        False
    ).run()
    assert "geosenegal_occsol_2015" not in app.selectbox(
        key="risk_scatter_class"
    ).options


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


def test_app_is_titled_soberana_toolkit(project):
    app = run_app()
    assert [t.value for t in app.title] == ["Soberana Toolkit"]


def variable_selectbox(app):
    return next(s for s in app.selectbox if s.key and s.key.startswith("variable_"))


def test_variable_help_comes_from_config(project):
    config = project / "config" / "datasets"
    config.mkdir(parents=True)
    (config / "dem.yaml").write_text(
        "name: dem\noutput:\n  descriptions:\n    elevation: 'Height above sea level from the project config.'\n"
    )
    app = run_app()
    assert variable_selectbox(app).help == "Height above sea level from the project config."


def test_variable_help_prefers_index_spec(project):
    config = project / "config" / "datasets"
    config.mkdir(parents=True)
    (config / "dem.yaml").write_text(
        "name: dem\nindices:\n  elevation:\n    formula: nir - red\n    description: 'From indices.'\n"
        "output:\n  descriptions:\n    elevation: 'From output.'\n"
    )
    app = run_app()
    assert variable_selectbox(app).help == "From indices."


def test_variable_help_falls_back_to_netcdf_attribute(project):
    app = run_app()
    app.selectbox[0].select(Path("data/derived/s2_l2a_monthly")).run()
    assert variable_selectbox(app).help == "Normalized difference vegetation index."


def test_app_names_categorical_classes_in_the_colorbar(project):
    static = project / "data" / "derived" / "landcover"
    static.mkdir()
    codes = np.array([[1.0, 2.0, np.nan, 3.0]] * 3)
    data = xr.DataArray(
        codes, dims=("y", "x"), coords={"y": Y[:3], "x": X}, name="occsol",
        attrs={"legend": "1=Savane (savanna);2=Forêt (forest);3=Mangrove (mangrove)"},
    )
    data.to_dataset().rio.write_crs("EPSG:32628").to_netcdf(static / "occsol.nc")
    app = run_app()
    app.selectbox(key="product_0").select(Path("data/derived/landcover")).run()
    assert not app.exception and not app.warning, [w.value for w in app.warning]
    specs = [json.loads(chart.proto.spec) for chart in app.get("plotly_chart")]
    assert any(
        "Forêt (forest)" in json.dumps(spec, ensure_ascii=False)
        and "Mangrove (mangrove)" in json.dumps(spec, ensure_ascii=False)
        for spec in specs
    )


def test_app_names_categorical_classes_on_hover(project):
    static = project / "data" / "derived" / "landcover"
    static.mkdir()
    codes = np.array([[1.0, 2.0, np.nan, 3.0]] * 3)
    data = xr.DataArray(
        codes, dims=("y", "x"), coords={"y": Y[:3], "x": X}, name="occsol",
        attrs={"legend": "1=Savane (savanna);2=Forêt (forest);3=Mangrove (mangrove)"},
    )
    data.to_dataset().rio.write_crs("EPSG:32628").to_netcdf(static / "occsol.nc")
    app = run_app()
    app.selectbox(key="product_0").select(Path("data/derived/landcover")).run()
    assert not app.exception and not app.warning, [w.value for w in app.warning]
    specs = [json.loads(chart.proto.spec) for chart in app.get("plotly_chart")]
    trace = next(
        t for spec in specs for t in spec.get("data", []) if t.get("type") == "heatmap"
    )
    assert "%{customdata}" in trace["hovertemplate"]
    rows = trace["customdata"]
    assert rows[0][1] == "Forêt (forest)"
    assert rows[0][2] == "no data"


S2_SELECTION = "variables_data/derived/s2_l2a_monthly"
DEM_SELECTION = "variables_product_data/derived/dem"


def test_app_unticked_variable_leaves_every_selector(project):
    app = run_app()
    app.checkbox(key=f"{S2_SELECTION}_NDVI").set_value(False).run()
    assert not app.exception
    app.selectbox(key="product_0").select(Path("data/derived/s2_l2a_monthly")).run()
    app.selectbox(key="stat_X_product").select(Path("data/derived/s2_l2a_monthly")).run()
    app.selectbox(key="ts_product").select(Path("data/derived/s2_l2a_monthly")).run()
    assert "NDVI" not in app.selectbox(key="variable_0").options
    assert "NDVI" not in app.selectbox(key="stat_X_variable").options
    assert "NDVI" not in app.selectbox(key="ts_variable").options


def test_app_unticked_product_leaves_every_selector(project):
    app = run_app()
    app.checkbox(key=DEM_SELECTION).set_value(False).run()
    assert not app.exception
    names = [Path(option).name for option in app.selectbox(key="product_0").options]
    assert names == ["s2_l2a_monthly"]
    for key in ("stat_X_product", "stat_Y_product", "ts_product", "scl_product"):
        assert all(Path(option).name != "dem" for option in app.selectbox(key=key).options)


def test_sidebar_variables_are_collapsed_per_product(project):
    app = run_app()
    expanders = [(item.label, item.proto.expanded) for item in app.get("expander")]
    assert ("Variables (6)", False) in expanders
    assert ("Variables (1)", False) in expanders
    assert app.checkbox(key=f"{S2_SELECTION}_NDVI")
    assert app.checkbox(key="variables_data/derived/dem_elevation")


def test_app_all_variables_checkbox_clears_and_restores(project):
    app = run_app()
    app.checkbox(key="variables_all").set_value(False).run()
    assert any("No variables selected" in info.value for info in app.info)
    assert not app.selectbox
    app.checkbox(key="variables_all").set_value(True).run()
    assert not app.exception
    assert [Path(option).name for option in app.selectbox(key="product_0").options] == [
        "dem", "s2_l2a_monthly",
    ]


def test_app_unticked_scl_fraction_leaves_class_dropdowns(project):
    app = run_app()
    app.checkbox(key=f"{S2_SELECTION}_scl_water").set_value(False).run()
    assert not app.exception
    assert "Water" not in app.selectbox(key="ts_class").options
    assert "Water" not in app.selectbox(key="pair_class").options


def test_app_scan_skips_unticked_variables(project):
    times = np.array(
        ["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01", "2024-05-01", "2024-06-01"],
        dtype="datetime64[ns]",
    )
    monthly = project / "data" / "derived" / "s2_l2a_monthly"
    shape = (times.size, Y.size, X.size)
    lead = np.broadcast_to(np.array([1, 2, 4, 8, 16, 32])[:, None, None], shape)
    follow = np.empty(shape)
    follow[0] = 0.0
    follow[1:] = lead[:-1]
    write_monthly(monthly / "lead.nc", "lead", lead, times=times)
    write_monthly(monthly / "follow.nc", "follow", follow, times=times)
    for name, values in (
        ("scl_water", np.full(shape, 0.5)),
        ("scl_soil", np.full(shape, 0.2)),
        ("scl_vegetation", np.full(shape, 0.3)),
    ):
        write_monthly(monthly / f"{name}.nc", name, values, times=times)

    app = run_app()
    app.radio(key="ts_mode").set_value("Raw").run()
    app.checkbox(key=f"{S2_SELECTION}_NDVI").set_value(False).run()
    app.button(key="ts_find").click().run()
    assert not app.exception
    tables = [
        frame.value for frame in app.dataframe if "X (leads)" in frame.value.columns
    ]
    lead_rows = [
        row
        for table in tables
        for _, row in table.iterrows()
        if row["X (leads)"] == "s2_l2a_monthly · lead"
        and row["Y"] == "s2_l2a_monthly · follow"
    ]
    assert lead_rows and lead_rows[0]["Pearson r"] == pytest.approx(1.0)
    assert not any(
        ((table["X (leads)"] == "s2_l2a_monthly · NDVI")
         | (table["Y"] == "s2_l2a_monthly · NDVI")).any()
        for table in tables
    )


def test_sidebar_hovers_describe_products_and_variables(project):
    config = project / "config" / "datasets"
    config.mkdir(parents=True)
    (config / "s2_l2a_monthly.yaml").write_text(
        "name: s2_l2a_monthly\nindices:\n  NDVI:\n    formula: nir - red\n"
        "    description: 'From indices.'\n"
    )
    (project / "data" / "derived" / "s2_l2a_monthly" / "run_metadata.json").write_text(
        json.dumps({"provider": "Sentinel-2 L2A", "grid": "utm28n_10m"})
    )
    app = run_app()
    product = app.checkbox(key="variables_product_data/derived/s2_l2a_monthly")
    assert product.help == "Source: Sentinel-2 L2A; grid utm28n_10m."
    assert app.checkbox(key=f"{S2_SELECTION}_NDVI").help == "From indices."
    assert app.checkbox(key="variables_all").help in (None, "")
