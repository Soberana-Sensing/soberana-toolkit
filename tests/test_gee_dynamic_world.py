from datetime import date

import numpy as np
import pytest

from soberana_toolkit.gee.dynamic_world import (
    COUNT_OUT,
    assemble,
    lattice,
    load_config,
    month_starts,
    next_month,
    pixel_centres,
)


def test_month_starts_cover_inclusive_window():
    months = month_starts("2016-01-01", "2016-03-31")
    assert months == [date(2016, 1, 1), date(2016, 2, 1), date(2016, 3, 1)]


def test_month_starts_roll_over_years():
    assert next_month(date(2016, 12, 1)) == date(2017, 1, 1)
    assert month_starts("2015-11-15", "2016-01-02")[-1] == date(2016, 1, 1)


def test_lattice_and_centres_sit_on_whole_pixels():
    extent = {"west": 351840.0, "south": 1425360.0, "east": 351930.0, "north": 1425450.0}
    info = lattice(extent, 30)
    assert (info["width"], info["height"]) == (3, 3)
    x, y = pixel_centres(info, extent, 30)
    assert np.allclose(x, [351855, 351885, 351915])
    assert np.allclose(y, [1425375, 1425405, 1425435])


def test_assemble_masks_months_without_scenes():
    x = np.array([351855.0, 351885.0])
    y = np.array([1425375.0, 1425405.0])
    months = [date(2016, 1, 1), date(2016, 2, 1)]
    frames = [
        {"water": np.full((2, 2), 0.7), "trees": np.full((2, 2), 0.2), COUNT_OUT: np.full((2, 2), 4.0)},
        {"water": np.zeros((2, 2)), "trees": np.zeros((2, 2)), COUNT_OUT: np.zeros((2, 2))},
    ]
    ds = assemble(months, frames, ["water", "trees"], x, y, "EPSG:32628")
    assert ds.sizes == {"t": 2, "y": 2, "x": 2}
    assert np.allclose(ds["dw_water"].values[0], 0.7)
    assert np.allclose(ds["dw_trees"].values[0], 0.2)
    assert np.isnan(ds["dw_water"].values[1]).all()
    assert np.isnan(ds["dw_trees"].values[1]).all()
    assert np.all(ds[COUNT_OUT].values[1] == 0)
    assert ds.rio.crs.to_string() == "EPSG:32628"


def test_load_config_reads_several_bands(tmp_path):
    path = tmp_path / "dw.yaml"
    path.write_text(
        "grid: utm28_30m\naoi: {geojson: a.geojson}\n"
        "source: {collection: C, bands: [water, trees], time_start: '2016-01-01',"
        " time_end: '2016-12-31', ee_project: '1'}\n"
        "output: {dir: d}\n"
    )
    assert load_config(path)["bands"] == ["water", "trees"]


def test_load_config_rejects_unknown_band(tmp_path):
    path = tmp_path / "dw.yaml"
    path.write_text(
        "grid: utm28_30m\naoi: {geojson: a.geojson}\n"
        "source: {collection: C, bands: [lake], time_start: '2016-01-01',"
        " time_end: '2016-12-31', ee_project: '1'}\n"
        "output: {dir: d}\n"
    )
    with pytest.raises(ValueError, match="lake"):
        load_config(path)


def test_load_config_reads_nested_layout(tmp_path):
    path = tmp_path / "dw.yaml"
    path.write_text(
        "grid: utm28_30m\naoi: {geojson: a.geojson}\n"
        "source: {collection: GOOGLE/DYNAMICWORLD/V1, band: water, time_start: '2016-01-01',"
        " time_end: '2016-12-31', ee_project: '1'}\n"
        "output: {dir: data/derived/dynamic_world}\n"
    )
    cfg = load_config(path)
    assert cfg["collection"] == "GOOGLE/DYNAMICWORLD/V1"
    assert cfg["output_dir"] == "data/derived/dynamic_world"


def test_load_config_reads_project_id_from_environment(tmp_path, monkeypatch):
    path = tmp_path / "dw.yaml"
    path.write_text(
        "grid: utm28_30m\naoi: {geojson: a.geojson}\n"
        "source: {collection: C, time_start: '2016-01-01', time_end: '2016-12-31',"
        " ee_project: '${EE_PROJECT}'}\n"
        "output: {dir: d}\n"
    )
    monkeypatch.setenv("EE_PROJECT", "my-project-42")
    assert load_config(path)["ee_project"] == "my-project-42"


def test_load_config_fails_when_project_id_unset(tmp_path, monkeypatch):
    path = tmp_path / "dw.yaml"
    path.write_text(
        "grid: utm28_30m\naoi: {geojson: a.geojson}\n"
        "source: {collection: C, time_start: '2016-01-01', time_end: '2016-12-31',"
        " ee_project: '${EE_PROJECT}'}\n"
        "output: {dir: d}\n"
    )
    monkeypatch.delenv("EE_PROJECT", raising=False)
    with pytest.raises(KeyError, match="EE_PROJECT"):
        load_config(path)


def test_load_config_requires_source_keys(tmp_path):
    path = tmp_path / "dw.yaml"
    path.write_text("grid: utm28_30m\naoi: {geojson: a}\nsource: {collection: C}\n")
    with pytest.raises(KeyError, match="time_start"):
        load_config(path)
