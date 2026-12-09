from pathlib import Path

import numpy as np

from soberana_toolkit.gee.static_image import (
    _reference_grid,
    _slope,
    assemble,
    fetch_image,
    image_for_grid,
    load_config,
)

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_load_config_reads_static_image_and_mask_values(tmp_path, monkeypatch):
    monkeypatch.setenv("EE_PROJECT", "example-project")
    path = tmp_path / "deltadtm.yaml"
    path.write_text(
        "name: deltadtm\ngrid: utm28_30m\naoi: {geojson: aoi.geojson}\n"
        "source:\n  asset_id: projects/example/image\n  band: b1\n"
        "  ee_project: '${EE_PROJECT}'\n  source_window: 'static; no date published'\n"
        "  units: m\n  native_resolution: 30\n  masked_values: [30]\n"
        "processing: {resample: bilinear}\n"
        "output: {dir: data/derived/deltadtm, variable: dem, valid_mask: valid_mask}\n"
    )

    cfg = load_config(path)

    assert cfg["asset_id"] == "projects/example/image"
    assert cfg["ee_project"] == "example-project"
    assert cfg["masked_values"] == [30.0]
    assert cfg["variable"] == "dem"
    assert cfg["valid_mask"] == "valid_mask"


def test_deltadtm_example_config_loads(monkeypatch):
    monkeypatch.setenv("EE_PROJECT", "example-project")

    cfg = load_config(EXAMPLES / "config" / "datasets" / "deltadtm.yaml")

    assert cfg["asset_id"] == "projects/sat-io/open-datasets/DELTARES/deltadtm_v1-1"
    assert cfg["band"] == "b1"
    assert cfg["masked_values"] == [30.0]
    assert cfg["acquisition_date"] == "no single acquisition date published"
    assert cfg["slope_method"] == "horn"
    assert cfg["slope_variable"] == "slope_deg"


def test_reference_grid_reuses_exact_pixel_centres(tmp_path, grid):
    import rioxarray  # noqa: F401
    import xarray as xr

    path = tmp_path / "dem.nc"
    x = np.array([351885.0, 351915.0, 351945.0])
    y = np.array([1425375.0, 1425405.0])
    xr.DataArray(
        np.ones((y.size, x.size)),
        dims=("y", "x"),
        coords={"y": y, "x": x},
        name="dem",
    ).to_dataset().rio.write_crs("EPSG:32628").to_netcdf(path)

    info, target_x, target_y = _reference_grid(path, "dem", grid, 30)

    np.testing.assert_array_equal(target_x, x)
    np.testing.assert_array_equal(target_y, y)
    assert info == {
        "width": 3,
        "height": 2,
        "translate_x": 351870.0,
        "translate_y": 1425420.0,
        "scale": 30.0,
    }


def test_assemble_writes_elevation_and_coverage_mask():
    cfg = {
        "name": "deltadtm",
        "asset_id": "projects/example/image",
        "band": "b1",
        "native_resolution": 30,
        "source_window": "static; no date published",
        "acquisition_date": "no single date published",
        "provider": "Deltares",
        "citation": "Pronk et al. 2024",
        "license": "CC BY 4.0",
        "resampling": "bilinear",
        "masked_values": [30.0],
        "variable": "dem",
        "valid_mask": "valid_mask",
        "units": "m",
        "description": "Static terrain elevation.",
    }
    valid = np.array([[True, False], [True, True]])
    values = np.array([[1.0, np.nan], [3.0, 4.0]])

    result = assemble(cfg, values, valid, np.array([15.0, 45.0]), np.array([45.0, 15.0]), "EPSG:32628")

    assert result["dem"].attrs["units"] == "m"
    assert np.isnan(result["dem"].values[0, 1])
    assert result["valid_mask"].values.tolist() == [[1, 0], [1, 1]]
    assert result["valid_mask"].attrs["legend"] == "0=invalid;1=valid"
    assert result.rio.crs.to_epsg() == 32628


def test_slope_is_degrees_and_masks_edges_and_invalid_neighbours():
    x = np.arange(5) * 10.0
    y = np.arange(5) * 10.0
    elevation = np.tile(x, (y.size, 1))
    valid = np.ones(elevation.shape, dtype=bool)

    slope = _slope(elevation, valid, x, y, "horn")

    np.testing.assert_allclose(slope[1:-1, 1:-1], 45.0)
    assert np.isnan(slope[0]).all()

    valid[2, 2] = False
    masked_slope = _slope(elevation, valid, x, y, "horn")
    assert np.isnan(masked_slope[2, 2])
    assert np.isnan(masked_slope[1, 1])


def test_assemble_adds_configured_slope_layer():
    x = np.arange(5) * 10.0
    y = np.arange(5) * 10.0
    elevation = np.tile(x, (y.size, 1))
    cfg = {
        "asset_id": "projects/example/image",
        "acquisition_date": "no single date published",
        "band": "b1",
        "citation": "",
        "description": "Static terrain elevation.",
        "license": "",
        "masked_values": [],
        "native_resolution": 30,
        "provider": "",
        "resampling": "bilinear",
        "slope_method": "horn",
        "slope_variable": "slope_deg",
        "source_window": "static; no date published",
        "units": "m",
        "valid_mask": "valid_mask",
        "variable": "dem",
    }

    result = assemble(
        cfg, elevation, np.ones(elevation.shape, dtype=bool), x, y, "EPSG:32628"
    )

    assert result["slope_deg"].attrs["units"] == "degrees"
    np.testing.assert_allclose(result["slope_deg"].values[1:-1, 1:-1], 45.0)
    assert np.isnan(result["slope_deg"].values[0]).all()


def test_fetch_image_respects_earth_engine_mask_and_grid():
    class Data:
        @staticmethod
        def computePixels(request):
            assert request["fileFormat"] == "NUMPY_NDARRAY"
            assert request["grid"]["dimensions"] == {"width": 2, "height": 2}
            data = np.empty((2, 2), dtype=[("dem", "f4"), ("valid_mask", "u1")])
            data["dem"] = [[1.0, -9999.0], [3.0, 4.0]]
            data["valid_mask"] = [[1, 0], [1, 1]]
            return data

    class EE:
        data = Data()

    cfg = {"variable": "dem", "valid_mask": "valid_mask"}
    values, valid = fetch_image(
        EE(),
        object(),
        {
            "width": 2,
            "height": 2,
            "translate_x": 0,
            "translate_y": 60,
            "scale": 30,
        },
        "EPSG:32628",
        cfg,
    )

    assert valid.tolist() == [[True, True], [True, False]]
    assert values[0, 0] == 3.0
    assert values[0, 1] == 4.0
    assert np.isnan(values[1, 1])


def test_image_for_grid_masks_sentinels_before_resampling(grid):
    calls = []

    class Image:
        def __init__(self, _asset=""):
            pass

        def select(self, band):
            calls.append(("select", band))
            return self

        def mask(self):
            calls.append(("mask",))
            return self

        def neq(self, value):
            calls.append(("neq", value))
            return self

        def And(self, other):
            calls.append(("and",))
            return self

        def updateMask(self, mask):
            calls.append(("updateMask",))
            return self

        def resample(self, method):
            calls.append(("resample", method))
            return self

        def reproject(self, **kwargs):
            calls.append(("reproject", kwargs["crs"]))
            return self

        def unmask(self, value):
            calls.append(("unmask", value))
            return self

        def rename(self, name):
            calls.append(("rename", name))
            return self

        def toByte(self):
            calls.append(("toByte",))
            return self

        @staticmethod
        def cat(images):
            calls.append(("cat", len(images)))
            return images[0]

    class EE:
        pass

    EE.Image = Image

    image_for_grid(
        EE,
        {"asset_id": "asset", "band": "b1", "masked_values": [30],
         "resampling": "bilinear", "variable": "dem", "valid_mask": "valid_mask"},
        grid,
        {"translate_x": 0, "translate_y": 60},
    )

    assert calls.index(("neq", 30)) < calls.index(("resample", "bilinear"))
    assert ("rename", "dem") in calls
    assert ("rename", "valid_mask") in calls
