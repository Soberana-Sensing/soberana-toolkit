import json

import numpy as np
import pytest
import rioxarray  # noqa: F401
import xarray as xr
import yaml

from soberana_toolkit.grid import load_grid
from soberana_toolkit.products import check_grid, write_product


def _grid(tmp_path, resolution=30.0):
    directory = tmp_path / "grids"
    directory.mkdir(exist_ok=True)
    (directory / "test_grid.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "test_grid",
                "crs": "EPSG:32628",
                "resolution": resolution,
                "resolution_policy": "native_or_grid",
                "align": "upper-left",
            }
        )
    )
    return load_grid("test_grid", directory=directory)


def _raster(values, *, crs="EPSG:32628", spacing=30.0):
    values = np.asarray(values, dtype=float)
    y, x = values.shape
    return xr.DataArray(
        values,
        dims=("y", "x"),
        coords={
            "y": 1000.0 - np.arange(y) * spacing,
            "x": 500000.0 + np.arange(x) * spacing,
        },
        name="value",
    ).rio.write_crs(crs)


def test_check_grid_accepts_matching_raster(tmp_path):
    grid = _grid(tmp_path)
    check_grid(_raster(np.ones((2, 3))), grid, "test.nc")


def test_check_grid_rejects_crs_and_resolution_mismatch(tmp_path):
    grid = _grid(tmp_path)
    with pytest.raises(ValueError, match="does not match grid"):
        check_grid(_raster(np.ones((2, 3)), crs="EPSG:4326"), grid, "test.nc")
    with pytest.raises(ValueError, match="pixel size does not match"):
        check_grid(_raster(np.ones((2, 3)), spacing=10.0), grid, "test.nc")


def test_write_product_roundtrip_and_metadata(tmp_path):
    dataset = _raster([[1.0, 2.0]]).to_dataset()
    output = tmp_path / "nested" / "product.nc"

    result = write_product(dataset, output, {"name": "demo", "n": 2})

    assert result == output
    with xr.open_dataset(output, decode_coords="all") as reopened:
        np.testing.assert_allclose(reopened["value"].values, [[1.0, 2.0]])
    metadata = json.loads((output.parent / "run_metadata.json").read_text())
    assert metadata == {"name": "demo", "n": 2}


def test_write_product_without_metadata_writes_no_sidecar(tmp_path):
    dataset = _raster([[1.0]]).to_dataset()
    output = tmp_path / "bare.nc"

    write_product(dataset, output, None)

    assert output.is_file()
    assert not (output.parent / "run_metadata.json").exists()
