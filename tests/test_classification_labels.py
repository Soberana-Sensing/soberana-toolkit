import numpy as np
import pytest
import xarray as xr

from soberana_toolkit.classification.labels import canonical_labels, label_points
from soberana_toolkit.classification.taxonomy import TAXONOMY_V1


def _write_labels(path):
    values = np.array([[1, 6, 7], [3, 0, 12]], dtype=np.float32)
    dataset = xr.Dataset(
        {"occsol": (("y", "x"), values)},
        coords={"y": [100.0, 130.0], "x": [200.0, 230.0, 260.0]},
    )
    dataset.to_netcdf(path)


def test_canonical_labels_map_codes_and_keep_coordinates(tmp_path):
    path = tmp_path / "occsol.nc"
    _write_labels(path)

    labels = canonical_labels(
        path, variable="occsol", taxonomy=TAXONOMY_V1, source="geosenegal_occsol"
    )

    np.testing.assert_array_equal(labels.values, [[1, 3, 4], [2, 0, 0]])
    np.testing.assert_array_equal(labels["x"].values, [200.0, 230.0, 260.0])
    assert labels.attrs["taxonomy_version"] == "v1"
    assert labels.attrs["unmapped_code"] == 0


def test_label_points_return_only_mapped_cells(tmp_path):
    path = tmp_path / "occsol.nc"
    _write_labels(path)
    labels = canonical_labels(
        path, variable="occsol", taxonomy=TAXONOMY_V1, source="geosenegal_occsol"
    )

    points = label_points(labels)

    assert points.code.tolist() == [1, 3, 4, 2]
    assert points.x.tolist() == [200.0, 230.0, 260.0, 200.0]
    assert points.y.tolist() == [100.0, 100.0, 100.0, 130.0]
    assert points.counts == {1: 1, 2: 1, 3: 1, 4: 1}


def test_label_points_reject_non_spatial_rasters():
    with pytest.raises(ValueError):
        label_points(xr.DataArray(np.ones((2, 2, 2)), dims=("t", "y", "x")))
