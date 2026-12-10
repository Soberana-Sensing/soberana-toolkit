import numpy as np
import pytest
import xarray as xr

from soberana_toolkit.classification.spectral_rules import (
    LEGEND,
    abdikerimova2026_spectral_classes,
)


def _index(values, name):
    return xr.DataArray(
        np.asarray(values, dtype=np.float32).reshape(1, 1, -1),
        dims=("t", "y", "x"),
        coords={
            "t": np.array(["2024-06-01"], dtype="datetime64[D]"),
            "y": [10.0],
            "x": np.arange(len(values), dtype=float),
        },
        name=name,
    )


def test_abdikerimova_rules_assign_three_proxy_classes():
    result = abdikerimova2026_spectral_classes(
        _index([0.10, 0.10, 0.40, 0.40], "NDVI"),
        _index([0.21, 0.20, -0.01, 0.01], "BSI"),
        _index([-0.11, -0.01, -0.05, -0.06], "NDMI"),
    )

    np.testing.assert_array_equal(result.values, [[[2, 3, 1, 0]]])
    assert result.name == "class"
    assert result.attrs["legend"] == LEGEND


def test_abdikerimova_rules_leave_unmatched_and_missing_pixels_zero():
    result = abdikerimova2026_spectral_classes(
        _index([0.20, np.nan, 0.25], "NDVI"),
        _index([-0.10, 0.3, 0.25], "BSI"),
        _index([-0.02, -0.2, -0.2], "NDMI"),
    )

    np.testing.assert_array_equal(result.values, [[[0, 0, 0]]])


def test_abdikerimova_rules_require_exact_coordinates():
    ndvi = _index([0.1], "NDVI")
    bsi = _index([0.3], "BSI").assign_coords(x=[11.0])
    ndmi = _index([-0.2], "NDMI")

    with pytest.raises(ValueError, match="join='exact'"):
        abdikerimova2026_spectral_classes(ndvi, bsi, ndmi)
