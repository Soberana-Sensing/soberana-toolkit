import json

import numpy as np
import pytest
import rioxarray  # noqa: F401
import xarray as xr
from pyproj import Transformer

from soberana_toolkit.hydrology.hand import build_hand_netcdf, compute_hand


@pytest.fixture
def sloping_dem():
    values = np.tile(np.array([4.0, 3.0, 2.0, 1.0]), (3, 1))
    return xr.DataArray(
        values,
        dims=("y", "x"),
        coords={"y": [2500.0, 1500.0, 500.0], "x": [500.0, 1500.0, 2500.0, 3500.0]},
        attrs={"units": "m"},
        name="dem",
    ).rio.write_crs("EPSG:32628")


def test_compute_hand_returns_d8_hand_and_diagnostics(sloping_dem):
    result = compute_hand(sloping_dem, 2.0)

    np.testing.assert_array_equal(
        result["channel_mask"].values,
        [[0, 0, 0, 1], [0, 1, 1, 1], [0, 0, 0, 0]],
    )
    np.testing.assert_allclose(
        result["HAND"].values,
        [[1, 1, 1, 0], [1, 0, 0, 0], [1, 1, 1, 0]],
    )
    assert result["HAND"].attrs["units"] == "m"
    assert result["upstream_area_km2"].max().item() == pytest.approx(12.0)
    assert result["conditioning_delta_m"].max().item() == pytest.approx(0.0)
    assert result.rio.crs.to_epsg() == 32628


def test_compute_hand_reports_filled_sinks_and_rejects_bad_threshold(sloping_dem):
    pit = sloping_dem.copy()
    pit.values[1, 2] = -2.0
    result = compute_hand(pit, 2.0)
    assert result["conditioning_delta_m"].max().item() > 0

    with pytest.raises(ValueError, match="stream_threshold_km2"):
        compute_hand(sloping_dem, 0)


def test_build_hand_netcdf_writes_browser_readable_product(tmp_path, sloping_dem):
    source = tmp_path / "dem.nc"
    target = tmp_path / "derived" / "hand.nc"
    sloping_dem.to_dataset().to_netcdf(source)

    assert build_hand_netcdf(source, "dem", target, 2.0) == target
    with xr.open_dataset(target, decode_coords="all") as result:
        assert {"HAND", "channel_mask", "upstream_area_km2", "conditioning_delta_m"} == set(
            result.data_vars
        )
        assert result["channel_mask"].attrs["legend"] == "0=not channel;1=channel"
        assert result.rio.crs.to_epsg() == 32628

    with pytest.raises(FileExistsError):
        build_hand_netcdf(source, "dem", target, 2.0)


def test_build_hand_netcdf_routes_on_buffer_then_preserves_reference_grid(
    tmp_path, sloping_dem
):
    source = tmp_path / "dem_buffer.nc"
    reference = tmp_path / "dem_aoi.nc"
    target = tmp_path / "HAND.nc"
    aoi = tmp_path / "aoi.geojson"
    sloping_dem.to_dataset().to_netcdf(source)
    sloping_dem.isel(y=[0, 1], x=[1, 2]).to_dataset().to_netcdf(reference)
    to_lonlat = Transformer.from_crs(32628, 4326, always_xy=True)
    ring = [
        to_lonlat.transform(x, y)
        for x, y in ((999, 999), (3001, 999), (3001, 3001), (999, 3001), (999, 999))
    ]
    aoi.write_text(json.dumps({
        "type": "Polygon",
        "coordinates": [ring],
    }))

    build_hand_netcdf(
        source, "dem", target, 2.0, clip_aoi=aoi,
        reference_grid=reference, reference_variable="dem",
    )

    with xr.open_dataset(target, decode_coords="all") as result:
        assert result.sizes["x"] == 2
        assert result.sizes["y"] == 2
        np.testing.assert_array_equal(result.x.values, [1500.0, 2500.0])
        np.testing.assert_array_equal(result.y.values, [1500.0, 2500.0])
        assert result.attrs["clip_aoi"] == str(aoi)
        assert result.attrs["reference_grid"] == str(reference)

    build_hand_netcdf(
        source, "dem", target, 2.0, clip_aoi=aoi,
        reference_grid=reference, reference_variable="dem", overwrite=True,
    )


def test_build_hand_netcdf_can_match_reference_grid_without_clipping(
    tmp_path, sloping_dem
):
    source = tmp_path / "dem_buffer.nc"
    reference = tmp_path / "dem_aoi.nc"
    target = tmp_path / "HAND_full.nc"
    sloping_dem.to_dataset().to_netcdf(source)
    sloping_dem.isel(y=[0, 1], x=[1, 2]).to_dataset().to_netcdf(reference)

    build_hand_netcdf(
        source, "dem", target, 2.0,
        reference_grid=reference, reference_variable="dem",
    )

    with xr.open_dataset(target, decode_coords="all") as result:
        assert result.sizes["x"] == 2
        assert result.sizes["y"] == 2
        np.testing.assert_array_equal(result.x.values, [1500.0, 2500.0])
        np.testing.assert_array_equal(result.y.values, [1500.0, 2500.0])
        assert "clip_aoi" not in result.attrs
        assert np.isfinite(result["HAND"].values).all()
