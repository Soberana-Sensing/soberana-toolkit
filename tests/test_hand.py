import numpy as np
import pytest
import rioxarray  # noqa: F401
import xarray as xr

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
        result["hand_m"].values,
        [[1, 1, 1, 0], [1, 0, 0, 0], [1, 1, 1, 0]],
    )
    assert result["hand_m"].attrs["units"] == "m"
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
        assert {"hand_m", "channel_mask", "upstream_area_km2", "conditioning_delta_m"} == set(
            result.data_vars
        )
        assert result["channel_mask"].attrs["legend"] == "0=not channel;1=channel"
        assert result.rio.crs.to_epsg() == 32628

    with pytest.raises(FileExistsError):
        build_hand_netcdf(source, "dem", target, 2.0)
