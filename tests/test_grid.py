import pytest

from soberana_toolkit.grid import grids_dir, load_grid, parse_crs


def test_load_grid_reads_epsg_as_int(tmp_path):
    path = tmp_path / "g.yaml"
    path.write_text(
        "name: g\ncrs: EPSG:32628\nresolution: 30\n"
        "resolution_policy: native_or_grid\nalign: upper-left\n"
    )
    grid = load_grid(path)
    assert grid.crs == 32628
    assert grid.crs_label == "EPSG:32628"
    assert grid.resolution == 30
    assert grid.expected_pixel_size(None) == 30


def test_expected_pixel_size_never_shrinks(tmp_path):
    path = tmp_path / "g.yaml"
    path.write_text(
        "name: g\ncrs: EPSG:32628\nresolution: 30\n"
        "resolution_policy: native_or_grid\nalign: upper-left\n"
    )
    grid = load_grid(path)
    assert grid.expected_pixel_size(10) == 30   # finer source is coarsened to the grid
    assert grid.expected_pixel_size(20) == 30
    assert grid.expected_pixel_size(100) == 100  # coarser source keeps native resolution


def test_locked_grid_file_hashes(tmp_path):
    path = tmp_path / "g.yaml"
    path.write_text(
        "name: g\ncrs: EPSG:32628\nresolution: 30\n"
        "resolution_policy: native_or_grid\nalign: upper-left\n"
    )
    assert len(load_grid(path).sha256()) == 64


@pytest.mark.parametrize("crs,expected", [("EPSG:4326", 4326), (32628, 32628), ("PROJCS[...]", "PROJCS[...]")])
def test_parse_crs(crs, expected):
    assert parse_crs(crs) == expected


def test_bad_grid_rejected(tmp_path):
    path = tmp_path / "g.yaml"
    path.write_text("name: g\ncrs: EPSG:32628\nresolution: 0\n")
    with pytest.raises(ValueError):
        load_grid(path)


def test_unknown_grid_name_raises():
    with pytest.raises(FileNotFoundError):
        load_grid("no_such_grid")


@pytest.mark.parametrize("crs", ["", None])
def test_parse_crs_requires_a_value(crs):
    with pytest.raises(ValueError, match="required"):
        parse_crs(crs)


def test_parse_crs_rejects_non_numeric_epsg():
    with pytest.raises(ValueError, match="not a valid EPSG code"):
        parse_crs("EPSG:utm28")


def test_parse_crs_accepts_lowercase_epsg_prefix():
    assert parse_crs("epsg:32628") == 32628


def test_wkt_crs_is_labelled_verbatim(write_grid):
    wkt = 'PROJCS["custom"]'
    grid = load_grid(write_grid(crs=f"'{wkt}'"))
    assert grid.crs == wkt
    assert grid.crs_label == wkt


def test_missing_keys_are_named(write_grid):
    path = write_grid(text="name: g\ncrs: EPSG:32628\n")
    expected = r"missing keys \['align', 'resolution', 'resolution_policy'\]"
    with pytest.raises(ValueError, match=expected):
        load_grid(path)


def test_empty_grid_file_reports_missing_keys(write_grid):
    with pytest.raises(ValueError, match="missing keys"):
        load_grid(write_grid(text=""))


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"resolution_policy": "native_or_gird"}, "resolution_policy 'native_or_gird'"),
        ({"align": "centre"}, "align 'centre'"),
        ({"resolution": -30}, "resolution must be positive"),
    ],
)
def test_invalid_values_rejected(write_grid, override, message):
    with pytest.raises(ValueError, match=message):
        load_grid(write_grid(**override))


def test_load_grid_by_name_from_directory(write_grid, tmp_path):
    directory = tmp_path / "grids"
    write_grid("utm28_30m", directory=directory)
    grid = load_grid("utm28_30m", directory=directory)
    assert grid.name == "utm28_30m"
    assert grid.path == directory / "utm28_30m.yaml"


def test_load_grid_by_name_uses_project_config_dir(write_grid, tmp_path, monkeypatch):
    write_grid("utm28_30m", directory=tmp_path / "config" / "grids")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SOBERANA_TOOLKIT_GRIDS", raising=False)
    assert load_grid("utm28_30m").resolution == 30


def test_grids_dir_can_be_overridden_by_environment(write_grid, tmp_path, monkeypatch):
    directory = tmp_path / "elsewhere"
    write_grid("utm28_30m", directory=directory)
    monkeypatch.setenv("SOBERANA_TOOLKIT_GRIDS", str(directory))
    assert grids_dir() == directory
    assert load_grid("utm28_30m").path == directory / "utm28_30m.yaml"


def test_load_grid_accepts_yml_suffix(tmp_path):
    path = tmp_path / "g.yml"
    path.write_text(
        "name: g\ncrs: EPSG:4326\nresolution: 0.001\n"
        "resolution_policy: native_or_grid\nalign: lower-right\n"
    )
    grid = load_grid(path)
    assert grid.crs == 4326
    assert grid.align == "lower-right"


def test_sha256_changes_with_grid_definition(write_grid):
    path = write_grid()
    before = load_grid(path).sha256()
    path.write_text(path.read_text().replace("resolution: 30", "resolution: 60"))
    after = load_grid(path).sha256()
    assert before != after


def test_grid_is_immutable(grid):
    with pytest.raises(AttributeError):
        grid.resolution = 10  # type: ignore[misc]


def test_snap_extent_lands_on_whole_pixels_in_grid_crs(tmp_path):
    from pyproj import Transformer

    from soberana_toolkit.grid import snap_extent

    path = tmp_path / "g.yaml"
    path.write_text(
        "name: g\ncrs: EPSG:32628\nresolution: 30\n"
        "resolution_policy: native_or_grid\nalign: upper-left\n"
    )
    grid = load_grid(path)
    bbox = (-6.5, 38.2, -6.3, 38.4)
    extent = snap_extent(bbox, grid)
    assert extent["crs"] == "EPSG:32628"
    for key in ("west", "south", "east", "north"):
        assert extent[key] % 30 == 0
    x0, y0, x1, y1 = Transformer.from_crs("EPSG:4326", 32628, always_xy=True).transform_bounds(*bbox)
    assert extent["west"] <= x0 and extent["east"] >= x1
    assert extent["south"] <= y0 and extent["north"] >= y1
    assert extent["east"] - extent["west"] < (x1 - x0) + 60


def test_fixed_grid_extent_is_returned_for_contained_aoi(write_grid):
    from pyproj import Transformer

    from soberana_toolkit.grid import snap_extent

    grid = load_grid(write_grid(
        text=(
            "name: g\ncrs: EPSG:32628\nresolution: 30\n"
            "resolution_policy: grid_only\nalign: upper-left\n"
            "extent: {west: 351840, south: 1425360, east: 362460, north: 1434570}\n"
        )
    ))
    inverse = Transformer.from_crs(32628, 4326, always_xy=True)
    west, south = inverse.transform(351900, 1425420)
    east, north = inverse.transform(362400, 1434480)
    extent = snap_extent((west, south, east, north), grid)
    assert extent == {
        "west": 351840.0, "south": 1425360.0, "east": 362460.0,
        "north": 1434570.0, "crs": "EPSG:32628",
    }


def test_fixed_grid_coordinates_have_expected_shape(write_grid):
    grid = load_grid(write_grid(
        text=(
            "name: g\ncrs: EPSG:32628\nresolution: 30\n"
            "resolution_policy: grid_only\nalign: upper-left\n"
            "extent: {west: 351840, south: 1425360, east: 362460, north: 1434570}\n"
        )
    ))
    x, y = grid.coordinates()
    assert x.shape == (354,)
    assert y.shape == (307,)
    assert (x[0], x[-1], y[0], y[-1]) == (351855, 362445, 1425375, 1434555)


def test_fixed_extent_requires_grid_only_policy(write_grid):
    with pytest.raises(ValueError, match="fixed extent requires resolution_policy 'grid_only'"):
        load_grid(write_grid(
            text=(
                "name: g\ncrs: EPSG:32628\nresolution: 30\n"
                "resolution_policy: native_or_grid\nalign: upper-left\n"
                "extent: {west: 0, south: 0, east: 90, north: 90}\n"
            )
        ))


def test_snap_extent_is_identical_for_identical_aoi(tmp_path):
    from soberana_toolkit.grid import snap_extent

    path = tmp_path / "g.yaml"
    path.write_text(
        "name: g\ncrs: EPSG:32628\nresolution: 30\n"
        "resolution_policy: native_or_grid\nalign: upper-left\n"
    )
    grid = load_grid(path)
    bbox = (-6.45, 38.21, -6.33, 38.37)
    assert snap_extent(bbox, grid) == snap_extent(bbox, grid)


def test_geojson_bbox_handles_feature_collection():
    from soberana_toolkit.grid import geojson_bbox

    gj = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [1.0, 2.0]}},
            {"type": "Feature", "geometry": {"type": "Polygon",
                "coordinates": [[[0.0, 1.0], [3.0, 1.0], [3.0, 4.0], [0.0, 4.0], [0.0, 1.0]]]}},
        ],
    }
    assert geojson_bbox(gj) == (0.0, 1.0, 3.0, 4.0)


def test_snap_to_lattice_aligns_offset_products():
    import numpy as np
    import xarray as xr

    from soberana_toolkit.grid import snap_to_lattice

    def product(x0, y0):
        x = x0 + 30.0 * np.arange(10)
        y = y0 - 30.0 * np.arange(8)
        return xr.Dataset({"v": (("y", "x"), np.arange(80.0).reshape(8, 10))}, coords={"x": x, "y": y})

    s2 = snap_to_lattice(product(351855.0, 1434545.0), 30)
    s1 = snap_to_lattice(product(351875.0, 1434555.0), 30)
    shared_x = np.intersect1d(s1.x.values, s2.x.values)
    shared_y = np.intersect1d(s1.y.values, s2.y.values)
    assert shared_x.size >= 8 and shared_y.size >= 6
    assert np.all((s2.x.values / 30 - 0.5) % 1 == 0)
    assert np.all((s2.y.values / 30 - 0.5) % 1 == 0)
    assert np.isfinite(s1.v.values).all()
    assert np.isfinite(s2.v.values).all()


def test_snap_to_lattice_reindexes_to_fixed_extent():
    import numpy as np
    import xarray as xr

    from soberana_toolkit.grid import snap_to_lattice

    extent = {"west": 0.0, "south": 0.0, "east": 90.0, "north": 90.0}
    x = 15.0 + 30.0 * np.arange(2)
    y = 15.0 + 30.0 * np.arange(2)
    source = xr.Dataset(
        {"v": (("y", "x"), np.ones((2, 2)))},
        coords={"x": x, "y": y},
    )
    aligned = snap_to_lattice(source, 30, extent)
    np.testing.assert_array_equal(aligned.x, [15, 45, 75])
    np.testing.assert_array_equal(aligned.y, [15, 45, 75])
    assert np.isnan(aligned.v.values[-1]).all()


def test_reproject_to_grid_sets_exact_coordinates_and_keeps_time(write_grid):
    import numpy as np
    import rioxarray  # noqa: F401
    import xarray as xr

    from soberana_toolkit.grid import reproject_to_grid

    grid = load_grid(write_grid(
        text=(
            "name: g\ncrs: EPSG:32628\nresolution: 30\n"
            "resolution_policy: grid_only\nalign: upper-left\n"
            "extent: {west: 0, south: 0, east: 90, north: 90}\n"
        )
    ))
    source = xr.Dataset(
        {"v": (("t", "lat", "lon"), np.ones((2, 2, 2), dtype="float32"))},
        coords={
            "t": np.array(["2020-01-01", "2020-02-01"], dtype="datetime64[ns]"),
            "lon": [15.0, 45.0],
            "lat": [15.0, 45.0],
        },
    ).rio.write_crs("EPSG:32628")

    aligned = reproject_to_grid(source, grid, resampling="near")

    assert aligned.sizes == {"t": 2, "y": 3, "x": 3}
    assert "lon" not in aligned.coords and "lat" not in aligned.coords
    np.testing.assert_array_equal(aligned.x, [15, 45, 75])
    np.testing.assert_array_equal(aligned.y, [15, 45, 75])
    assert np.isfinite(aligned.v.values[:, :2, :2]).all()
    assert np.isnan(aligned.v.values[:, 2, :]).all()
    assert aligned.rio.crs.to_epsg() == 32628


def test_reproject_to_grid_drops_stale_grid_mapping_metadata(write_grid):
    import numpy as np
    import rioxarray  # noqa: F401
    import xarray as xr

    from soberana_toolkit.grid import reproject_to_grid

    grid = load_grid(write_grid(
        text=(
            "name: g\ncrs: EPSG:32628\nresolution: 30\n"
            "resolution_policy: grid_only\nalign: upper-left\n"
            "extent: {west: 0, south: 0, east: 90, north: 90}\n"
        )
    ))
    source = xr.Dataset(
        {"v": (("y", "x"), np.ones((2, 2), dtype="float32"))},
        coords={"x": [15.0, 45.0], "y": [15.0, 45.0]},
    ).rio.write_crs("EPSG:32628")
    source["spatial_ref"].attrs["GeoTransform"] = "0 30 0 0 0 30"

    aligned = reproject_to_grid(source, grid, resampling="near")

    assert "spatial_ref" not in aligned.coords
    assert aligned.rio.transform().a == 30.0


def test_load_raster_lattice_preserves_reference_coordinates(tmp_path):
    import numpy as np
    import rioxarray  # noqa: F401
    import xarray as xr

    from soberana_toolkit.grid import load_raster_lattice

    path = tmp_path / "dem.nc"
    x = np.array([351885.0, 351915.0, 351945.0])
    y = np.array([1425375.0, 1425405.0])
    xr.DataArray(
        np.ones((y.size, x.size)),
        dims=("y", "x"),
        coords={"y": y, "x": x},
        name="dem",
    ).to_dataset().rio.write_crs("EPSG:32628").to_netcdf(path)

    lattice = load_raster_lattice(path, "dem")

    assert lattice.x_name == "x"
    assert lattice.y_name == "y"
    np.testing.assert_array_equal(lattice.x, x)
    np.testing.assert_array_equal(lattice.y, y)
    assert lattice.crs.to_epsg() == 32628


def test_load_raster_lattice_requires_variable_when_reference_has_several_rasters(tmp_path):
    import numpy as np
    import rioxarray  # noqa: F401
    import xarray as xr

    from soberana_toolkit.grid import load_raster_lattice

    coords = {"y": [1425375.0, 1425405.0], "x": [351885.0, 351915.0]}
    dataset = xr.Dataset(
        {
            "dem": (("y", "x"), np.ones((2, 2))),
            "slope": (("y", "x"), np.ones((2, 2))),
        },
        coords=coords,
    ).rio.write_crs("EPSG:32628")
    path = tmp_path / "products.nc"
    dataset.to_netcdf(path)

    with pytest.raises(ValueError, match="specify variable"):
        load_raster_lattice(path)

    assert load_raster_lattice(path, "dem").crs.to_epsg() == 32628
