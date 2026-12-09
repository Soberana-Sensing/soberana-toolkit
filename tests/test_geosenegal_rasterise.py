import numpy as np
import pytest

gpd = pytest.importorskip("geopandas")
shapely_geometry = pytest.importorskip("shapely.geometry")
pyproj = pytest.importorskip("pyproj")

from soberana_toolkit.geosenegal.rasterise import rasterise_classes
from soberana_toolkit.grid import Grid

GRID = Grid(
    name="utm28_30m", crs=32628, resolution=30, policy="native_or_grid",
    align="upper-left", path=None,
)


def _bbox_4326(x0, y0, x1, y1):
    to_ll = pyproj.Transformer.from_crs(32628, 4326, always_xy=True)
    lons, lats = to_ll.transform([x0, x1, x0, x1], [y0, y0, y1, y1])
    return min(lons), min(lats), max(lons), max(lats)


def test_rasterise_burns_class_codes_and_leaves_gaps_nan():
    square = shapely_geometry.box(300000, 1400000, 300090, 1400090)
    gdf = gpd.GeoDataFrame({"NOM": ["Savane"]}, geometry=[square], crs="EPSG:32628")
    ds = rasterise_classes(
        gdf, GRID, _bbox_4326(299900, 1399900, 300200, 1400200),
        column="NOM", codes={"Savane": 3}, labels={3: "Savane (savanna)"}, variable="landcover",
    )
    values = ds["landcover"].values
    assert np.isin(values[~np.isnan(values)], [3]).all()
    assert np.isnan(values).any() and (values == 3).any()
    assert ds["x"].values[0] <= 299900 + 30 and ds["x"].values[-1] >= 300200 - 30
    assert ds["landcover"].attrs["legend"] == "3=Savane (savanna)"
    assert ds.rio.crs.to_epsg() == 32628


def test_rasterise_pixel_centres_sit_on_grid_lattice():
    square = shapely_geometry.box(300000, 1400000, 300090, 1400090)
    gdf = gpd.GeoDataFrame({"NOM": ["Savane"]}, geometry=[square], crs="EPSG:32628")
    ds = rasterise_classes(
        gdf, GRID, _bbox_4326(299900, 1399900, 300200, 1400200),
        column="NOM", codes={"Savane": 1}, labels={1: "Savane"}, variable="landcover",
    )
    assert np.allclose(np.diff(ds["x"].values), 30)
    assert np.allclose((ds["x"].values - 15) % 30, 0)


def test_rasterise_rejects_unmapped_class():
    square = shapely_geometry.box(300000, 1400000, 300090, 1400090)
    gdf = gpd.GeoDataFrame({"NOM": ["Inconnu"]}, geometry=[square], crs="EPSG:32628")
    with pytest.raises(KeyError):
        rasterise_classes(
            gdf, GRID, _bbox_4326(299900, 1399900, 300200, 1400200),
            column="NOM", codes={"Savane": 1}, labels={1: "Savane"}, variable="landcover",
        )
