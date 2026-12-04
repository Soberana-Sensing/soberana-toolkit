import zipfile

import pytest

gpd = pytest.importorskip("geopandas")
shapely_geometry = pytest.importorskip("shapely.geometry")

from soberana_toolkit.geosenegal.catalogue import read_shapefile, shapefiles


@pytest.fixture
def archive(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    gdf = gpd.GeoDataFrame(
        {"NOM": ["Savane", "Mangrove"]},
        geometry=[shapely_geometry.Point(0, 0), shapely_geometry.Point(1, 1)],
        crs="EPSG:32628",
    )
    gdf.to_file(src / "occ.shp")
    zip_path = tmp_path / "data.zip"
    with zipfile.ZipFile(zip_path, "w") as z:
        for part in src.iterdir():
            z.write(part, f"RESSOURCES EN EAU/{part.name}")
        z.writestr("__MACOSX/RESSOURCES EN EAU/._occ.shp", b"")
        z.writestr("__MACOSX/._occ.shp", b"")
    return zip_path


def test_shapefiles_skips_macos_metadata(archive):
    assert shapefiles(archive) == ["RESSOURCES EN EAU/occ.shp"]


def test_read_shapefile_reads_member_in_place(archive):
    gdf = read_shapefile(archive, "RESSOURCES EN EAU/occ.shp")
    assert list(gdf["NOM"]) == ["Savane", "Mangrove"]
    assert gdf.crs.to_epsg() == 32628
