import pytest

gpd = pytest.importorskip("geopandas")
shapely_geometry = pytest.importorskip("shapely.geometry")
pytest.importorskip("plotly")

from soberana_toolkit.geosenegal.vectors import VectorLayer, vector_figure


def _polygons():
    return gpd.GeoDataFrame(
        {"NOM": ["Savane", "Mangrove", "Savane"]},
        geometry=[
            shapely_geometry.box(0, 0, 10, 10),
            shapely_geometry.box(20, 0, 30, 10),
            shapely_geometry.box(900, 900, 910, 910),
        ],
        crs="EPSG:32628",
    )


def test_categorical_layer_gets_one_trace_per_class_with_bilingual_label():
    layer = VectorLayer(
        name="occsol 2015", gdf=_polygons(), kind="polygon", date="2015",
        column="NOM", labels={"Savane": "Savane (savanna)", "Mangrove": "Mangrove (mangrove)"},
    )
    figure = vector_figure([layer], bbox=(-1, -1, 100, 100), title="t")
    names = [trace.name for trace in figure.data]
    assert sorted(names) == ["Mangrove (mangrove) · 2015", "Savane (savanna) · 2015"]


def test_layer_is_clipped_to_bbox():
    layer = VectorLayer(
        name="occsol 2015", gdf=_polygons(), kind="polygon", date="2015",
        column="NOM", labels={"Savane": "Savane (savanna)", "Mangrove": "Mangrove (mangrove)"},
    )
    figure = vector_figure([layer], bbox=(-1, -1, 100, 100), title="t")
    xs = [x for trace in figure.data for x in trace.x if x is not None]
    assert max(xs) <= 30


def test_unlabelled_column_value_fails_loudly():
    layer = VectorLayer(
        name="occsol 2015", gdf=_polygons(), kind="polygon", date="2015",
        column="NOM", labels={"Savane": "Savane (savanna)"},
    )
    with pytest.raises(KeyError):
        vector_figure([layer], bbox=(-1, -1, 100, 100), title="t")


def test_points_and_lines_get_single_trace_with_date_in_name():
    points = gpd.GeoDataFrame(
        geometry=[shapely_geometry.Point(5, 5), shapely_geometry.Point(7, 7)], crs="EPSG:32628"
    )
    lines = gpd.GeoDataFrame(
        geometry=[shapely_geometry.LineString([(0, 0), (50, 50)])], crs="EPSG:32628"
    )
    figure = vector_figure(
        [
            VectorLayer(name="boreholes", gdf=points, kind="point", date="2007"),
            VectorLayer(name="rivers", gdf=lines, kind="line", date="no date published"),
        ],
        bbox=(-1, -1, 100, 100),
        title="t",
    )
    assert [trace.name for trace in figure.data] == [
        "boreholes (2007)", "rivers (no date published)",
    ]
    assert figure.data[0].mode == "markers"
    assert figure.data[1].mode == "lines"


def test_layer_from_config_reads_archive_and_labels_aquifers(tmp_path):
    import json
    import zipfile

    from soberana_toolkit.geosenegal.vectors import aoi_bounds, layer_from_config

    src = tmp_path / "src"
    src.mkdir()
    gpd.GeoDataFrame(
        {"NOM": ["p1", "p2"], "NAPPES": ["Maastrichtien", "Eocene"]},
        geometry=[shapely_geometry.Point(-16.3, 12.9), shapely_geometry.Point(-16.2, 12.95)],
        crs="EPSG:4326",
    ).to_file(src / "forages.shp")
    archive = tmp_path / "ressources.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for part in src.iterdir():
            z.write(part, f"RESSOURCES EN EAU/{part.name}")
    cfg = {
        "name": "boreholes", "kind": "point", "date": "2007",
        "source": {"archive": "ressources.zip", "member": "RESSOURCES EN EAU/forages.shp"},
        "legend": {"column": "NAPPES", "table": "aquifer"},
    }
    layer = layer_from_config(cfg, tmp_path)
    assert layer.gdf.crs.to_epsg() == 32628
    assert layer.labels["Maastrichtien"] == "Maastrichtien (Maastrichtian)"
    assert layer.column == "NAPPES"

    aoi = tmp_path / "aoi.geojson"
    aoi.write_text(json.dumps({
        "type": "Feature", "properties": {},
        "geometry": {"type": "Polygon", "coordinates": [[
            [-16.4, 12.85], [-16.2, 12.85], [-16.2, 13.0], [-16.4, 13.0], [-16.4, 12.85]]]},
    }))
    minx, miny, maxx, maxy = aoi_bounds(aoi)
    assert 300000 < minx < maxx < 400000 and 1400000 < miny < maxy < 1500000
