# GeoSenegal vector helpers

`soberana_toolkit.geosenegal` contains reusable helpers for reading shapefiles inside downloaded
ZIP archives, bilingual source legends, and polygon-to-raster conversion. It does not download
GeoSenegal data, choose a project's class mapping, or prescribe project-specific archive/member
names.

## Read shapefiles without extracting archives

Install the optional `geosenegal` extra (`geopandas` and `pyogrio`). `shapefiles(zip_path)` lists
`.shp` members while ignoring macOS resource-fork entries; `read_shapefile(zip_path, member)`
reads one member through GDAL's `zip://` filesystem. This keeps the original ZIP under the
consuming project's raw-data directory.

```python
from pathlib import Path
from soberana_toolkit.geosenegal.catalogue import read_shapefile, shapefiles

archive = Path("data/raw/geosenegal/occsol_2020.zip")
members = shapefiles(archive)
polygons = read_shapefile(archive, members[0])
```

This example refers to Géo Sénégal OCCSOL reference year 2020; its acquisition date is not
published. Projects should select a known member by name when archives contain multiple layers.

## Bilingual legends

`OCCSOL` maps French class names to English names. `bilingual(term, table)` returns
`French (English)` and raises `KeyError` if the legend has no translation. Keep source labels
separate from canonical model taxonomies: source code/label semantics are preserved in the
raster legend, while a classifier may map a subset to project-defined canonical classes.

## Burn polygons onto a grid

`rasterise_classes()`:

1. Reprojects geometries to the target grid CRS and repairs invalid shapes.
2. Rejects any source category absent from the supplied `codes` mapping.
3. Snaps the AOI bounding box outward to the grid lattice.
4. Burns integer codes into a raster using Rasterio's default centre-based pixel rule.
5. Leaves cells outside all polygons as NaN and writes a sorted `code=label` legend attribute.

It does not rasterize a fractional cover, resolve map-scale uncertainty, or infer class probability.
Where polygons overlap, Rasterio's default replace behaviour means later shapes in the input order
can replace earlier burns; clean or explicitly order the source geometry if that matters.

## Minimal project-side pattern

The consuming project supplies source fields, code mapping, date-labelled source, AOI, and grid:

```python
from soberana_toolkit.geosenegal.legend import OCCSOL, bilingual
from soberana_toolkit.geosenegal.rasterise import rasterise_classes
from soberana_toolkit.grid import geojson_bbox, load_grid

grid = load_grid("utm28_30m", directory="config/grids")
codes = {"Savane": 1, "Culture pluviale": 3, "Cours d'eau": 4}
labels = {code: bilingual(name, OCCSOL) for name, code in codes.items()}
result = rasterise_classes(
    polygons,
    grid,
    geojson_bbox(aoi_geojson),
    column="NOM",
    codes=codes,
    labels=labels,
    variable="occsol",
)
```

The result is a project-specific NetCDF write step. Record its reference year and date status in
the project's `run_metadata.json` and data registry. For the Géo Sénégal OCCSOL reference maps,
the example years are 2015 and 2020 and no acquisition date is published.

See [Running in projects](using-in-projects.md#geosenegal-polygon-rasterisation) and
[Configuration](configuration.md).
