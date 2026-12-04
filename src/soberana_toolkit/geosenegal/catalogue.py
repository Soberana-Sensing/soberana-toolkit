"""Read GeoSenegal shapefiles in place from their raw zip archives.

Needs the ``geosenegal`` extra. Nothing is extracted: geopandas reads through ``zip://``.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import geopandas as gpd


def shapefiles(zip_path: Path) -> list[str]:
    """Member paths of every shapefile in the archive, without macOS resource-fork files."""
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
    return sorted(
        name
        for name in names
        if name.lower().endswith(".shp")
        and not name.startswith("__MACOSX/")
        and not name.rsplit("/", 1)[-1].startswith("._")
    )


def read_shapefile(zip_path: Path, member: str) -> gpd.GeoDataFrame:
    """Read one shapefile member of a zip archive."""
    return gpd.read_file(f"zip://{Path(zip_path)}!{member}")
