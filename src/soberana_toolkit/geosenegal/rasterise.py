"""Burn categorical GeoSenegal polygons onto a named grid, as NetCDF the browser can read."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import rioxarray  # noqa: F401
import xarray as xr
from rasterio.features import rasterize
from rasterio.transform import from_origin

from soberana_toolkit.grid import Grid, snap_extent


def rasterise_classes(
    gdf: gpd.GeoDataFrame,
    grid: Grid,
    bbox: tuple[float, float, float, float],
    column: str,
    codes: dict[str, int],
    labels: dict[int, str],
    variable: str,
) -> xr.Dataset:
    """Rasterise polygons by class onto ``grid``, clipped to an EPSG:4326 ``bbox``.

    Pixels outside every polygon are NaN. Every value in ``column`` must appear in ``codes``,
    so an unmapped class fails loudly instead of becoming a hole.
    """
    gdf = gdf.to_crs(grid.crs_label)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    gdf["geometry"] = gdf.geometry.make_valid()
    unknown = sorted(set(gdf[column]) - set(codes))
    if unknown:
        raise KeyError(f"no code for {column} values {unknown}")

    extent = snap_extent(bbox, grid)
    r = grid.resolution
    width = round((extent["east"] - extent["west"]) / r)
    height = round((extent["north"] - extent["south"]) / r)
    transform = from_origin(extent["west"], extent["north"], r, r)
    shapes = [(geom, codes[name]) for geom, name in zip(gdf.geometry, gdf[column])]
    burned = rasterize(
        shapes, out_shape=(height, width), transform=transform, fill=-1, dtype="int16"
    )

    values = np.where(burned < 0, np.nan, burned).astype("float32")[::-1]
    x = extent["west"] + (np.arange(width) + 0.5) * r
    y = extent["south"] + (np.arange(height) + 0.5) * r
    ds = xr.Dataset(
        {variable: (("y", "x"), values)},
        coords={"x": x, "y": y, "crs": grid.crs},
    )
    ds[variable].attrs = {
        "long_name": variable,
        "legend": ";".join(f"{code}={label}" for code, label in sorted(labels.items())),
    }
    return ds.rio.write_crs(grid.crs, grid_mapping_name="crs")
