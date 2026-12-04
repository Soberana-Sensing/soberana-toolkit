"""Plot GeoSenegal vector layers with plotly, in the grid CRS, clipped to a bbox."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import plotly.colors
import plotly.graph_objects as go
from pyproj import Transformer
from shapely.geometry import LineString, MultiLineString, MultiPoint, MultiPolygon, Point, Polygon

from soberana_toolkit.geosenegal.catalogue import read_shapefile
from soberana_toolkit.geosenegal.legend import AQUIFER, OCCSOL, bilingual
from soberana_toolkit.grid import geojson_bbox

LEGENDS = {"aquifer": AQUIFER, "occsol": OCCSOL}


@dataclass(frozen=True)
class VectorLayer:
    name: str
    gdf: gpd.GeoDataFrame
    kind: str  # "point", "line" or "polygon"
    date: str
    column: str | None = None
    labels: dict[str, str] | None = None
    color: str = "#4C78A8"


def _parts(geom):
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, (MultiPolygon, MultiLineString, MultiPoint)):
        return [part for g in geom.geoms for part in _parts(g)]
    if isinstance(geom, Polygon):
        return [geom.exterior, *geom.interiors]
    if isinstance(geom, (LineString, Point)):
        return [geom]
    raise TypeError(f"unsupported geometry {geom.geom_type}")


def _trace_xy(geoms) -> tuple[list, list]:
    """Join parts into one trace, separated by None so plotly breaks between them."""
    xs: list = []
    ys: list = []
    for geom in geoms:
        for part in _parts(geom):
            coords = list(part.coords)
            xs.extend(c[0] for c in coords)
            ys.extend(c[1] for c in coords)
            xs.append(None)
            ys.append(None)
    return xs, ys


def _trace(name: str, geoms, kind: str, color: str, legend_group: str | None = None) -> go.Scatter:
    xs, ys = _trace_xy(geoms)
    if kind == "point":
        return go.Scatter(
            x=xs, y=ys, mode="markers", name=name, legendgroup=legend_group,
            marker={"color": color, "size": 5}, hovertemplate=f"{name}<extra></extra>",
        )
    fill = "toself" if kind == "polygon" else None
    return go.Scatter(
        x=xs, y=ys, mode="lines", name=name, legendgroup=legend_group,
        line={"color": color, "width": 1 if kind == "polygon" else 1.2},
        fill=fill, fillcolor=_transparent(color) if fill else None,
        hovertemplate=f"{name}<extra></extra>",
    )


def _transparent(color: str) -> str:
    rgb = plotly.colors.hex_to_rgb(color) if color.startswith("#") else None
    if rgb is None:
        return color
    return f"rgba({rgb[0]}, {rgb[1]}, {rgb[2]}, 0.35)"


def vector_figure(
    layers: list[VectorLayer],
    bbox: tuple[float, float, float, float],
    title: str,
) -> go.Figure:
    """One figure with every layer clipped to ``bbox`` (minx, miny, maxx, maxy) in the grid CRS.

    Categorical layers get one trace per class, named ``French (English)``. The dates of each
    layer are shown in its trace name so every plotted value carries its date.
    """
    figure = go.Figure()
    minx, miny, maxx, maxy = bbox
    palette = plotly.colors.qualitative.Set2
    for layer in layers:
        clipped = layer.gdf.cx[minx:maxx, miny:maxy]
        if layer.column is None:
            name = f"{layer.name} ({layer.date})"
            figure.add_trace(_trace(name, clipped.geometry, layer.kind, layer.color))
            continue
        unknown = sorted(set(clipped[layer.column]) - set(layer.labels or {}))
        if unknown:
            raise KeyError(f"{layer.name}: no label for {layer.column} values {unknown}")
        for index, (value, group) in enumerate(clipped.groupby(layer.column)):
            label = (layer.labels or {})[value]
            color = palette[index % len(palette)]
            figure.add_trace(
                _trace(f"{label} · {layer.date}", group.geometry, layer.kind, color,
                       legend_group=layer.name)
            )
    figure.update_layout(
        title=title,
        xaxis_title="Easting (m)",
        yaxis_title="Northing (m)",
        margin={"l": 20, "r": 20, "t": 50, "b": 20},
        legend={"font": {"size": 10}},
    )
    figure.update_yaxes(scaleanchor="x", scaleratio=1)
    return figure


GRID_CRS = 32628


def layer_from_config(cfg: dict, root: Path) -> VectorLayer:
    """Build a layer from a ``config/vectors`` entry; archive paths are relative to ``root``."""
    source = cfg["source"]
    gdf = read_shapefile(root / source["archive"], source["member"]).to_crs(GRID_CRS)
    legend = cfg.get("legend")
    column = labels = None
    if legend:
        table = LEGENDS[legend["table"]]
        column = legend["column"]
        labels = {value: bilingual(value, table) for value in gdf[column].dropna().unique()}
    return VectorLayer(
        name=cfg["name"], gdf=gdf, kind=cfg["kind"], date=cfg["date"],
        column=column, labels=labels,
    )


def aoi_bounds(geojson: Path) -> tuple[float, float, float, float]:
    """AOI bounding box in the grid CRS, for ``vector_figure``."""
    west, south, east, north = geojson_bbox(json.loads(Path(geojson).read_text()))
    transformer = Transformer.from_crs("EPSG:4326", f"EPSG:{GRID_CRS}", always_xy=True)
    return transformer.transform_bounds(west, south, east, north)
