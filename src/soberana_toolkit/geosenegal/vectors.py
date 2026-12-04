"""Plot GeoSenegal vector layers with plotly, in the grid CRS, clipped to a bbox."""

from __future__ import annotations

from dataclasses import dataclass

import geopandas as gpd
import plotly.colors
import plotly.graph_objects as go
from shapely.geometry import LineString, MultiLineString, MultiPoint, MultiPolygon, Point, Polygon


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
