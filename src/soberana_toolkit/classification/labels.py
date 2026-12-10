"""Map source land-cover rasters to the canonical taxonomy."""

from dataclasses import dataclass

import numpy as np
import xarray as xr

from soberana_toolkit.classification.taxonomy import Taxonomy


@dataclass(frozen=True)
class LabelPoints:
    """Valid labelled cells as flat arrays, in row-major pixel order."""

    x: np.ndarray
    y: np.ndarray
    code: np.ndarray
    counts: dict[int, int]


def canonical_labels(
    path,
    *,
    variable: str,
    taxonomy: Taxonomy,
    source: str,
) -> xr.DataArray:
    """Load one categorical raster and return canonical codes, 0 for unmapped."""
    with xr.open_dataset(path, decode_coords="all") as dataset:
        if variable not in dataset.data_vars:
            raise KeyError(f"{path}: no variable {variable!r}")
        values = np.asarray(dataset[variable].values)
        dims = dataset[variable].dims
        coords = {name: dataset[name].values for name in dims if name in dataset.coords}
        attrs = dict(dataset[variable].attrs)
    mapped = taxonomy.map_codes(values, source)
    attrs.update(
        {
            "taxonomy_version": taxonomy.version,
            "source_variable": variable,
            "unmapped_code": 0,
            "legend": ";".join(
                f"{item.code}={item.label}" for item in taxonomy.classes
            ),
        }
    )
    return xr.DataArray(mapped, dims=dims, coords=coords, attrs=attrs, name="class")


def label_points(labels: xr.DataArray) -> LabelPoints:
    """Flatten valid cells of a canonical label raster."""
    values = np.asarray(labels.values)
    if values.ndim != 2:
        raise ValueError("labels must be a two-dimensional raster")
    if "y" not in labels.dims or "x" not in labels.dims:
        raise ValueError("labels need y and x dimensions")
    ordered = labels.transpose("y", "x")
    codes = np.asarray(ordered.values, dtype=np.int16)
    valid = codes > 0
    rows, columns = np.nonzero(valid)
    x = np.asarray(ordered["x"].values)[columns]
    y = np.asarray(ordered["y"].values)[rows]
    code = codes[rows, columns]
    unique, counts = np.unique(code, return_counts=True)
    return LabelPoints(
        x=x,
        y=y,
        code=code,
        counts={int(value): int(count) for value, count in zip(unique, counts, strict=True)},
    )
