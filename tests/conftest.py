"""Shared fixtures for the toolkit test suite.

Nothing here talks to a network service. openEO process graphs are built against
``OfflineConnection``, which returns client-side cubes with enough metadata for band math.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from openeo.metadata import Band, BandDimension, CubeMetadata, SpatialDimension, TemporalDimension
from openeo.rest.datacube import DataCube

from soberana_toolkit.grid import Grid, load_grid

GRID_YAML = (
    "name: utm28_30m\n"
    "crs: EPSG:32628\n"
    "resolution: 30\n"
    "resolution_policy: native_or_grid\n"
    "align: upper-left\n"
)

AOI = {
    "type": "Polygon",
    "coordinates": [[[-16.5, 12.5], [-16.4, 12.5], [-16.4, 12.6], [-16.5, 12.6], [-16.5, 12.5]]],
}

# Native ground sample distances of the Sentinel-2 L2A bands used in the tests.
BAND_GSD = {
    "B02": 10, "B03": 10, "B04": 10, "B08": 10,
    "B05": 20, "B06": 20, "B07": 20, "B8A": 20, "B11": 20, "B12": 20,
    "SCL": 20,
}


class OfflineConnection:
    """Stand-in for ``openeo.Connection`` that builds graphs without a backend."""

    def __init__(self, processes: list[str] | None = None):
        self.processes = processes or []
        self.load_calls: list[dict] = []

    def authenticate_oidc(self):
        return self

    def list_processes(self):
        return [{"id": process_id} for process_id in self.processes]

    def list_output_formats(self):
        return {"NetCDF": {"title": "NetCDF"}, "GTiff": {"title": "GeoTiff"}}

    def describe_process(self, process_id):
        if process_id != "sar_backscatter":
            raise NotImplementedError(process_id)
        coefficients = ["beta0", "sigma0-ellipsoid", "sigma0-terrain",
                        "gamma0-ellipsoid", "gamma0-terrain", None]
        return {
            "id": process_id,
            "parameters": [{
                "name": "coefficient",
                "description": "Radiometric correction coefficient.",
                "schema": {"type": ["string", "null"], "enum": coefficients},
                "default": "sigma0-ellipsoid",
                "optional": True,
            }],
        }

    def load_collection(self, collection_id, **kwargs):
        self.load_calls.append({"collection_id": collection_id, **kwargs})
        cube = DataCube.load_collection(
            collection_id, connection=None, fetch_metadata=False, **kwargs
        )
        metadata = CubeMetadata(
            dimensions=[
                SpatialDimension("x", extent=[0, 1]),
                SpatialDimension("y", extent=[0, 1]),
                TemporalDimension("t", extent=[None, None]),
                BandDimension(
                    "bands",
                    [
                        Band(name, gsd={"value": BAND_GSD[name], "unit": "m"})
                        if name in BAND_GSD else Band(name)
                        for name in kwargs["bands"]
                    ],
                ),
            ]
        )
        return DataCube(cube._pg, connection=self, metadata=metadata)


@pytest.fixture
def write_grid(tmp_path):
    """Write a grid YAML and return its path. Keyword overrides replace single keys."""

    def _write(name: str = "utm28_30m", directory: Path | None = None, text: str | None = None,
               **overrides) -> Path:
        directory = directory or tmp_path
        directory.mkdir(parents=True, exist_ok=True)
        if text is None:
            lines = dict(line.split(": ", 1) for line in GRID_YAML.strip().splitlines())
            lines["name"] = name
            lines.update({key: str(value) for key, value in overrides.items()})
            text = "".join(f"{key}: {value}\n" for key, value in lines.items())
        path = directory / f"{name}.yaml"
        path.write_text(text)
        return path

    return _write


@pytest.fixture
def grid(write_grid) -> Grid:
    return load_grid(write_grid())


@pytest.fixture
def aoi_path(tmp_path) -> Path:
    path = tmp_path / "aoi.geojson"
    path.write_text(json.dumps(AOI))
    return path


@pytest.fixture
def s2_config(aoi_path) -> dict:
    """A complete Sentinel-2 dataset configuration, close to the one used in practice."""
    return {
        "name": "s2_l2a_monthly",
        "grid": "utm28_30m",
        "source": {
            "collection": "SENTINEL2_L2A",
            "provider": "Copernicus Data Space Ecosystem",
            "time_start": "2024-01-01",
            "time_end": "2024-12-31",
            "native_resolution": 10,
            "max_cloud_cover": 15,
            "scale": 0.0001,
            "roles": {"blue": "B02", "red": "B04", "nir": "B08", "swir1": "B11"},
        },
        "aoi": {"geojson": str(aoi_path)},
        "processing": {
            "mask": {"scl": {"dilation": {"kernel1_size": 17, "kernel2_size": 77}}},
            "spatial": {
                "clip_to_aoi": True,
                "resample": {"method": "bilinear", "scl_method": "average"},
            },
            "temporal": {"aggregate": {"period": "month", "reducer": "median"}},
        },
        "indices": {
            "NDVI": {
                "formula": "safe_div(nir - red, nir + red)",
                "description": "Normalized difference vegetation index.",
            },
            "SI1": {"formula": "sqrt(blue * red)"},
        },
        "scl_classes": {"scl_water": 6, "scl_vegetation": 4, "scl_soil": [5]},
        "output": {
            "dir": "data/derived/s2_l2a_monthly",
            "format": "NetCDF",
            "bands": ["NDVI", "SI1", "scl_water", "scl_vegetation", "scl_soil"],
        },
    }


@pytest.fixture
def offline_connection() -> OfflineConnection:
    return OfflineConnection()
