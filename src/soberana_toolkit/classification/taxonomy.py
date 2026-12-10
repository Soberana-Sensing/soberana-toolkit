"""Canonical land-cover classes and mappings from source legends.

Codes are stable integers. Class 0 means nodata or a source class that has no
canonical equivalent, so it is excluded from training and scoring.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

NODATA = 0


@dataclass(frozen=True)
class ClassDefinition:
    code: int
    key: str
    label: str
    label_en: str
    description: str = ""


@dataclass(frozen=True)
class Taxonomy:
    version: str
    classes: tuple[ClassDefinition, ...]
    mappings: Mapping[str, Mapping[int, int]]

    def codes(self) -> tuple[int, ...]:
        return tuple(item.code for item in self.classes)

    def labels(self) -> dict[int, str]:
        return {item.code: item.label for item in self.classes}

    def bilingual_labels(self) -> dict[int, str]:
        """``French (English)``, matching the GeoSenegal source legends."""
        return {item.code: f"{item.label} ({item.label_en})" for item in self.classes}

    def code(self, key: str) -> int:
        for item in self.classes:
            if item.key == key:
                return item.code
        raise KeyError(f"unknown class key {key!r}")

    def map_codes(self, values: np.ndarray, source: str) -> np.ndarray:
        """Map integer source codes to canonical codes; unmapped values become 0."""
        if source not in self.mappings:
            raise KeyError(f"no mapping for source {source!r}")
        array = np.asarray(values)
        finite = np.isfinite(array) if array.dtype.kind == "f" else np.ones(array.shape, bool)
        integral = np.zeros(array.shape, bool)
        integral[finite] = np.equal(array[finite], np.floor(array[finite]))
        out = np.zeros(array.shape, dtype=np.int16)
        for source_code, canonical_code in self.mappings[source].items():
            out[integral & (array == source_code)] = canonical_code
        return out


TAXONOMY_V1 = Taxonomy(
    version="v1",
    classes=(
        ClassDefinition(1, "savanna", "Savane", "savanna", "Savanna and wooded grassland"),
        ClassDefinition(
            2, "rainfed_cropland", "Culture pluviale", "rain-fed cropland", "Rain-fed cropland"
        ),
        ClassDefinition(3, "mudflat", "Vasière", "mudflat", "Tidal mudflat"),
        ClassDefinition(4, "salt_flat", "Tanne", "salt flat", "Salt flat"),
        ClassDefinition(5, "watercourse", "Cours d'eau", "watercourse", "Watercourse"),
        ClassDefinition(6, "settlement", "Localité", "settlement", "Settlement"),
    ),
    mappings={
        # Géo Sénégal ND-28-II, 12-class legend. Forest (2), mangrove (5),
        # floodplain (9), bare soil (10), pond (11), and quarry (12) have no
        # canonical class in v1, so they are excluded rather than merged.
        "geosenegal_occsol": {
            1: 1,
            3: 2,
            6: 3,
            7: 4,
            4: 5,
            8: 6,
        },
    },
)
