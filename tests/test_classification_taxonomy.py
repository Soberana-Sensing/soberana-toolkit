import numpy as np
import pytest

from soberana_toolkit.classification.taxonomy import NODATA, TAXONOMY_V1


def test_geosenegal_codes_map_to_canonical_classes():
    source = np.array([[1, 3, 4, 6, 7, 8], [2, 5, 9, 10, 11, 12]])

    mapped = TAXONOMY_V1.map_codes(source, "geosenegal_occsol")

    np.testing.assert_array_equal(mapped, [[1, 2, 5, 3, 4, 6], [0, 0, 0, 0, 0, 0]])


def test_map_codes_excludes_nan_fractional_and_unknown_codes():
    source = np.array([1.0, 1.5, np.nan, 99.0, 3.0])

    mapped = TAXONOMY_V1.map_codes(source, "geosenegal_occsol")

    np.testing.assert_array_equal(mapped, [1, NODATA, NODATA, NODATA, 2])


def test_taxonomy_exposes_codes_and_labels():
    assert TAXONOMY_V1.code("salt_flat") == 4
    assert TAXONOMY_V1.labels()[6] == "Localité"
    assert TAXONOMY_V1.bilingual_labels()[3] == "Vasière (mudflat)"
    assert TAXONOMY_V1.codes() == (1, 2, 3, 4, 5, 6)
    with pytest.raises(KeyError):
        TAXONOMY_V1.code("mangrove")


def test_unknown_source_mapping_is_an_error():
    with pytest.raises(KeyError):
        TAXONOMY_V1.map_codes(np.array([1]), "dynamic_world")
