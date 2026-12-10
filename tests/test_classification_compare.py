import numpy as np
import pytest
import xarray as xr

from soberana_toolkit.classification.compare import compare_categorical


def test_identical_maps_score_perfectly():
    values = np.array([[1, 1, 2], [3, 2, 2]])

    result = compare_categorical(values, values)

    assert result.valid_pixels == 6
    assert result.accuracy == 1.0
    assert result.kappa == 1.0
    assert result.macro_f1 == 1.0
    assert all(score.iou == 1.0 for score in result.scores)
    np.testing.assert_array_equal(result.confusion, np.diag([2, 3, 1]))


def test_confusion_metrics_are_computed_from_mapped_cells():
    reference = np.array([1, 1, 1, 2, 2, 2])
    predicted = np.array([1, 1, 2, 2, 1, 2])

    result = compare_categorical(reference, predicted)

    assert result.valid_pixels == 6
    assert result.accuracy == pytest.approx(4 / 6)
    assert result.kappa == pytest.approx(1 / 3)
    assert result.macro_f1 == pytest.approx(2 / 3)
    scores = {score.code: score for score in result.scores}
    assert scores[1].precision == pytest.approx(2 / 3)
    assert scores[1].recall == pytest.approx(2 / 3)
    assert scores[1].iou == pytest.approx(0.5)
    np.testing.assert_array_equal(result.confusion, [[2, 1], [1, 2]])


def test_nodata_and_custom_ignore_cells_are_excluded():
    reference = np.array([0, 1, 1, 2, 9])
    predicted = np.array([1, 1, 0, 2, 9])

    result = compare_categorical(reference, predicted, ignore=(0, 9))

    assert result.valid_pixels == 2
    assert result.accuracy == 1.0


def test_xarray_inputs_must_share_coordinates():
    reference = xr.DataArray([1, 1], dims="x", coords={"x": [0, 1]})
    predicted = xr.DataArray([1, 1], dims="x", coords={"x": [0, 2]})

    with pytest.raises(ValueError):
        compare_categorical(reference, predicted)


def test_labels_are_used_in_scores():
    result = compare_categorical(np.array([1]), np.array([1]), labels={1: "Savane"})

    assert result.scores[0].label == "Savane"


def test_mismatched_shapes_are_rejected():
    with pytest.raises(ValueError):
        compare_categorical(np.array([1, 2]), np.array([[1, 2]]))


def test_no_overlapping_mapped_cells_is_an_error():
    with pytest.raises(ValueError):
        compare_categorical(np.array([0, 0]), np.array([0, 1]))
