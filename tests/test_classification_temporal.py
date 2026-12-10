import numpy as np
import pytest
import xarray as xr

from soberana_toolkit.classification.temporal import trailing_class_frequency


def _classes(values):
    return xr.DataArray(
        np.asarray(values, dtype=np.float32).reshape(len(values), 1, 1),
        dims=("t", "y", "x"),
        coords={
            "t": np.array(
                [f"2020-{month:02d}-01" for month in range(1, len(values) + 1)],
                dtype="datetime64[ns]",
            ),
            "y": [10.0],
            "x": [20.0],
        },
        name="class",
    )


def test_trailing_class_frequency_uses_complete_window_and_ignores_zero():
    classes = _classes([2, 0, 1, 2, 2])

    result = trailing_class_frequency(
        classes, 2, window_months=3, min_valid_months=2
    )

    np.testing.assert_allclose(
        result.values[:, 0, 0],
        [np.nan, np.nan, 0.5, 0.5, 2 / 3],
    )
    assert result.attrs["window_months"] == 3
    assert result.attrs["min_valid_months"] == 2


def test_trailing_class_frequency_requires_minimum_valid_months():
    classes = _classes([2, 0, 0, 1])

    result = trailing_class_frequency(
        classes, 2, window_months=3, min_valid_months=2
    )

    assert np.isnan(result.values[2, 0, 0])
    assert np.isnan(result.values[3, 0, 0])


def test_valid_mask_counts_unmatched_zero_as_a_valid_nonmember():
    classes = _classes([2, 0, 0])
    valid = xr.ones_like(classes, dtype=bool)

    result = trailing_class_frequency(
        classes,
        2,
        window_months=3,
        min_valid_months=3,
        valid_mask=valid,
    )

    assert result.values[2, 0, 0] == pytest.approx(1 / 3)


def test_trailing_class_frequency_rejects_nodata_code_and_bad_dimensions():
    with pytest.raises(ValueError, match="greater than zero"):
        trailing_class_frequency(
            _classes([1, 2]), 0, window_months=2, min_valid_months=1
        )
    with pytest.raises(ValueError, match="exactly"):
        trailing_class_frequency(
            xr.DataArray(np.ones((2, 1)), dims=("t", "x")),
            1,
            window_months=2,
            min_valid_months=1,
        )


def test_trailing_class_frequency_rejects_gapped_month_axis():
    classes = _classes([1, 2, 3]).assign_coords(
        t=np.array(["2020-01-01", "2020-02-01", "2020-04-01"], dtype="datetime64[ns]")
    )

    with pytest.raises(ValueError, match="consecutive month starts"):
        trailing_class_frequency(
            classes, 2, window_months=2, min_valid_months=1
        )
