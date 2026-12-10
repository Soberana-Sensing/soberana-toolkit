import numpy as np
import xarray as xr

from soberana_toolkit.classification.model import (
    TrainingTable,
    build_training_table,
    cross_validate_spatial,
    load_model,
    prediction_matrix,
    save_model,
    spatial_folds,
)


def test_build_training_table_stacks_months_and_skips_unmapped_cells():
    times = np.array(["2020-01-01", "2020-02-01"], dtype="datetime64[D]")
    features = xr.Dataset(
        {"NDVI": (("t", "y", "x"), np.arange(8, dtype="float32").reshape(2, 2, 2))},
        coords={"t": times, "y": [10.0, 20.0], "x": [30.0, 40.0]},
    )
    labels = xr.DataArray(
        [[1, 2], [0, 3]],
        dims=("y", "x"),
        coords={"y": [10.0, 20.0], "x": [30.0, 40.0]},
    )

    table = build_training_table(features, labels)

    assert table.rows == 6
    assert table.feature_names == ("NDVI",)
    assert table.features[:, 0].tolist() == [0.0, 1.0, 3.0, 4.0, 5.0, 7.0]
    assert table.labels.tolist() == [1, 2, 3, 1, 2, 3]
    assert table.x.tolist() == [30.0, 40.0, 40.0, 30.0, 40.0, 40.0]
    assert table.y.tolist() == [10.0, 10.0, 20.0, 10.0, 10.0, 20.0]
    assert np.asarray(table.times, dtype="datetime64[D]").tolist() == [times[0]] * 3 + [times[1]] * 3


def test_build_training_table_selects_months():
    times = np.array(["2020-01-01", "2020-02-01"], dtype="datetime64[D]")
    features = xr.Dataset(
        {"NDVI": (("t", "y", "x"), np.ones((2, 1, 1), dtype="float32"))},
        coords={"t": times, "y": [10.0], "x": [30.0]},
    )
    labels = xr.DataArray([[1]], dims=("y", "x"), coords={"y": [10.0], "x": [30.0]})

    table = build_training_table(features, labels, months=times[1:])

    assert table.rows == 1
    assert np.asarray(table.times, dtype="datetime64[D]").tolist() == [times[1]]


def test_spatial_folds_keep_blocks_together():
    x = np.repeat([500.0, 1500.0, 2500.0, 3500.0], 4)
    y = np.repeat([500.0, 1500.0, 2500.0, 3500.0], 4)

    folds = spatial_folds(x, y, block_m=1000, n_splits=2, random_state=1)

    assert set(folds.tolist()) == {0, 1}
    for block in range(4):
        values = folds[block * 4 : block * 4 + 4]
        assert len(set(values.tolist())) == 1


def test_prediction_matrix_flattens_one_month():
    times = np.array(["2020-01-01", "2020-02-01"], dtype="datetime64[D]")
    features = xr.Dataset(
        {"a": (("t", "y", "x"), np.arange(8, dtype="float32").reshape(2, 2, 2))},
        coords={"t": times, "y": [10.0, 20.0], "x": [30.0, 40.0]},
    )

    values, names, shape = prediction_matrix(features, "2020-02-01")

    assert names == ("a",)
    assert shape == (2, 2)
    np.testing.assert_array_equal(values[:, 0], [4, 5, 6, 7])


def test_model_artifact_round_trips(tmp_path):
    model = [1, 2, 3]
    path = tmp_path / "model.joblib"

    save_model(model, path, {"taxonomy": "v1"})

    loaded, metadata = load_model(path)
    assert loaded == model
    assert metadata == {"taxonomy": "v1"}


def test_cross_validation_learns_a_separable_problem():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 4000, 600)
    y = rng.uniform(0, 4000, 600)
    signal = np.where(x < 2000, -1.0, 1.0) + rng.normal(0, 0.2, 600)
    table = TrainingTable(
        features=np.column_stack([signal, rng.normal(0, 0.1, 600)]),
        labels=np.where(signal > 0, 2, 1).astype(np.int16),
        feature_names=("signal", "noise"),
        x=x,
        y=y,
        times=np.array(["2020-01-01"] * 600, dtype="datetime64[D]"),
    )

    result = cross_validate_spatial(
        table, block_m=1000, n_splits=2, model_params={"max_iter": 20}
    )

    assert result.comparison.accuracy > 0.9
    assert len(result.fold_scores) == 2
    assert set(result.predictions.tolist()) == {1, 2}
