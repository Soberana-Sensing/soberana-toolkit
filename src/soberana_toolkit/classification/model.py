"""Training tables, spatial folds, and the baseline gradient-boosted classifier."""

from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import xarray as xr
from sklearn.ensemble import HistGradientBoostingClassifier

from soberana_toolkit.classification.compare import (
    ClassificationComparison,
    compare_categorical,
)


@dataclass(frozen=True)
class TrainingTable:
    features: np.ndarray
    labels: np.ndarray
    feature_names: tuple[str, ...]
    x: np.ndarray
    y: np.ndarray
    times: np.ndarray

    @property
    def rows(self) -> int:
        return int(self.labels.size)


@dataclass(frozen=True)
class CrossValidation:
    comparison: ClassificationComparison
    predictions: np.ndarray
    folds: np.ndarray
    fold_scores: tuple[float, ...]


def build_training_table(
    features: xr.Dataset,
    labels: xr.DataArray,
    *,
    months: np.ndarray | None = None,
    pixel_fraction: float = 1.0,
    random_state: int = 42,
) -> TrainingTable:
    """Stack monthly feature rasters into one row per labelled pixel-month.

    ``months`` selects time coordinates; the default is every month. Selecting
    half the pixels still keeps every selected month, which is usually enough
    for a first baseline.
    """
    if not 0 < pixel_fraction <= 1:
        raise ValueError("pixel_fraction must be in (0, 1]")
    if labels.dims != ("y", "x"):
        labels = labels.transpose("y", "x")
    for coordinate in ("x", "y"):
        if not np.array_equal(features[coordinate].values, labels[coordinate].values):
            raise ValueError("feature and label coordinates do not match")
    if not np.array_equal(features["t"].values, np.sort(features["t"].values)):
        raise ValueError("feature time coordinates must be ascending")

    names = tuple(
        name for name, value in features.data_vars.items() if value.dims == ("t", "y", "x")
    )
    if not names:
        raise ValueError("features contain no t/y/x variables")

    codes = np.asarray(labels.values, dtype=np.int16)
    valid = codes > 0
    row_index, column_index = np.nonzero(valid)
    if row_index.size == 0:
        raise ValueError("labels contain no mapped cells")
    if pixel_fraction < 1:
        rng = np.random.default_rng(random_state)
        keep = rng.choice(
            row_index.size,
            size=max(1, round(row_index.size * pixel_fraction)),
            replace=False,
        )
        row_index, column_index = row_index[keep], column_index[keep]
        keep.sort()

    times = np.asarray(features["t"].values)
    if months is None:
        time_index = np.arange(times.size)
    else:
        selected = np.asarray(months)
        time_index = np.flatnonzero(np.isin(times, selected))
        if time_index.size != selected.size:
            missing = sorted(set(selected.tolist()) - set(times[time_index].tolist()))
            raise ValueError(f"months not present in features: {missing}")

    columns = []
    for name in names:
        values = np.asarray(features[name].values, dtype=np.float32)
        pixel_values = values[:, row_index, column_index]
        columns.append(pixel_values[time_index].reshape(-1))
    matrix = np.column_stack(columns)

    n_months = time_index.size
    label_values = np.tile(codes[row_index, column_index], n_months)
    x_values = np.tile(labels["x"].values[column_index], n_months)
    y_values = np.tile(labels["y"].values[row_index], n_months)
    return TrainingTable(
        features=matrix,
        labels=label_values.astype(np.int16),
        feature_names=names,
        x=x_values,
        y=y_values,
        times=np.repeat(times[time_index], row_index.size),
    )


def spatial_folds(
    x: np.ndarray,
    y: np.ndarray,
    *,
    block_m: float = 1000.0,
    n_splits: int = 5,
    random_state: int = 42,
) -> np.ndarray:
    """Assign contiguous spatial blocks to folds, so nearby cells stay together."""
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    if block_m <= 0:
        raise ValueError("block_m must be positive")
    x = np.asarray(x)
    y = np.asarray(y)
    if x.shape != y.shape:
        raise ValueError("x and y must have the same shape")
    block_x = np.floor((x - x.min()) / block_m).astype(np.int64)
    block_y = np.floor((y - y.min()) / block_m).astype(np.int64)
    n_blocks_x = int(block_x.max()) + 1
    block_ids = block_y * n_blocks_x + block_x
    unique = np.unique(block_ids)
    if unique.size < n_splits:
        raise ValueError(
            f"only {unique.size} spatial blocks for {n_splits} folds; use a smaller block_m"
        )
    rng = np.random.default_rng(random_state)
    order = rng.permutation(unique.size)
    fold_of_block = np.empty(unique.size, dtype=np.int8)
    fold_of_block[order] = np.arange(unique.size) % n_splits
    lookup = dict(zip(unique.tolist(), fold_of_block.tolist(), strict=True))
    return np.array([lookup[int(value)] for value in block_ids], dtype=np.int8)


def prediction_matrix(
    features: xr.Dataset,
    month: np.datetime64 | str,
) -> tuple[np.ndarray, tuple[str, ...], tuple[int, int]]:
    """Flatten one month of a feature stack into a pixel matrix."""
    names = tuple(
        name for name, value in features.data_vars.items() if value.dims == ("t", "y", "x")
    )
    if not names:
        raise ValueError("features contain no t/y/x variables")
    times = np.asarray(features["t"].values)
    selected = np.flatnonzero(times == np.datetime64(month))
    if selected.size != 1:
        raise ValueError(f"month {month} appears {selected.size} times in features")
    index = int(selected[0])
    columns = [
        np.asarray(features[name].values[index], dtype=np.float32).reshape(-1)
        for name in names
    ]
    shape = (features.sizes["y"], features.sizes["x"])
    return np.column_stack(columns), names, shape


def save_model(model, path, metadata: dict[str, Any]) -> None:
    """Persist a fitted model and its metadata in one file."""
    joblib.dump({"model": model, "metadata": metadata}, path)


def load_model(path) -> tuple[Any, dict[str, Any]]:
    payload = joblib.load(path)
    if "model" not in payload or "metadata" not in payload:
        raise ValueError(f"{path}: not a model artifact")
    return payload["model"], payload["metadata"]


def new_classifier(**overrides: Any) -> HistGradientBoostingClassifier:
    params = {
        "max_iter": 200,
        "learning_rate": 0.08,
        "max_leaf_nodes": 31,
        "l2_regularization": 1.0,
        "class_weight": "balanced",
        "random_state": 42,
    }
    params.update(overrides)
    return HistGradientBoostingClassifier(**params)


def cross_validate_spatial(
    table: TrainingTable,
    *,
    block_m: float = 1000.0,
    n_splits: int = 5,
    random_state: int = 42,
    model_params: dict[str, Any] | None = None,
    class_labels: dict[int, str] | None = None,
) -> CrossValidation:
    """Fit and score the classifier with spatial block cross-validation."""
    folds = spatial_folds(
        table.x, table.y, block_m=block_m, n_splits=n_splits, random_state=random_state
    )
    predictions = np.full(table.labels.size, -1, dtype=np.int16)
    fold_scores = []
    for fold in range(n_splits):
        train = folds != fold
        test = ~train
        model = new_classifier(**(model_params or {}))
        model.fit(table.features[train], table.labels[train])
        predicted = model.predict(table.features[test]).astype(np.int16)
        predictions[test] = predicted
        fold_scores.append(float(np.mean(predicted == table.labels[test])))
    comparison = compare_categorical(
        table.labels,
        predictions,
        labels=class_labels or _labels_from_codes(table.labels),
    )
    return CrossValidation(
        comparison=comparison,
        predictions=predictions,
        folds=folds,
        fold_scores=tuple(fold_scores),
    )


def _labels_from_codes(codes: np.ndarray) -> dict[int, str]:
    return {int(code): str(int(code)) for code in np.unique(codes)}
