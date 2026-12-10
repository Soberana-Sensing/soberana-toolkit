"""Compare two categorical rasters on the same grid.

The reference is the left axis of the confusion matrix, the prediction the top.
Metrics are computed on cells where both rasters are mapped classes; nodata in
either raster is ignored. This is a diagnostic, not a validation protocol: a
spatially autocorrelated reference will inflate agreement.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import xarray as xr


@dataclass(frozen=True)
class ClassScore:
    code: int
    label: str
    support: int
    predicted: int
    precision: float
    recall: float
    f1: float
    iou: float


@dataclass(frozen=True)
class ClassificationComparison:
    valid_pixels: int
    accuracy: float
    kappa: float
    macro_f1: float
    codes: tuple[int, ...]
    confusion: np.ndarray
    scores: tuple[ClassScore, ...]


def compare_categorical(
    reference: xr.DataArray | np.ndarray,
    predicted: xr.DataArray | np.ndarray,
    *,
    labels: Mapping[int, str] | None = None,
    ignore: Iterable[int] = (0,),
) -> ClassificationComparison:
    """Score a predicted class map against a reference map."""
    ref, pred = _aligned_values(reference, predicted)
    if ref.shape != pred.shape:
        raise ValueError("reference and prediction must have the same shape")
    labels = dict(labels or {})
    ignored = set(ignore)

    ref = ref.ravel()
    pred = pred.ravel()
    keep = np.isfinite(ref) & np.isfinite(pred)
    keep &= ~np.isin(ref, list(ignored)) & ~np.isin(pred, list(ignored))
    if not keep.any():
        raise ValueError("no cells have a mapped class in both rasters")
    ref = ref[keep].astype(np.int64)
    pred = pred[keep].astype(np.int64)

    codes = tuple(sorted(set(np.unique(ref).tolist()) | set(np.unique(pred).tolist())))
    confusion = np.zeros((len(codes), len(codes)), dtype=np.int64)
    np.add.at(
        confusion,
        (np.searchsorted(codes, ref), np.searchsorted(codes, pred)),
        1,
    )

    true_positive = np.diag(confusion)
    support = confusion.sum(axis=1)
    predicted_count = confusion.sum(axis=0)

    scores = []
    for position, code in enumerate(codes):
        tp = int(true_positive[position])
        fp = int(predicted_count[position] - tp)
        fn = int(support[position] - tp)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
        scores.append(
            ClassScore(
                code=code,
                label=labels.get(code, str(code)),
                support=int(support[position]),
                predicted=int(predicted_count[position]),
                precision=precision,
                recall=recall,
                f1=f1,
                iou=iou,
            )
        )

    labelled = [score for score in scores if score.support > 0]
    return ClassificationComparison(
        valid_pixels=int(keep.sum()),
        accuracy=float(true_positive.sum() / keep.sum()),
        kappa=_kappa(confusion),
        macro_f1=float(np.mean([score.f1 for score in labelled])) if labelled else 0.0,
        codes=codes,
        confusion=confusion,
        scores=tuple(scores),
    )


def _aligned_values(
    reference: xr.DataArray | np.ndarray,
    predicted: xr.DataArray | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(reference, xr.DataArray) and isinstance(predicted, xr.DataArray):
        reference, predicted = xr.align(reference, predicted, join="exact")
        return np.asarray(reference.values), np.asarray(predicted.values)
    if isinstance(reference, xr.DataArray):
        return np.asarray(reference.values), np.asarray(predicted)
    if isinstance(predicted, xr.DataArray):
        return np.asarray(reference), np.asarray(predicted.values)
    return np.asarray(reference), np.asarray(predicted)


def _kappa(confusion: np.ndarray) -> float:
    total = int(confusion.sum())
    if total == 0:
        return 0.0
    observed = float(np.diag(confusion).sum() / total)
    expected = float((confusion.sum(axis=0) * confusion.sum(axis=1)).sum() / total**2)
    if expected == 1.0:
        return 1.0
    return (observed - expected) / (1.0 - expected)
