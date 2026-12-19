"""Empirical semivariograms and fitted models for one raster slice."""

from dataclasses import dataclass

import numpy as np
import xarray as xr
from scipy.optimize import curve_fit
from scipy.special import gamma as gamma_function
from scipy.special import kv

MODELS = ("spherical", "exponential", "gaussian", "matern")


@dataclass(frozen=True)
class VariogramFit:
    model: str
    nugget: float
    sill: float
    range: float
    nu: float
    rmse: float

    @property
    def total_sill(self) -> float:
        return self.nugget + self.sill


DIRECTIONS = {
    "E–W": 0.0,
    "NE–SW": 45.0,
    "N–S": 90.0,
    "NW–SE": 135.0,
}


def sample_pairs(
    data: xr.DataArray,
    *,
    max_distance: float,
    n_pairs: int,
    seed: int = 0,
    direction_deg: float | None = None,
    tolerance_deg: float = 22.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Random pixel pairs up to ``max_distance`` apart, as (distance, squared difference).

    ``direction_deg`` restricts pair orientations to a wedge around that azimuth in
    pixel space (0° along columns/E–W, 90° along rows/N–S); ``None`` samples all
    orientations. ``tolerance_deg`` is the half-width of the wedge.
    """
    values = np.asarray(data.values, dtype=float)
    if values.ndim != 2:
        raise ValueError("variogram needs a 2-D raster slice")
    x = np.asarray(data.x.values, dtype=float)
    y = np.asarray(data.y.values, dtype=float)
    dx = float(np.median(np.abs(np.diff(x)))) if x.size > 1 else 1.0
    dy = float(np.median(np.abs(np.diff(y)))) if y.size > 1 else 1.0
    finite_rows, finite_cols = np.nonzero(np.isfinite(values))
    if finite_rows.size < 2:
        raise ValueError("variogram needs at least two finite pixels")
    rng = np.random.default_rng(seed)
    distances = []
    squared = []
    attempts = 0
    max_attempts = n_pairs * 20
    anchors = rng.integers(0, finite_rows.size, size=n_pairs * 4)
    for anchor in anchors:
        if len(distances) >= n_pairs or attempts >= max_attempts:
            break
        attempts += 1
        if direction_deg is None:
            angle = rng.uniform(0.0, 2.0 * np.pi)
        else:
            centre = np.deg2rad(direction_deg)
            half_width = np.deg2rad(tolerance_deg)
            angle = centre + rng.uniform(-half_width, half_width)
        target = rng.uniform(0.0, max_distance)
        row = finite_rows[anchor]
        col = finite_cols[anchor]
        other_col = round(col + target * np.cos(angle) / dx)
        other_row = round(row + target * np.sin(angle) / dy)
        if other_row == row and other_col == col:
            continue
        if not (0 <= other_row < values.shape[0] and 0 <= other_col < values.shape[1]):
            continue
        other = values[other_row, other_col]
        if not np.isfinite(other):
            continue
        distance = float(np.hypot((other_col - col) * dx, (other_row - row) * dy))
        if distance == 0.0 or distance > max_distance:
            continue
        distances.append(distance)
        squared.append((values[row, col] - other) ** 2)
    if len(distances) < 100:
        raise ValueError(f"only {len(distances)} usable pairs sampled; widen the max lag")
    return np.asarray(distances), np.asarray(squared)


def empirical_variogram(
    distances: np.ndarray,
    squared_differences: np.ndarray,
    *,
    max_distance: float,
    n_bins: int,
    min_pairs: int = 30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Binned semivariance: mean lag, gamma, and pair count per bin."""
    edges = np.linspace(0.0, max_distance, n_bins + 1)
    index = np.clip(np.digitize(distances, edges) - 1, 0, n_bins - 1)
    lags, gammas, counts = [], [], []
    for bin_index in range(n_bins):
        inside = index == bin_index
        count = int(inside.sum())
        if count < min_pairs:
            continue
        lags.append(float(distances[inside].mean()))
        gammas.append(0.5 * float(squared_differences[inside].mean()))
        counts.append(count)
    if len(lags) < 3:
        raise ValueError("fewer than three lag bins have enough pairs; widen the max lag")
    return np.asarray(lags), np.asarray(gammas), np.asarray(counts)


def _matern_correlation(h: np.ndarray, range_: float, nu: float) -> np.ndarray:
    scaled = np.sqrt(2.0 * nu) * h / range_
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = (2.0 ** (1.0 - nu) / gamma_function(nu)) * scaled**nu * kv(nu, scaled)
    return np.where(h <= 0.0, 1.0, corr)


def model_gamma(
    h: np.ndarray,
    model: str,
    nugget: float,
    sill: float,
    range_: float,
    nu: float = 1.5,
) -> np.ndarray:
    """Theoretical semivariogram: nugget + partial sill reached at ``range_``."""
    h = np.asarray(h, dtype=float)
    ratio = h / range_
    if model == "spherical":
        shape = np.where(ratio < 1.0, 1.5 * ratio - 0.5 * ratio**3, 1.0)
    elif model == "exponential":
        shape = 1.0 - np.exp(-ratio)
    elif model == "gaussian":
        shape = 1.0 - np.exp(-(ratio**2))
    elif model == "matern":
        shape = 1.0 - _matern_correlation(h, range_, nu)
    else:
        raise ValueError(f"unknown variogram model {model!r}")
    return nugget + sill * shape


def fit_variogram(
    lags: np.ndarray,
    gamma: np.ndarray,
    counts: np.ndarray,
    *,
    model: str,
    nu: float = 1.5,
    fit_nugget: bool = True,
) -> VariogramFit:
    """Least-squares fit of one model, weighted by sqrt(pair count) per bin."""
    if model not in MODELS:
        raise ValueError(f"unknown variogram model {model!r}")
    max_lag = float(lags.max())
    sill0 = max(float(gamma[-1]), float(np.var(gamma)), 1e-12)
    weighting = 1.0 / np.sqrt(np.maximum(counts.astype(float), 1.0))
    if fit_nugget:

        def curve(h, nugget, sill, range_):
            return model_gamma(h, model, nugget, sill, range_, nu)

        params, _ = curve_fit(
            curve,
            lags,
            gamma,
            p0=[0.0, sill0, max_lag / 3.0],
            bounds=([0.0, 0.0, 1e-9], [np.inf, np.inf, 5.0 * max_lag]),
            sigma=weighting,
            maxfev=20000,
        )
        nugget, sill, range_ = (float(v) for v in params)
    else:

        def curve(h, sill, range_):
            return model_gamma(h, model, 0.0, sill, range_, nu)

        params, _ = curve_fit(
            curve,
            lags,
            gamma,
            p0=[sill0, max_lag / 3.0],
            bounds=([0.0, 1e-9], [np.inf, 5.0 * max_lag]),
            sigma=weighting,
            maxfev=20000,
        )
        nugget = 0.0
        sill, range_ = (float(v) for v in params)
    predicted = model_gamma(lags, model, nugget, sill, range_, nu)
    rmse = float(np.sqrt(np.mean((gamma - predicted) ** 2)))
    return VariogramFit(
        model=model, nugget=nugget, sill=sill, range=range_, nu=float(nu), rmse=rmse
    )
