"""Pooled-likelihood tuning of Kalman variances for the risk series.

Custom statsmodels model matching the production filter: time-varying design
h_t = [1, 0, cos(2*pi*m/12), sin(2*pi*m/12)], static harmonic coefficients in
the transition, Q = diag(q_level, q_trend, q_seas, q_seas). Fitting happens on
robustly standardised logit-risk y_t from the training window only.
"""

from typing import ClassVar

import numpy as np
from scipy.optimize import minimize
from statsmodels.tsa.statespace.mlemodel import MLEModel

_TRANSITION = np.array(
    [
        [1.0, 1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)


class SeasonalLLT(MLEModel):
    """y_t = level + a*cos(2*pi*m/12) + b*sin(2*pi*m/12) + eps.

    State = [level, trend, a, b], matching the production filter.
    """

    param_names: ClassVar = ["q_level", "q_trend", "q_seas", "r"]

    def __init__(self, y, month, P0=(0.25, 0.1, 1.0, 1.0)):
        y = np.asarray(y, dtype=float)
        n = len(y)
        super().__init__(y, k_states=4, k_posdef=4)
        angle = 2 * np.pi * np.asarray(month) / 12.0
        design = np.zeros((1, 4, n))
        design[0, 0, :] = 1.0
        design[0, 2, :] = np.cos(angle)
        design[0, 3, :] = np.sin(angle)
        self.ssm["design"] = design
        self.ssm["transition"] = _TRANSITION
        self.ssm["selection"] = np.eye(4)
        first = y[np.isfinite(y)][0]
        self.ssm.initialize_known(np.array([first, 0.0, 0.0, 0.0]), np.diag(P0))

    @property
    def start_params(self):
        return np.array([0.02, 0.001, 0.01, 0.25])

    def transform_params(self, params):
        return np.exp(params)

    def untransform_params(self, params):
        return np.log(params)

    def update(self, params, **kwargs):
        params = super().update(params, **kwargs)
        self["state_cov"] = np.diag([params[0], params[1], params[2], params[2]])
        self["obs_cov", 0, 0] = params[3]
        return params


class _SeasonalModelBase(MLEModel):
    """Generalised seasonal local-trend model for variant experiments.

    State: [level, (trend), cos/sin pairs per harmonic]. One shared seasonal
    variance drives every harmonic coefficient. Subclasses fix param_names,
    which statsmodels exposes as a read-only class-level property.
    """

    def __init__(self, y, month, *, harmonics: int = 1, trend: bool = True, P0=None):
        y = np.asarray(y, dtype=float)
        if harmonics < 1:
            raise ValueError("harmonics must be at least 1")
        self._harmonics = harmonics
        self._trend = trend
        n = len(y)
        dim = 1 + (1 if trend else 0) + 2 * harmonics
        super().__init__(y, k_states=dim, k_posdef=dim)
        transition = np.eye(dim)
        if trend:
            transition[0, 1] = 1.0
        angle = 2 * np.pi * np.asarray(month) / 12.0
        design = np.zeros((1, dim, n))
        design[0, 0, :] = 1.0
        offset = 1 + (1 if trend else 0)
        for k in range(1, harmonics + 1):
            design[0, offset + 2 * (k - 1), :] = np.cos(k * angle)
            design[0, offset + 2 * (k - 1) + 1, :] = np.sin(k * angle)
        self.ssm["design"] = design
        self.ssm["transition"] = transition
        self.ssm["selection"] = np.eye(dim)
        if P0 is None:
            P0 = [0.25] + ([0.1] if trend else []) + [1.0] * (2 * harmonics)
        first = y[np.isfinite(y)][0]
        initial = np.zeros(dim)
        initial[0] = first
        self.ssm.initialize_known(initial, np.diag(P0))

    @property
    def start_params(self):
        values = [0.02] + ([0.001] if self._trend else []) + [0.01, 0.25]
        return np.array(values, dtype=float)

    def transform_params(self, params):
        return np.exp(params)

    def untransform_params(self, params):
        return np.log(params)

    def _split(self, params):
        idx = 1
        q_trend = params[idx] if self._trend else 0.0
        if self._trend:
            idx += 1
        return params[0], q_trend, params[idx], params[idx + 1]

    def update(self, params, **kwargs):
        params = super().update(params, **kwargs)
        q_level, q_trend, q_seas, r = self._split(params)
        diagonal = [q_level] + ([q_trend] if self._trend else []) + [q_seas] * (2 * self._harmonics)
        self["state_cov"] = np.diag(diagonal)
        self["obs_cov", 0, 0] = r
        return params


class _TrendlessSeasonalModel(_SeasonalModelBase):
    param_names: ClassVar = ["q_level", "q_seas", "r"]

    def __init__(self, y, month, *, harmonics: int = 1, P0=None):
        super().__init__(y, month, harmonics=harmonics, trend=False, P0=P0)


class _TrendSeasonalModel(_SeasonalModelBase):
    param_names: ClassVar = ["q_level", "q_trend", "q_seas", "r"]

    def __init__(self, y, month, *, harmonics: int = 1, P0=None):
        super().__init__(y, month, harmonics=harmonics, trend=True, P0=P0)


def SeasonalModel(y, month, *, harmonics: int = 1, trend: bool = True, P0=None):
    """Build the generalised seasonal model variant for ``trend``."""
    cls = _TrendSeasonalModel if trend else _TrendlessSeasonalModel
    return cls(y, month, harmonics=harmonics, P0=P0)


def fit_pooled_variant(
    risk_pixels: np.ndarray,
    months: np.ndarray,
    *,
    harmonics: int = 1,
    trend: bool = True,
    n_train: int = 96,
    fit_r: bool = False,
    r_fixed: float = 0.25,
    min_observations: int = 36,
) -> dict:
    """Pooled fit for a generalised seasonal model variant (training window only)."""
    risk_pixels = np.asarray(risk_pixels, dtype=float)
    months = np.asarray(months)
    if risk_pixels.ndim != 2 or risk_pixels.shape[1] != months.size:
        raise ValueError("risk_pixels must be (n_pixels, n_months) aligned with months")
    if not 12 <= n_train <= risk_pixels.shape[1]:
        raise ValueError("n_train must lie within the series length")

    models = []
    for row in risk_pixels:
        train = row[:n_train]
        if np.isfinite(train).sum() < min_observations:
            continue
        y, _, _ = standardise(train)
        models.append(SeasonalModel(y, months[:n_train], harmonics=harmonics, trend=trend))
    if not models:
        raise ValueError("no sampled pixels have enough training observations")

    def unpack(log_params):
        values = np.exp(log_params)
        return values if fit_r else np.append(values, r_fixed)

    def nll(log_params):
        return -float(sum(model.loglike(unpack(log_params)) for model in models))

    start = [0.02] + ([0.001] if trend else []) + [0.01] + ([r_fixed] if fit_r else [])
    result = minimize(
        nll,
        np.log(start),
        method="L-BFGS-B",
        bounds=[(-12.0, 0.0)] * len(start),
    )
    params = unpack(result.x)
    model = SeasonalModel(np.zeros(12), np.arange(12) % 12, harmonics=harmonics, trend=trend)
    q_level, q_trend, q_seas, r = model._split(params)
    return {
        "q_level": float(q_level),
        "q_trend": float(q_trend),
        "q_seas": float(q_seas),
        "r": float(r),
        "nll": float(result.fun),
        "n_pixels": len(models),
        "n_train": int(n_train),
        "harmonics": int(harmonics),
        "trend": bool(trend),
        "fit_r": bool(fit_r),
        "success": bool(result.success),
    }


def standardise(risk_series: np.ndarray):
    """Logit + robust standardisation of one risk series (training window only)."""
    risk = np.clip(np.asarray(risk_series, dtype=float), 1e-4, 1 - 1e-4)
    finite = np.isfinite(risk_series)
    z = np.full(risk.shape, np.nan)
    z[finite] = np.log(risk[finite] / (1 - risk[finite]))
    center = np.nanmedian(z)
    scale = 1.4826 * np.nanmedian(np.abs(z - center))
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    return (z - center) / scale, float(center), float(scale)


def fit_pooled(
    risk_pixels: np.ndarray,
    months: np.ndarray,
    *,
    n_train: int = 96,
    fit_r: bool = False,
    r_fixed: float = 0.25,
    min_observations: int = 36,
) -> dict:
    """Maximise summed log-likelihood over sampled pixels for one shared theta.

    ``risk_pixels`` shape (n_pixels, n_months) starting January 2016.
    Only the first ``n_train`` months enter fitting and standardisation.
    """
    risk_pixels = np.asarray(risk_pixels, dtype=float)
    months = np.asarray(months)
    if risk_pixels.ndim != 2 or risk_pixels.shape[1] != months.size:
        raise ValueError("risk_pixels must be (n_pixels, n_months) aligned with months")
    if not 12 <= n_train <= risk_pixels.shape[1]:
        raise ValueError("n_train must lie within the series length")

    models = []
    for row in risk_pixels:
        train = row[:n_train]
        if np.isfinite(train).sum() < min_observations:
            continue
        y, _, _ = standardise(train)
        models.append(SeasonalLLT(y, months[:n_train]))
    if not models:
        raise ValueError("no sampled pixels have enough training observations")

    def unpack(log_params):
        values = np.exp(log_params)
        if fit_r:
            return values
        return np.append(values, r_fixed)

    def nll(log_params):
        params = unpack(log_params)
        return -float(sum(model.loglike(params) for model in models))

    start = [0.02, 0.001, 0.01] + ([r_fixed] if fit_r else [])
    result = minimize(
        nll,
        np.log(start),
        method="L-BFGS-B",
        bounds=[(-12.0, 0.0)] * len(start),
    )
    params = unpack(result.x)
    return {
        "q_level": float(params[0]),
        "q_trend": float(params[1]),
        "q_seas": float(params[2]),
        "r": float(params[3]),
        "nll": float(result.fun),
        "n_pixels": len(models),
        "n_train": int(n_train),
        "fit_r": bool(fit_r),
        "success": bool(result.success),
        "message": str(result.message),
    }
