"""Weighted index scores from fixed-bound scaled components."""

import numpy as np
import xarray as xr


def fixed_bounds(
    arrays: dict[str, xr.DataArray],
    *,
    lower_percentile: float = 2.0,
    upper_percentile: float = 98.0,
) -> dict[str, tuple[float, float]]:
    """Scene-wide scaling bounds from the full supplied series, fixed in time."""
    if not 0.0 <= lower_percentile < upper_percentile <= 100.0:
        raise ValueError("percentile bounds must satisfy 0 <= lower < upper <= 100")
    bounds = {}
    for name, data in arrays.items():
        values = np.asarray(data.values, dtype=float)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            raise ValueError(f"{name}: no finite values to scale")
        lower, upper = np.percentile(finite, [lower_percentile, upper_percentile])
        if not upper > lower:
            raise ValueError(f"{name}: scaling bounds are degenerate")
        bounds[name] = (float(lower), float(upper))
    return bounds


def weighted_index_score(
    arrays: dict[str, xr.DataArray],
    directions: dict[str, int],
    bounds: dict[str, tuple[float, float]],
    weights: dict[str, float] | None = None,
    *,
    name: str = "risk_score",
) -> xr.DataArray:
    """Weighted mean of direction-adjusted, fixed-bound scaled components in [0, 1].

    ``directions`` maps component name to +1 (higher value = higher score) or
    -1 (higher value = lower score). A pixel is missing unless every component
    is finite.
    """
    if not directions:
        raise ValueError("give at least one component direction")
    if any(sign not in (-1, 1) for sign in directions.values()):
        raise ValueError("directions must be +1 or -1")
    if weights is None:
        weights = {component: 1.0 / len(directions) for component in directions}
    if set(weights) != set(directions):
        raise ValueError(f"weights must cover exactly {sorted(directions)}")
    if any(not np.isfinite(weight) or weight <= 0 for weight in weights.values()):
        raise ValueError("weights must be finite and positive")
    missing = [component for component in directions if component not in arrays]
    if missing:
        raise ValueError(f"missing component arrays: {missing}")
    if missing_bounds := [component for component in directions if component not in bounds]:
        raise ValueError(f"missing scaling bounds: {missing_bounds}")

    ordered = [arrays[component] for component in directions]
    aligned = xr.align(*ordered, join="exact", copy=False)
    by_name = dict(zip(directions, aligned))

    total_weight = float(sum(weights.values()))
    result = None
    all_finite = None
    for component, data in by_name.items():
        lower, upper = bounds[component]
        scaled = ((data - lower) / (upper - lower)).clip(0.0, 1.0)
        adjusted = scaled if directions[component] > 0 else 1.0 - scaled
        term = adjusted * (weights[component] / total_weight)
        result = term if result is None else result + term
        finite = np.isfinite(data)
        all_finite = finite if all_finite is None else all_finite & finite
    result = result.where(all_finite).rename(name)

    if "t" in result.dims:
        times = np.asarray(result["t"].values).astype("datetime64[D]")
        window = f"{times[0]} to {times[-1]} (monthly)"
    else:
        window = "single month"
    terms = []
    for component, sign in directions.items():
        lower, upper = bounds[component]
        direction = "high" if sign > 0 else "low"
        terms.append(f"{component} {direction} risk, scaled [{lower:g}, {upper:g}]")
    result.attrs.update(
        {
            "long_name": "weighted index score",
            "units": "1",
            "description": (
                "Weighted mean of direction-adjusted, fixed-bound scaled components "
                "for the current month. Equal weights unless configured."
            ),
            "formula": "; ".join(terms),
            "source_window": window,
        }
    )
    return result
