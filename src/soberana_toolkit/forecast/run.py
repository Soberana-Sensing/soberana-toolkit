"""Forecast next month's whole-scene risk proxy directly.

Config schema (YAML): ``inputs`` maps names to ``{path, variable}``;
``risk`` holds ``components`` (name -> direction +1/-1), ``weights``, and
percentile bounds; ``model`` holds transform, variances, and optional
``harmonics``/``trend``; ``selected_forecast`` is kalman, persistence,
climatology, or anomaly_ar1 (see :func:`anomaly_forecast`); optional
``anomaly`` section holds
``stratum_variable`` (a static input key) and ``bins`` for per-stratum AR(1)
coefficients; ``output.path`` is the target product.

    python -m soberana_toolkit.forecast.run --config config/forecast/risk.yaml
"""

import argparse
from pathlib import Path

import numpy as np
import rioxarray  # noqa: F401
import xarray as xr
import yaml

from soberana_toolkit.forecast.climatology import (
    climatology_anomalies,
    same_month_climatology,
)
from soberana_toolkit.forecast.filter import kalman_forecast
from soberana_toolkit.forecast.score import fixed_bounds, weighted_index_score
from soberana_toolkit.products import write_product


def load_series(config: dict) -> tuple[dict[str, xr.DataArray], list[dict]]:
    """Load every ``config['inputs']`` series from its project data files."""
    arrays = {}
    sources = []
    for name, spec in config["inputs"].items():
        path = Path(spec["path"])
        with xr.open_dataset(path, decode_coords="all") as dataset:
            if spec["variable"] not in dataset.data_vars:
                raise KeyError(f"{path}: missing {spec['variable']!r}")
            arrays[name] = dataset[spec["variable"]].load()
        times = np.asarray(arrays[name]["t"].values).astype("datetime64[D]")
        sources.append(
            {
                "key": name,
                "path": str(path),
                "variable": spec["variable"],
                "start": str(times[0]),
                "end": str(times[-1]),
            }
        )
    return arrays, sources


def _climatology_forecast(risk: xr.DataArray, target_month: int, min_years: int = 3):
    median, _ = same_month_climatology(risk, target_month, min_years=min_years)
    return np.asarray(median.values, dtype=float)


def _pooled_ar1(anomalies: xr.DataArray, mask: np.ndarray | None = None) -> float:
    values = np.asarray(anomalies.values, dtype=float).reshape(anomalies.sizes["t"], -1)
    if mask is not None:
        values = values[:, np.asarray(mask, dtype=bool).ravel()]
    first = values[:-1].ravel()
    second = values[1:].ravel()
    pairs = np.isfinite(first) & np.isfinite(second)
    if not pairs.any():
        return 0.0
    denominator = float((first[pairs] ** 2).sum())
    if denominator <= 0:
        return 0.0
    return float(np.clip((first[pairs] * second[pairs]).sum() / denominator, -0.95, 0.95))


def anomaly_forecast(
    risk: xr.DataArray,
    climatology_median: xr.DataArray,
    coordinates: dict,
    *,
    stratum_values: np.ndarray | None = None,
    bins: int = 5,
) -> tuple[xr.DataArray, dict]:
    anomalies = climatology_anomalies(risk)
    last = np.asarray(anomalies.isel(t=-1).values, dtype=float)
    global_phi = _pooled_ar1(anomalies)
    info: dict = {"global_phi": global_phi}
    if stratum_values is None:
        phi_map = np.full(last.shape, global_phi, dtype=float)
    else:
        stratum = np.asarray(stratum_values, dtype=float)
        if stratum.shape != last.shape:
            raise ValueError("anomaly stratum variable must match the risk grid")
        finite = stratum[np.isfinite(stratum)]
        edges = np.unique(np.nanpercentile(finite, np.linspace(0, 100, bins + 1)))
        phi_map = np.full(last.shape, global_phi, dtype=float)
        phis = []
        if edges.size > 1:
            assignment = np.full(last.size, -1, dtype=int)
            flat_stratum = stratum.ravel()
            finite_flat = np.isfinite(flat_stratum)
            assignment[finite_flat] = np.digitize(
                flat_stratum[finite_flat], edges[1:-1], right=False
            )
            for index in range(edges.size - 1):
                phi = _pooled_ar1(anomalies, mask=(assignment == index).reshape(last.shape))
                phis.append(phi)
                phi_map.ravel()[assignment == index] = phi
        info.update(
            {
                "bin_edges": [float(e) for e in edges],
                "phi_by_bin": phis,
            }
        )
    filled_last = np.where(np.isfinite(last), last, 0.0)
    forecast_values = np.clip(
        np.asarray(climatology_median.values, dtype=float) + phi_map * filled_last,
        0.0,
        1.0,
    )
    result = climatology_median.copy(data=forecast_values).rename("risk_forecast_anomaly_ar1")
    result.attrs = dict(climatology_median.attrs)
    result.attrs["description"] = (
        "Climatology forecast plus pooled AR(1) anomaly persistence from the "
        "final observed month. Heuristic proxy."
    )
    return result.expand_dims(coordinates), info


def build(config_path: Path) -> Path:
    config = yaml.safe_load(config_path.read_text())
    output = Path(config["output"]["path"])
    model = config["model"]
    risk_config = config["risk"]

    arrays, sources = load_series(config)
    bounds = fixed_bounds(
        arrays,
        lower_percentile=float(risk_config["lower_percentile"]),
        upper_percentile=float(risk_config["upper_percentile"]),
    )
    if "components" not in risk_config:
        raise ValueError("risk config must define components with directions (+1/-1)")
    components = {name: int(s) for name, s in risk_config["components"].items()}
    weights = {name: float(w) for name, w in risk_config["weights"].items()}
    risk = weighted_index_score(arrays, components, bounds, weights)
    times = np.asarray(risk["t"].values).astype("datetime64[M]")
    target = times[-1] + np.timedelta64(1, "M")
    target_month = int(target.astype(int) % 12 + 1)

    kalman = kalman_forecast(
        risk,
        transform=str(model["transform"]),
        min_observations=int(model["min_observations"]),
        level_variance=float(model["level_variance"]),
        trend_variance=float(model["trend_variance"]),
        seasonal_variance=float(model["seasonal_variance"]),
        observation_variance=float(model["observation_variance"]),
        harmonics=int(model.get("harmonics", 1)),
        trend=bool(model.get("trend", True)),
    ).rename(
        {
            "forecast": "risk_forecast_kalman",
            "state_variance": "risk_state_variance",
            "forecast_variance": "risk_forecast_variance",
            "level": "risk_filtered_level",
            "level_variance": "risk_level_variance",
            "trend_per_year": "risk_trend_per_year",
            "seasonal_amplitude": "risk_seasonal_amplitude",
            "seasonal_peak_month": "risk_seasonal_peak_month",
            "innovation_zscore": "risk_innovation_zscore",
            "observation_count": "risk_observation_count",
        }
    )
    kalman["risk_observation_count"] = kalman["risk_observation_count"].astype(np.uint16)

    coordinates = {"t": [target.astype("datetime64[ns]")]}
    persistence = (
        risk.isel(t=-1, drop=True).rename("risk_forecast_persistence").expand_dims(coordinates)
    )
    climatology_median, climatology_variance = same_month_climatology(risk, target_month)
    climatology = climatology_median.rename("risk_forecast_climatology").expand_dims(coordinates)
    climatology_variance = climatology_variance.rename("risk_climatology_variance").expand_dims(
        coordinates
    )

    static_layers: dict[str, xr.DataArray] = {}
    static_sources = []
    for spec in config.get("static_inputs", ()):
        path = Path(spec["path"])
        with xr.open_dataset(path, decode_coords="all") as dataset:
            layer = dataset[spec["variable"]].load().rename(spec["key"])
        static_layers[spec["key"]] = layer
        static_sources.append(
            {"key": spec["key"], "path": str(path), "source_date": spec["source_date"]}
        )

    anomaly_config = config.get("anomaly", {})
    stratum_values = None
    if anomaly_config.get("stratum_variable"):
        stratum_key = anomaly_config["stratum_variable"]
        if stratum_key not in static_layers:
            raise ValueError(f"anomaly stratum_variable {stratum_key!r} is not a static input")
        stratum_values = np.asarray(static_layers[stratum_key].values, dtype=float)
    anomaly_result, anomaly_info = anomaly_forecast(
        risk,
        climatology_median,
        coordinates,
        stratum_values=stratum_values,
        bins=int(anomaly_config.get("bins", 5)),
    )

    selected_name = str(config.get("selected_forecast", "kalman"))
    selected_source = {
        "kalman": kalman["risk_forecast_kalman"],
        "persistence": persistence,
        "climatology": climatology,
        "anomaly_ar1": anomaly_result,
    }.get(selected_name)
    if selected_source is None:
        raise ValueError(f"unknown selected_forecast: {selected_name}")
    selected = selected_source.rename("risk_forecast").copy()
    selected.attrs.update(risk.attrs)
    selected.attrs["description"] = (
        f"Selected one-month-ahead forecast ({selected_name}). Heuristic proxy."
    )

    products = [
        kalman,
        persistence.to_dataset(),
        climatology.to_dataset(),
        climatology_variance.to_dataset(),
        anomaly_result.to_dataset(),
        selected.to_dataset(),
    ]
    for layer in static_layers.values():
        products.append(layer.to_dataset())

    result = xr.merge(products, join="exact", compat="no_conflicts")
    result.attrs.update(
        {
            "name": config["name"],
            "forecast_month": str(target.astype("datetime64[D]")),
            "forecast_origin": str(times[-1].astype("datetime64[D]")),
            "selected_forecast": selected_name,
            "risk_formula": risk.attrs["formula"],
            "description": config["description"],
            "interpretation": (
                "Forecast of a heuristic proxy score. Refresh monthly inputs "
                "before operational use."
            ),
        }
    )

    encoding = {
        name: {
            "zlib": True,
            "complevel": 4,
            "dtype": "uint16" if name.endswith("_observation_count") else "float32",
        }
        for name in result.data_vars
    }
    metadata = {
        "name": config["name"],
        "sources": sources,
        "static_sources": static_sources,
        "risk_weights": weights,
        "risk_bounds": bounds,
        "risk_finite_fraction": float(np.isfinite(risk.values).mean()),
        "forecast_origin": result.attrs["forecast_origin"],
        "forecast_month": result.attrs["forecast_month"],
        "selected_forecast": selected_name,
        "anomaly": anomaly_info,
        "risk_components": components,
        "model": model,
        "validation": "rolling-origin proxy backtest; no independent ground-truth labels",
        "output": str(output),
    }
    return write_product(result, output, metadata, encoding=encoding)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("config/forecast/risk.yaml"))
    args = parser.parse_args(argv)
    print(f"wrote {build(args.config)}")


if __name__ == "__main__":
    main()
