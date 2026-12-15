"""Rolling-origin backtest for direct one-month-ahead risk forecasts.

python -m soberana_toolkit.forecast.backtest_run --config config/forecast/risk.yaml
"""

import argparse
import json
from pathlib import Path

import numpy as np
import rioxarray  # noqa: F401
import xarray as xr
import yaml

from soberana_toolkit.forecast.backtest import (
    innovation_stats,
    interval_coverage,
    metric_sums,
    metrics_from_sums,
    origin_innovation_summary,
    summarise_metrics,
)
from soberana_toolkit.forecast.climatology import same_month_climatology
from soberana_toolkit.forecast.filter import kalman_forecast
from soberana_toolkit.forecast.run import anomaly_forecast, load_series
from soberana_toolkit.forecast.score import fixed_bounds, weighted_index_score


def _metrics(prediction, actual, valid):
    sums = metric_sums(prediction, actual, valid)
    return {**metrics_from_sums(sums), **sums}


def run(
    config_path: Path,
    output: Path,
    *,
    validation_months: int = 24,
    origin_step: int = 1,
    pixel_stride: int = 5,
) -> Path:
    config = yaml.safe_load(config_path.read_text())
    model = config["model"]
    risk_config = config["risk"]
    arrays, _ = load_series(config)
    sliced = {
        name: data.isel(y=slice(None, None, pixel_stride), x=slice(None, None, pixel_stride))
        for name, data in arrays.items()
    }
    bounds = fixed_bounds(
        sliced,
        lower_percentile=float(risk_config["lower_percentile"]),
        upper_percentile=float(risk_config["upper_percentile"]),
    )
    if "components" not in risk_config:
        raise ValueError("risk config must define components with directions (+1/-1)")
    components = {name: int(s) for name, s in risk_config["components"].items()}
    weights = {name: float(w) for name, w in risk_config["weights"].items()}
    risk = weighted_index_score(sliced, components, bounds, weights)

    anomaly_config = config.get("anomaly", {})
    stratum_values = None
    if anomaly_config.get("stratum_variable"):
        stratum_key = anomaly_config["stratum_variable"]
        static_specs = {spec["key"]: spec for spec in config.get("static_inputs", ())}
        if stratum_key not in static_specs:
            raise ValueError(f"anomaly stratum_variable {stratum_key!r} is not a static input")
        spec = static_specs[stratum_key]
        with xr.open_dataset(spec["path"], decode_coords="all") as dataset:
            stratum_layer = dataset[spec["variable"]].load()
        stratum_values = np.asarray(
            stratum_layer.isel(
                y=slice(None, None, pixel_stride), x=slice(None, None, pixel_stride)
            ).values,
            dtype=float,
        )

    times = np.asarray(risk["t"].values).astype("datetime64[M]")
    length = risk.sizes["t"]
    first_target = max(length - validation_months, int(model["min_observations"]))

    def forecast_history(data, transform):
        return kalman_forecast(
            data,
            transform=transform,
            min_observations=int(model["min_observations"]),
            level_variance=float(model["level_variance"]),
            trend_variance=float(model["trend_variance"]),
            seasonal_variance=float(model["seasonal_variance"]),
            observation_variance=float(model["observation_variance"]),
            harmonics=int(model.get("harmonics", 1)),
            trend=bool(model.get("trend", True)),
        )

    results = []
    origin_indices = list(range(first_target, length, origin_step))
    z_series = np.full((len(origin_indices), int(risk.isel(t=0).size)), np.nan, dtype=np.float32)
    for row, target_index in enumerate(origin_indices):
        origin = target_index - 1
        history = risk.isel(t=slice(0, origin + 1))
        actual = np.asarray(risk.isel(t=target_index).values, dtype=float)
        persistence = np.asarray(risk.isel(t=origin).values, dtype=float)
        target_month = int(times[target_index].astype(int) % 12 + 1)
        climatology_da, climatology_var_da = same_month_climatology(history, target_month)
        climatology = np.asarray(climatology_da.values, dtype=float)
        climatology_variance = np.asarray(climatology_var_da.values, dtype=float)

        direct = forecast_history(history, "logit")
        direct_prediction = np.asarray(direct["forecast"].isel(t=0).values)
        direct_variance = np.asarray(direct["forecast_variance"].isel(t=0).values)

        indirect_arrays = {}
        for name, data in sliced.items():
            forecast = forecast_history(data.isel(t=slice(0, origin + 1)), "none")
            indirect_arrays[name] = forecast["forecast"].isel(t=0, drop=True)
        indirect_prediction = np.asarray(
            weighted_index_score(indirect_arrays, components, bounds, weights).values,
            dtype=float,
        )

        anomaly_da, _ = anomaly_forecast(
            history,
            climatology_da,
            {"t": [times[target_index].astype("datetime64[ns]")]},
            stratum_values=stratum_values,
            bins=int(anomaly_config.get("bins", 5)),
        )
        anomaly_prediction = np.asarray(anomaly_da.isel(t=0).values, dtype=float)

        valid = (
            np.isfinite(actual)
            & np.isfinite(direct_prediction)
            & np.isfinite(persistence)
            & np.isfinite(climatology)
            & np.isfinite(indirect_prediction)
            & np.isfinite(anomaly_prediction)
            & np.isfinite(direct_variance)
            & (direct_variance > 0)
            & np.isfinite(climatology_variance)
            & (climatology_variance > 0)
        )
        error = direct_prediction[valid] - actual[valid]
        standard_error = np.sqrt(direct_variance[valid])
        z_values = (actual[valid] - direct_prediction[valid]) / standard_error
        z_series[row, valid.ravel()] = z_values.astype(np.float32)
        climatology_error = climatology[valid] - actual[valid]
        climatology_standard_error = np.sqrt(climatology_variance[valid])
        results.append(
            {
                "origin": str(times[origin].astype("datetime64[D]")),
                "target": str(times[target_index].astype("datetime64[D]")),
                "pixels": int(valid.sum()),
                "direct_kalman": _metrics(direct_prediction, actual, valid),
                "persistence": _metrics(persistence, actual, valid),
                "climatology": _metrics(climatology, actual, valid),
                "indirect_index_kalman": _metrics(indirect_prediction, actual, valid),
                "anomaly_ar1": _metrics(anomaly_prediction, actual, valid),
                "direct_interval_80_coverage": interval_coverage(error, standard_error, 1.281552),
                "direct_interval_95_coverage": interval_coverage(error, standard_error, 1.959964),
                "climatology_interval_80_coverage": interval_coverage(
                    climatology_error, climatology_standard_error, 1.281552
                ),
                "climatology_interval_95_coverage": interval_coverage(
                    climatology_error, climatology_standard_error, 1.959964
                ),
                "direct_innovation": origin_innovation_summary(z_values),
            }
        )

    summary = {
        method: summarise_metrics(results, method)
        for method in (
            "direct_kalman",
            "persistence",
            "climatology",
            "indirect_index_kalman",
            "anomaly_ar1",
        )
    }
    total_pixels = sum(item["pixels"] for item in results if item["pixels"])
    coverage = {}
    for level in (80, 95):
        for prefix in ("direct", "climatology"):
            key = f"{prefix}_interval_{level}_coverage"
            coverage[key] = (
                sum(item[key] * item["pixels"] for item in results if item["pixels"]) / total_pixels
                if total_pixels
                else None
            )

    def skill(method):
        if summary[method]["mae"] is None or summary["persistence"]["mae"] in (None, 0):
            return None
        return 1.0 - summary[method]["mae"] / summary["persistence"]["mae"]

    payload = {
        "risk_weights": weights,
        "risk_bounds": bounds,
        "monthly_series_start": str(times[0].astype("datetime64[D]")),
        "monthly_series_end": str(times[-1].astype("datetime64[D]")),
        "validation_months": validation_months,
        "origin_step_months": origin_step,
        "pixel_stride": pixel_stride,
        "interpretation": (
            "Backtest forecasts a heuristic whole-scene risk proxy, not measured salinity. "
            "Pixels are spatially correlated; counts are not independent sample sizes. "
            "Scaling bounds use the full sampled series percentiles."
        ),
        "summary": {
            **summary,
            "direct_mae_skill_vs_persistence": skill("direct_kalman"),
            "indirect_mae_skill_vs_persistence": skill("indirect_index_kalman"),
            "climatology_mae_skill_vs_persistence": skill("climatology"),
            "anomaly_mae_skill_vs_persistence": skill("anomaly_ar1"),
            "direct_innovation_pooled": innovation_stats(z_series),
            **coverage,
        },
        "direct_beats_persistence": bool(
            summary["direct_kalman"]["mae"] is not None
            and summary["persistence"]["mae"] is not None
            and summary["direct_kalman"]["mae"] < summary["persistence"]["mae"]
        ),
        "origins": results,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return output


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("config/forecast/risk.yaml"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/interim/forecast/risk_backtest.json"),
    )
    parser.add_argument("--validation-months", type=int, default=24)
    parser.add_argument("--origin-step", type=int, default=1)
    parser.add_argument("--pixel-stride", type=int, default=5)
    args = parser.parse_args(argv)
    if args.validation_months < 1 or args.origin_step < 1 or args.pixel_stride < 1:
        parser.error("validation-months, origin-step, and pixel-stride must be positive")
    print(
        f"wrote {run(args.config, args.out, validation_months=args.validation_months, origin_step=args.origin_step, pixel_stride=args.pixel_stride)}"
    )


if __name__ == "__main__":
    main()
