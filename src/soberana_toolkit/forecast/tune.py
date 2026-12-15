"""Pooled-likelihood Kalman tuning with leakage-safe backtest.

Config ``tuning`` section: ``train_end`` (first-of-month, e.g. ``2023-12-01``,
training ends that month), ``validation_months``, ``pixel_stride``, ``fit_r``.
CLI flags override config values. Fits one-harmonic trend model variances on
the training window only (bounds and standardisation from that window), then
scores the following months.

    python -m soberana_toolkit.forecast.tune --config config/forecast/risk.yaml
"""

import argparse
import json
from pathlib import Path

import numpy as np
import rioxarray  # noqa: F401
import yaml

from soberana_toolkit.forecast.backtest import (
    bootstrap_month_diff,
    innovation_stats,
    metric_sums,
    p0_sensitivity,
    summarise_metrics,
)
from soberana_toolkit.forecast.climatology import same_month_climatology
from soberana_toolkit.forecast.filter import kalman_forecast
from soberana_toolkit.forecast.run import load_series
from soberana_toolkit.forecast.score import fixed_bounds, weighted_index_score
from soberana_toolkit.forecast.tuning import fit_pooled


def run(
    config_path: Path,
    output: Path,
    *,
    pixel_stride: int | None = None,
    train_end: str | None = None,
    validation_months: int | None = None,
    fit_r: bool | None = None,
) -> Path:
    config = yaml.safe_load(config_path.read_text())
    risk_config = config["risk"]
    tuning_config = config.get("tuning", {})
    if pixel_stride is None:
        pixel_stride = int(tuning_config.get("pixel_stride", 15))
    if validation_months is None:
        validation_months = int(tuning_config.get("validation_months", 24))
    if fit_r is None:
        fit_r = bool(tuning_config.get("fit_r", False))
    if train_end is None:
        train_end = tuning_config.get("train_end")
    if train_end is None:
        raise ValueError("tuning config must define train_end (e.g. '2023-12-01')")
    weights = {name: float(w) for name, w in risk_config["weights"].items()}
    if "components" not in risk_config:
        raise ValueError("risk config must define components with directions (+1/-1)")
    components = {name: int(s) for name, s in risk_config["components"].items()}

    arrays, _ = load_series(config)
    sliced = {
        name: data.isel(y=slice(None, None, pixel_stride), x=slice(None, None, pixel_stride))
        for name, data in arrays.items()
    }
    first_series = next(iter(sliced.values()))
    times = np.asarray(first_series["t"].values).astype("datetime64[M]")
    n_train = int((times <= np.datetime64(train_end, "M")).sum())
    if n_train < 12 or int(times[n_train - 1].astype(int) % 12) != 11:
        raise ValueError("training window must end in December with at least 12 months")
    train_arrays = {name: data.isel(t=slice(0, n_train)) for name, data in sliced.items()}
    bounds_train = fixed_bounds(
        train_arrays,
        lower_percentile=float(risk_config["lower_percentile"]),
        upper_percentile=float(risk_config["upper_percentile"]),
    )
    risk = weighted_index_score(sliced, components, bounds_train, weights)
    months = times.astype(int) % 12
    pixels = np.asarray(risk.values, dtype=float).reshape(times.size, -1).T

    fit = fit_pooled(pixels, months, n_train=n_train, fit_r=fit_r)
    tuned = {
        "level_variance": fit["q_level"],
        "trend_variance": fit["q_trend"],
        "seasonal_variance": fit["q_seas"],
        "observation_variance": fit["r"],
    }
    model_config = config["model"]
    default = {
        "level_variance": float(model_config["level_variance"]),
        "trend_variance": float(model_config["trend_variance"]),
        "seasonal_variance": float(model_config["seasonal_variance"]),
        "observation_variance": float(model_config["observation_variance"]),
    }

    length = risk.sizes["t"]
    first_target = length - validation_months
    if first_target < n_train:
        raise ValueError("validation window overlaps the training window")
    pixel_count = pixels.shape[0]
    z_series = np.full((validation_months, pixel_count), np.nan, dtype=np.float32)
    origins = []
    monthly_mae = {method: [] for method in ("tuned", "default", "persistence", "climatology")}

    for row, target_index in enumerate(range(first_target, length)):
        origin = target_index - 1
        history = risk.isel(t=slice(0, origin + 1))
        actual = np.asarray(risk.isel(t=target_index).values, dtype=float)
        persistence = np.asarray(risk.isel(t=origin).values, dtype=float)
        climatology = np.asarray(
            same_month_climatology(history, int(months[target_index] + 1))[0].values,
            dtype=float,
        )

        tuned_ds = kalman_forecast(history, transform="logit", **tuned)
        tuned_prediction = np.asarray(tuned_ds["forecast"].isel(t=0).values)
        tuned_variance = np.asarray(tuned_ds["forecast_variance"].isel(t=0).values)
        default_ds = kalman_forecast(history, transform="logit", **default)
        default_prediction = np.asarray(default_ds["forecast"].isel(t=0).values)

        valid = (
            np.isfinite(actual)
            & np.isfinite(tuned_prediction)
            & np.isfinite(default_prediction)
            & np.isfinite(persistence)
            & np.isfinite(climatology)
            & np.isfinite(tuned_variance)
            & (tuned_variance > 0)
        )
        predictions = {
            "tuned": tuned_prediction,
            "default": default_prediction,
            "persistence": persistence,
            "climatology": climatology,
        }
        entry = {
            "origin": str(times[origin].astype("datetime64[D]")),
            "target": str(times[target_index].astype("datetime64[D]")),
            "pixels": int(valid.sum()),
        }
        for method, prediction in predictions.items():
            entry[method] = metric_sums(prediction, actual, valid)
            monthly_mae[method].append(
                entry[method]["absolute_error_sum"] / entry[method]["pixels"]
                if entry[method]["pixels"]
                else np.nan
            )
        flat_valid = valid.ravel()
        z_values = (actual[valid] - tuned_prediction[valid]) / np.sqrt(tuned_variance[valid])
        z_series[row, flat_valid] = z_values.astype(np.float32)
        origins.append(entry)

    summary = {method: summarise_metrics(origins, method) for method in monthly_mae}
    innovation = innovation_stats(z_series)

    bootstrap = {
        "tuned_minus_climatology": bootstrap_month_diff(
            np.array(monthly_mae["tuned"]), np.array(monthly_mae["climatology"])
        ),
        "tuned_minus_default": bootstrap_month_diff(
            np.array(monthly_mae["tuned"]), np.array(monthly_mae["default"])
        ),
    }
    gate_passes = (
        summary["tuned"]["mae"] is not None
        and summary["climatology"]["mae"] is not None
        and summary["tuned"]["mae"] < summary["climatology"]["mae"]
        and bootstrap["tuned_minus_climatology"]["ci_high"] is not None
        and bootstrap["tuned_minus_climatology"]["ci_high"] < 0
    )

    def forecast_at_scale(scale: float) -> np.ndarray:
        ds = kalman_forecast(risk, transform="logit", p0_scale=scale, **tuned)
        return np.asarray(ds["forecast"].isel(t=0).values, dtype=float)

    p0_sensitivity_result = p0_sensitivity(forecast_at_scale)

    payload = {
        "fit": fit,
        "tuned_params": tuned,
        "default_params": default,
        "n_train": n_train,
        "train_end": str(times[n_train - 1].astype("datetime64[D]")),
        "validation_start": str(times[first_target].astype("datetime64[D]")),
        "validation_end": str(times[-1].astype("datetime64[D]")),
        "pixel_stride": pixel_stride,
        "sampled_pixels": int(pixel_count),
        "bounds_from_training_window_only": True,
        "standardisation_recomputed_per_origin": True,
        "summary": summary,
        "monthly_mae": {k: [float(v) for v in vals] for k, vals in monthly_mae.items()},
        "bootstrap": bootstrap,
        "innovation_calibration_tuned": innovation,
        "p0_sensitivity": p0_sensitivity_result,
        "gate_passes": bool(gate_passes),
        "recommendation": (
            "ship_tuned_refit_full" if gate_passes else "keep_defaults_and_climatology"
        ),
        "interpretation": (
            f"Pooled variances fitted through {train_end} only; scoring on the "
            "following validation months. Proxy-series tuning only."
        ),
        "origins": origins,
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
        default=Path("data/interim/forecast/kalman_tuning.json"),
    )
    parser.add_argument("--pixel-stride", type=int, default=None)
    parser.add_argument("--train-end", type=str, default=None)
    parser.add_argument("--validation-months", type=int, default=None)
    parser.add_argument("--fit-r", action="store_true")
    args = parser.parse_args(argv)
    if (args.pixel_stride is not None and args.pixel_stride < 1) or (
        args.validation_months is not None and args.validation_months < 1
    ):
        parser.error("pixel-stride and validation-months must be positive")
    result = run(
        args.config,
        args.out,
        pixel_stride=args.pixel_stride,
        train_end=args.train_end,
        validation_months=args.validation_months,
        fit_r=True if args.fit_r else None,
    )
    payload = json.loads(result.read_text())
    print(
        "fitted:",
        {k: payload["fit"][k] for k in ("q_level", "q_trend", "q_seas", "r", "n_pixels")},
    )
    print("summary MAE:", {k: v["mae"] for k, v in payload["summary"].items()})
    print("bootstrap tuned-climatology:", payload["bootstrap"]["tuned_minus_climatology"])
    print("recommendation:", payload["recommendation"])
    print(f"wrote {result}")


if __name__ == "__main__":
    main()
