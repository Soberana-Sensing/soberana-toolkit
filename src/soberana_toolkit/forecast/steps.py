"""Build browser-visible pipeline steps: risk series, diagnostics, seasonal features.

python -m soberana_toolkit.forecast.steps --config config/forecast/risk.yaml
"""

import argparse
from pathlib import Path

import numpy as np
import rioxarray  # noqa: F401
import xarray as xr
import yaml

from soberana_toolkit.forecast.backtest import innovation_maps
from soberana_toolkit.forecast.climatology import (
    precipitation_seasons,
    seasonal_risk_features,
)
from soberana_toolkit.forecast.filter import kalman_filter_states
from soberana_toolkit.forecast.run import load_series
from soberana_toolkit.forecast.score import fixed_bounds, weighted_index_score
from soberana_toolkit.products import write_product


def _write(dataset: xr.Dataset, path: Path, metadata: dict) -> Path:
    encoding = {
        name: {"zlib": True, "complevel": 4, "dtype": "float32"} for name in dataset.data_vars
    }
    return write_product(dataset, path, metadata, encoding=encoding)


def build(config_path: Path) -> list[Path]:
    config = yaml.safe_load(config_path.read_text())
    model = config["model"]
    risk_config = config["risk"]
    steps = config["steps"]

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
    times = np.asarray(risk["t"].values).astype("datetime64[D]")
    window = f"{times[0]} to {times[-1]} (monthly)"
    written = []

    score_path = Path(steps["risk_score_path"])
    written.append(
        _write(
            risk.to_dataset(),
            score_path,
            {
                "name": "risk_score",
                "sources": sources,
                "risk_weights": weights,
                "risk_bounds": bounds,
                "source_window": window,
                "validation": "heuristic proxy; no independent ground-truth labels",
                "risk_components": components,
            },
        )
    )

    diagnostics = kalman_filter_states(
        risk,
        transform=str(model["transform"]),
        level_variance=float(model["level_variance"]),
        trend_variance=float(model["trend_variance"]),
        seasonal_variance=float(model["seasonal_variance"]),
        observation_variance=float(model["observation_variance"]),
        harmonics=int(model.get("harmonics", 1)),
        trend=bool(model.get("trend", True)),
    ).rename(
        {
            "level": "risk_filtered_level",
            "level_variance": "risk_level_variance",
            "trend_per_year": "risk_trend_per_year",
            "seasonal_amplitude": "risk_seasonal_amplitude",
            "seasonal_peak_month": "risk_seasonal_peak_month",
            "innovation_zscore": "risk_innovation_zscore",
            "observation_count": "risk_cumulative_observations",
        }
    )
    diagnostics.attrs.update({"source_window": window, "risk_formula": risk.attrs["formula"]})
    diagnostics_path = Path(steps["diagnostics_path"])
    written.append(
        _write(
            diagnostics,
            diagnostics_path,
            {
                "name": "risk_diagnostics",
                "source_window": window,
                "model": model,
                "causal": True,
                "smoother_used": False,
                "units_note": "level/trend/amplitude in logit units",
            },
        )
    )

    precip_spec = config["precipitation"]
    precip_path = Path(precip_spec["path"])
    with xr.open_dataset(precip_path, decode_coords="all") as dataset:
        precipitation = dataset[precip_spec["variable"]].load()
    wet_months, dry_months = precipitation_seasons(
        precipitation, wet_month_count=int(steps["wet_month_count"])
    )
    precip_times = np.asarray(precipitation["t"].values).astype("datetime64[D]")
    features = seasonal_risk_features(
        risk,
        wet_months,
        dry_months,
        min_observations_per_year=int(steps["min_observations_per_year"]),
        min_years=int(steps["min_years"]),
    )
    static_sources = []
    for spec in config.get("static_inputs", ()):
        path = Path(spec["path"])
        with xr.open_dataset(path, decode_coords="all") as dataset:
            features[spec["key"]] = dataset[spec["variable"]].load()
        static_sources.append(
            {"key": spec["key"], "path": str(path), "source_date": spec["source_date"]}
        )
    features.attrs.update(
        {
            "precipitation_source": str(precip_path),
            "precipitation_window": f"{precip_times[0]} to {precip_times[-1]} (monthly)",
            "risk_formula": risk.attrs["formula"],
        }
    )
    features_path = Path(steps["seasonal_features_path"])
    written.append(
        _write(
            features,
            features_path,
            {
                "name": "risk_seasonal_features",
                "source_window": window,
                "wet_months": list(wet_months),
                "dry_months": list(dry_months),
                "precipitation": {
                    "path": str(precip_path),
                    "start": str(precip_times[0]),
                    "end": str(precip_times[-1]),
                },
                "static_sources": static_sources,
                "min_observations_per_year": int(steps["min_observations_per_year"]),
                "min_years": int(steps["min_years"]),
            },
        )
    )
    print(f"wet months {wet_months}; dry months {dry_months}")

    if steps.get("innovation_maps_path"):
        maps = innovation_maps(diagnostics["risk_innovation_zscore"])
        maps.attrs["risk_formula"] = risk.attrs["formula"]
        written.append(
            _write(
                maps,
                Path(steps["innovation_maps_path"]),
                {
                    "name": "innovation_maps",
                    "source_window": window,
                    "model": model,
                    "interpretation": (
                        "Per-pixel innovation variance (near 1 if calibrated) and "
                        "lag-1 autocorrelation (near 0 if white) over the series."
                    ),
                },
            )
        )
    return written


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("config/forecast/risk.yaml"))
    args = parser.parse_args(argv)
    for path in build(args.config):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
