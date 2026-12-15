"""Build an observed risk map from a validation composite folder.

Bounds and weights come from the forecast configuration main series; indices
come from one validation composite folder holding ``<variable>.nc`` files.
Optional config ``observed`` section: ``validation_dir``, ``output``,
``forecast`` paths (CLI flags override).

    python -m soberana_toolkit.forecast.observed --config config/forecast/risk.yaml
"""

import argparse
from pathlib import Path

import rioxarray  # noqa: F401
import xarray as xr
import yaml

from soberana_toolkit.forecast.climatology import comparison_metrics
from soberana_toolkit.forecast.run import load_series
from soberana_toolkit.forecast.score import fixed_bounds, weighted_index_score
from soberana_toolkit.products import write_product

FORECAST_VARIABLES = (
    "risk_forecast",
    "risk_forecast_kalman",
    "risk_forecast_persistence",
    "risk_forecast_climatology",
    "risk_forecast_anomaly_ar1",
)


def build(
    config_path: Path,
    validation_dir: Path | None = None,
    output: Path | None = None,
    forecast_path: Path | None = None,
) -> Path:
    config = yaml.safe_load(config_path.read_text())
    risk_config = config["risk"]
    observed_config = config.get("observed", {})
    if validation_dir is None:
        validation_dir = Path(observed_config.get("validation_dir", "data/validation/observed"))
    if output is None:
        output = Path(observed_config.get("output", "data/derived/risk_observed/risk_observed.nc"))
    if forecast_path is None:
        forecast_path = Path(
            observed_config.get("forecast", "data/derived/risk_forecast/forecast.nc")
        )
    weights = {name: float(w) for name, w in risk_config["weights"].items()}
    if "components" not in risk_config:
        raise ValueError("risk config must define components with directions (+1/-1)")
    components = {name: int(s) for name, s in risk_config["components"].items()}

    main_arrays, sources = load_series(config)
    bounds = fixed_bounds(
        main_arrays,
        lower_percentile=float(risk_config["lower_percentile"]),
        upper_percentile=float(risk_config["upper_percentile"]),
    )
    main_times = next(iter(main_arrays.values()))["t"].values
    bounds_window = f"{str(main_times[0])[:10]} to {str(main_times[-1])[:10]} (monthly)"

    validation_arrays = {}
    for name, spec in config["inputs"].items():
        path = validation_dir / f"{spec['variable']}.nc"
        with xr.open_dataset(path, decode_coords="all") as dataset:
            validation_arrays[name] = dataset[spec["variable"]].load()

    observed = weighted_index_score(
        validation_arrays, components, bounds, weights, name="risk_observed"
    )
    observed.attrs.update(
        {
            "description": (
                "Observed risk proxy from the validation composite, using scaling "
                "bounds and weights from the main series. Heuristic proxy."
            ),
            "bounds_series_window": bounds_window,
            "validation_source": str(validation_dir),
        }
    )

    comparison = {}
    if forecast_path.is_file():
        observed_2d = observed.isel(t=0, drop=True)
        with xr.open_dataset(forecast_path, decode_coords="all") as dataset:
            for variable in FORECAST_VARIABLES:
                if variable not in dataset.data_vars:
                    continue
                forecast_2d, target_2d = xr.align(
                    dataset[variable].isel(t=0, drop=True).load(),
                    observed_2d,
                    join="exact",
                )
                comparison[variable] = comparison_metrics(forecast_2d.values, target_2d.values)

    comparison_metadata = {
        "name": output.parent.name,
        "observed_month": str(observed["t"].values[0])[:10],
        "validation_source": str(validation_dir),
        "bounds_series_window": bounds_window,
        "sources": sources,
        "risk_weights": weights,
        "risk_components": components,
        "risk_bounds": bounds,
        "forecast_comparison": comparison,
        "validation": (
            "observed check only; not a substitute for the rolling-origin "
            "backtest or independent ground-truth samples"
        ),
        "output": str(output),
    }

    result = write_product(
        observed.to_dataset(),
        output,
        comparison_metadata,
        encoding={"risk_observed": {"zlib": True, "complevel": 4, "dtype": "float32"}},
    )
    for variable, metrics in comparison.items():
        print(variable, metrics)
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("config/forecast/risk.yaml"))
    parser.add_argument("--validation-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--forecast", type=Path, default=None)
    args = parser.parse_args(argv)
    print(f"wrote {build(args.config, args.validation_dir, args.out, args.forecast)}")


if __name__ == "__main__":
    main()
